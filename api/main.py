import io
import os
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps
from prometheus_client import Counter, Histogram, make_asgi_app

from api import model_loader

app = FastAPI(title="Skin Condition Classifier")

# Prometheus metrics endpoint
app.mount("/metrics", make_asgi_app())

REQUESTS = Counter("predict_requests_total", "Total /predict requests", ["status"])
LATENCY = Histogram("predict_latency_seconds", "Inference latency in seconds")
PREDICTIONS = Counter("predictions_total", "Top-1 class of each prediction", ["label", "mode"])
UNCERTAIN = Counter("uncertain_predictions_total", "Answers returned as 'uncertain'", ["mode"])
CONFIDENCE = Histogram(
    "prediction_confidence",
    "Top-1 confidence of each prediction",
    buckets=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
)

# Maximum upload size in MB (phone photos are often 3-8 MB). Override with MAX_UPLOAD_MB.
MAX_FILE_SIZE = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024
ALLOWED_TYPES = ["image/jpeg", "image/png", "image/jpg"]
DISCLAIMER = "This is not a medical diagnosis. Consult a doctor."
UNCERTAIN_MESSAGE = "Not confident enough, please see a doctor"


def get_uncertain_threshold() -> float:
    """Read UNCERTAIN_THRESHOLD each time (default 0.59), so tests can change it."""
    raw = os.environ.get("UNCERTAIN_THRESHOLD", "0.59")
    try:
        return float(raw)
    except ValueError:
        raise RuntimeError(f"UNCERTAIN_THRESHOLD must be a number, got {raw!r}")


get_uncertain_threshold()  # fail fast at startup if the value is invalid


def _reject(detail: str) -> HTTPException:
    REQUESTS.labels(status="rejected").inc()
    return HTTPException(status_code=400, detail=detail)


@app.get("/health")
def health():
    return {
        "status": "ok",
        **model_loader.get_info(),
        "uncertain_threshold": get_uncertain_threshold(),
    }


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    # 1. File type check
    if file.content_type not in ALLOWED_TYPES:
        raise _reject(f"Invalid file type: {file.content_type}. Allowed types: JPEG, PNG.")

    # 2. Read at most MAX_FILE_SIZE + 1 bytes, then check the size
    data = await file.read(MAX_FILE_SIZE + 1)
    if len(data) > MAX_FILE_SIZE:
        raise _reject(f"File too large. Maximum size is {MAX_FILE_SIZE // (1024 * 1024)} MB.")

    # 3. Open the image, fix the phone rotation (EXIF), convert to RGB
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
    except Exception:
        raise _reject("Invalid or corrupted image file")

    # 4. Model prediction (CPU-bound, so run it outside the event loop)
    start = time.perf_counter()
    probs = await run_in_threadpool(model_loader.predict, image)
    elapsed = time.perf_counter() - start
    LATENCY.observe(elapsed)

    classes = model_loader.get_classes()
    info = model_loader.get_info()
    best = max(range(len(probs)), key=probs.__getitem__)
    confidence = probs[best]

    # 5. Uncertain answers: the top averaged probability is below the threshold
    is_uncertain = confidence < get_uncertain_threshold()
    prediction = "uncertain" if is_uncertain else classes[best]

    PREDICTIONS.labels(label=classes[best], mode=info["mode"]).inc()
    CONFIDENCE.observe(confidence)
    if is_uncertain:
        UNCERTAIN.labels(mode=info["mode"]).inc()
    REQUESTS.labels(status="ok").inc()

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": dict(zip(classes, probs)),
        "message": UNCERTAIN_MESSAGE if is_uncertain else None,
        "model": info["model"],
        "models": info["models"],
        "mode": info["mode"],
        "inference_ms": round(elapsed * 1000, 1),
        "disclaimer": DISCLAIMER,
    }