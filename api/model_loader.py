"""Model loading and inference for the API (ensemble version).

Modes
-----
dummy: neither MODEL_PATHS nor MODEL_PATH is set (CI, local smoke tests).
       Returns random probabilities.
real:  MODEL_PATHS (comma-separated) or MODEL_PATH points to checkpoint dicts saved by
       entrypoint/train.py with the keys state_dict, classes, backbone, img_size.
       Every checkpoint is loaded, each model gives a softmax vector and the vectors are
       averaged. The averaged vector is the final probability vector.

If a path is set but a file is missing or cannot be loaded, loading fails loudly
(the app does not start) instead of silently serving random predictions.
"""

import logging
import os
import random

import torch
import torch.nn.functional as F
from PIL import Image

from src.classes import CLASS_NAMES
from src.data.transforms import get_eval_transforms
from src.model import build_model

logger = logging.getLogger("skin_api.model")

REQUIRED_KEYS = ("state_dict", "classes", "backbone", "img_size")


def _dummy_state() -> dict:
    return {
        "mode": "dummy",
        "models": [],
        "transform": None,
        "classes": list(CLASS_NAMES),
        "backbones": [],
        "checkpoints": [],
    }


_state = _dummy_state()


def use_dummy() -> None:
    """Switch to dummy mode (random predictions)."""
    global _state
    _state = _dummy_state()


def load_models(model_paths: list[str]) -> None:
    """Load one or more checkpoints as an ensemble. Raises on any problem."""
    global _state

    if not model_paths:
        raise ValueError("No checkpoint paths given")

    models, backbones, checkpoints = [], [], []
    classes = None
    img_size = None

    for path in model_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        # weights_only=True: only tensors and plain Python types are unpickled (safer).
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

        missing = [key for key in REQUIRED_KEYS if key not in checkpoint]
        if missing:
            raise KeyError(f"Checkpoint {path} is missing keys: {missing}")

        ck_classes = list(checkpoint["classes"])
        ck_size = int(checkpoint["img_size"])
        if classes is None:
            classes, img_size = ck_classes, ck_size
        if ck_classes != classes:
            raise ValueError(f"Checkpoint {path} has a different class list than the first one")
        if ck_size != img_size:
            raise ValueError(f"Checkpoint {path} has a different img_size than the first one")

        model = build_model(checkpoint["backbone"], len(ck_classes), pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        models.append(model)
        backbones.append(checkpoint["backbone"])
        checkpoints.append(os.path.basename(path))

    _state = {
        "mode": "real",
        "models": models,
        "transform": get_eval_transforms(img_size),
        "classes": classes,
        "backbones": backbones,
        "checkpoints": checkpoints,
    }
    logger.warning("Loaded %d model(s): %s", len(models), ", ".join(checkpoints))


def load_model(model_path: str) -> None:
    """Load a single checkpoint (ensemble of one)."""
    load_models([model_path])


def parse_model_paths(raw: str | None) -> list[str]:
    """Split a comma-separated path list, trimming spaces and empty items."""
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def init_from_env() -> None:
    """MODEL_PATHS (or the older MODEL_PATH) set -> real ensemble, unset -> dummy mode."""
    paths = parse_model_paths(os.environ.get("MODEL_PATHS") or os.environ.get("MODEL_PATH"))
    if paths:
        load_models(paths)
    else:
        logger.warning("MODEL_PATHS is not set: running in DUMMY mode (random predictions).")
        use_dummy()


def get_info() -> dict:
    backbones = _state["backbones"]
    count = len(backbones)
    if _state["mode"] == "dummy":
        summary = "dummy"
    elif count == 1:
        summary = backbones[0]
    elif len(set(backbones)) == 1:
        summary = f"{backbones[0]} ensemble ({count} models)"
    else:
        summary = f"ensemble ({count} models)"
    return {
        "mode": _state["mode"],
        "model": summary,
        "models": list(_state["checkpoints"]),
    }


def get_classes() -> list[str]:
    return list(_state["classes"])


def predict(image: Image.Image) -> list[float]:
    state = _state  # read once, in case the state is swapped during the call

    if state["mode"] == "dummy":
        scores = [random.random() for _ in state["classes"]]
        total = sum(scores)
        return [score / total for score in scores]

    tensor = state["transform"](image).unsqueeze(0)  # (3, H, W) -> (1, 3, H, W)
    with torch.no_grad():
        # softmax of each model, then the mean of the probability vectors
        per_model = [F.softmax(model(tensor), dim=1).squeeze(0) for model in state["models"]]
        probs = torch.stack(per_model).mean(dim=0)
    return probs.tolist()


init_from_env()