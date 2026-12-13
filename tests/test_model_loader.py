import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from api import model_loader
from api.main import app
from src.classes import CLASS_NAMES
from src.model import build_model

client = TestClient(app)


def _save_random_checkpoint(path, seed=0, backbone="efficientnet_b0", classes=None):
    """Save a checkpoint with random weights in the same dict format as train.py."""
    classes = list(classes or CLASS_NAMES)
    torch.manual_seed(seed)
    model = build_model(backbone, len(classes), pretrained=False)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "backbone": backbone,
            "img_size": 224,
        },
        path,
    )


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 80, 60)).save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.fixture(autouse=True)
def _reset_to_dummy():
    model_loader.use_dummy()
    yield
    model_loader.use_dummy()


def test_dummy_mode_predicts_probabilities():
    assert model_loader.get_info()["mode"] == "dummy"
    probs = model_loader.predict(Image.new("RGB", (64, 64)))
    assert len(probs) == len(CLASS_NAMES)
    assert abs(sum(probs) - 1) < 1e-6


def test_single_checkpoint_real_mode(tmp_path):
    ckpt = tmp_path / "random_effnet.pt"
    _save_random_checkpoint(ckpt)

    model_loader.load_model(str(ckpt))

    info = model_loader.get_info()
    assert info["mode"] == "real"
    assert info["model"] == "efficientnet_b0"
    assert info["models"] == ["random_effnet.pt"]
    assert model_loader.get_classes() == list(CLASS_NAMES)


def test_ensemble_probabilities_sum_to_one_and_are_the_mean(tmp_path):
    paths = []
    for seed in (42, 1, 2):
        path = tmp_path / f"model_seed{seed}.pt"
        _save_random_checkpoint(path, seed=seed)
        paths.append(str(path))

    image = Image.new("RGB", (300, 200), color=(150, 90, 70))

    # Probabilities of each model on its own
    single = []
    for path in paths:
        model_loader.load_model(path)
        single.append(torch.tensor(model_loader.predict(image)))
    expected = torch.stack(single).mean(dim=0)

    # Ensemble of all three
    model_loader.load_models(paths)
    info = model_loader.get_info()
    assert info["mode"] == "real"
    assert len(info["models"]) == 3
    probs = torch.tensor(model_loader.predict(image))

    assert abs(probs.sum().item() - 1) < 1e-5
    assert torch.allclose(probs, expected, atol=1e-5)


def test_parse_model_paths_trims_spaces_and_empty_items():
    raw = " models/a.pt , models/b.pt,, models/c.pt "
    assert model_loader.parse_model_paths(raw) == ["models/a.pt", "models/b.pt", "models/c.pt"]
    assert model_loader.parse_model_paths(None) == []
    assert model_loader.parse_model_paths("") == []


def test_missing_checkpoint_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        model_loader.load_models([str(tmp_path / "does_not_exist.pt")])


def test_incomplete_checkpoint_fails_loudly(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"state_dict": {}}, bad)
    with pytest.raises(KeyError):
        model_loader.load_models([str(bad)])


def test_checkpoints_with_different_classes_are_rejected(tmp_path):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    _save_random_checkpoint(first)
    _save_random_checkpoint(second, classes=list(reversed(CLASS_NAMES)))
    with pytest.raises(ValueError):
        model_loader.load_models([str(first), str(second)])


def test_health_reports_mode_and_threshold(monkeypatch):
    monkeypatch.delenv("UNCERTAIN_THRESHOLD", raising=False)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["mode"] == "dummy"
    assert body["models"] == []
    assert body["uncertain_threshold"] == pytest.approx(0.59)


def test_low_confidence_returns_uncertain(monkeypatch):
    # A threshold above 1 makes every answer uncertain
    monkeypatch.setenv("UNCERTAIN_THRESHOLD", "1.01")
    response = client.post("/predict", files={"file": ("t.png", _png_bytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "uncertain"
    assert body["message"] == "Not confident enough, please see a doctor"
    assert "confidence" in body
    assert len(body["probabilities"]) == len(CLASS_NAMES)


def test_high_confidence_returns_a_class(monkeypatch):
    # A threshold of 0 means nothing is uncertain
    monkeypatch.setenv("UNCERTAIN_THRESHOLD", "0")
    response = client.post("/predict", files={"file": ("t.png", _png_bytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in CLASS_NAMES
    assert body["message"] is None


def test_uncertain_answers_are_counted_in_metrics(monkeypatch):
    monkeypatch.setenv("UNCERTAIN_THRESHOLD", "1.01")
    client.post("/predict", files={"file": ("t.png", _png_bytes(), "image/png")})
    metrics = client.get("/metrics/").text
    assert "uncertain_predictions_total" in metrics