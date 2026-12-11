import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import settings
from app.main import app
from app.services.model_service import ModelService


class FakeModel:
    """Always predicts the 'hat' class, so tests don't need TensorFlow or the real model."""

    def predict(self, x, verbose=0):
        assert x.shape == (1, 256, 256, 3)
        assert x.min() >= -1.0 and x.max() <= 1.0
        probs = np.full(len(settings.CLASS_NAMES), 0.01, dtype="float32")
        probs[settings.CLASS_NAMES.index("hat")] = 0.9
        return probs[None, :]


@pytest.fixture
def client():
    service = ModelService()
    service.model = FakeModel()
    app.state.model_service = service
    with TestClient(app) as c:
        yield c


def make_image(fmt="JPEG"):
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (200, 40, 40)).save(buf, fmt)
    return buf.getvalue()


def test_health(client):
    assert client.get("/health").json() == {"status": "healthy"}


def test_predict_returns_class(client):
    res = client.post("/api/v1/predict", files={"file": ("hat.jpg", make_image(), "image/jpeg")})
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] == "hat"
    assert body["confidence"] == pytest.approx(0.9)
    assert set(body["all_predictions"]) == set(settings.CLASS_NAMES)


def test_predict_accepts_png(client):
    res = client.post("/api/v1/predict", files={"file": ("hat.png", make_image("PNG"), "image/png")})
    assert res.status_code == 200


def test_rejects_non_image_type(client):
    res = client.post("/api/v1/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert res.status_code == 400


def test_rejects_broken_image(client):
    res = client.post("/api/v1/predict", files={"file": ("broken.jpg", b"not an image", "image/jpeg")})
    assert res.status_code == 400
