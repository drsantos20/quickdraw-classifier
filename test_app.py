import base64
import io

import pytest
from PIL import Image, ImageDraw

from app import CLASSES, app, preprocess


@pytest.fixture
def client():
    return app.test_client()


def blank_image():
    return Image.new("RGB", (400, 400), "white")


def circle_image():
    image = blank_image()
    ImageDraw.Draw(image).ellipse((80, 120, 300, 260), outline="black", width=20)
    return image


def to_payload(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return {"image": "data:image/png;base64," + encoded}


def test_health(client):
    assert client.get("/health").json == {"status": "ok"}


def test_preprocess_matches_training_format():
    x = preprocess(circle_image())
    assert x.shape == (1, 28, 28, 1)
    assert x.mean() < 0.5  # mostly black background
    assert x.max() > 0.9  # white strokes


def test_predict_returns_known_class(client):
    response = client.post("/predict", json=to_payload(circle_image()))
    assert response.status_code == 200
    assert response.json["label"] in CLASSES
    assert 0 <= response.json["confidence"] <= 1


def test_predict_rejects_empty_drawing(client):
    response = client.post("/predict", json=to_payload(blank_image()))
    assert response.status_code == 400
