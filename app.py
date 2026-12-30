import base64
import io
import json

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

app = Flask(__name__)
session = ort.InferenceSession("drawing_cnn.onnx")
INPUT_NAME = session.get_inputs()[0].name

with open("classes.json") as f:
    CLASSES = json.load(f)

if session.get_outputs()[0].shape[-1] != len(CLASSES):
    raise ValueError("drawing_cnn.onnx and classes.json do not match")


def preprocess(image):
    """Match the training data: 28x28, white strokes on a black background."""
    image = ImageOps.invert(image.convert("L"))
    bbox = image.getbbox()
    if bbox is None:
        return None
    image = image.crop(bbox)
    image.thumbnail((26, 26))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
    return np.array(canvas, dtype="float32").reshape(1, 28, 28, 1) / 255.0


@app.get("/")
def index():
    names = [name for name in CLASSES if name != "other"]
    return render_template("index.html", names=names)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    data = request.get_json()["image"].split(",")[-1]
    image = Image.open(io.BytesIO(base64.b64decode(data)))
    x = preprocess(image)
    if x is None:
        return jsonify(error="The drawing is empty"), 400
    scores = session.run(None, {INPUT_NAME: x})[0][0]
    best = int(scores.argmax())
    return jsonify(label=CLASSES[best], confidence=float(scores[best]))


if __name__ == "__main__":
    app.run(port=5001, debug=True)
