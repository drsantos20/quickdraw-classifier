"""Convert the trained Keras model to ONNX and check both give the same answers."""
import numpy as np
import onnxruntime as ort
import tensorflow as tf

model = tf.keras.models.load_model("drawing_cnn.keras")
x = np.random.default_rng(0).random((32, 28, 28, 1), dtype="float32")
keras_scores = model.predict(x, verbose=0)

model.export("drawing_cnn.onnx", format="onnx")
session = ort.InferenceSession("drawing_cnn.onnx")
onnx_scores = session.run(None, {session.get_inputs()[0].name: x})[0]

difference = np.abs(onnx_scores - keras_scores).max()
print(f"Largest difference: {difference:.7f}")
assert difference < 1e-4, "The converted model does not match the original"
