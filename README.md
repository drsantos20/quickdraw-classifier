# Guess the Drawing

A web app that recognizes hand-drawn sketches with a convolutional neural network (CNN).
Draw something in the browser and the model tells you what it sees.

It knows 15 drawings: cat, fish, house, tree, bicycle, dog, car, flower, airplane, bird,
star, clock, umbrella, guitar and sailboat. A 16th class, `other`, lets it answer
"I don't know this one!".

## How it works

1. The page captures the drawing from an HTML canvas and sends it to a Flask API.
2. The API prepares the image to look like the training data: it inverts the colors,
   crops and centers the drawing, and scales it to 28x28 pixels.
3. The CNN returns a score for each class, and the page shows the best one.

| Part | Tools |
| --- | --- |
| Training | TensorFlow/Keras, Google Colab |
| Serving | ONNX Runtime, Flask, Gunicorn |
| Frontend | HTML canvas, plain JavaScript |
| Packaging and tests | Docker, pytest |

## Results

| Model | Classes | Test accuracy |
| --- | --- | --- |
| Dense network | 6 | 87.2% |
| CNN | 6 | 93.2% |
| CNN (current) | 16 | TODO |

The rows with 6 and 16 classes are different tests, so their accuracies are not directly
comparable. On the 6-class test, moving from the dense network to the CNN raised the share
of dogs recognized from 67.6% to 87.6%.

## Run it locally

Requires Python 3.14.

```bash
git clone https://github.com/drsantos20/quickdraw-classifier.git
cd quickdraw-classifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5001.

### With Docker

```bash
docker build -t quickdraw-classifier .
docker run --rm -p 10000:10000 quickdraw-classifier
```

Open http://localhost:10000.

## Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Train the model again

1. Open `train_v2.ipynb` in Google Colab with a T4 GPU and run all cells.
2. Move `drawing_cnn.keras` and `classes.json` to the project folder.
3. Run `pip install -r requirements-dev.txt`, then `python convert_to_onnx.py`.

## Design decisions

- **ONNX Runtime for serving.** With TensorFlow, the server process used about 800 MB of
  memory. With ONNX Runtime it uses about 130 MB, which fits in small hosting plans. The
  conversion script checks that both versions give the same scores.
- **An `other` class.** Without it, the model had to pick one of its known classes. It
  called a car a bicycle with 86% confidence.

## Known limitations

- Objects missing from the training data can still fool the model. A bus is classified as
  a car with 100% confidence, so a high score does not mean the answer is right.
- Cats and dogs are the pair the first models confused most.

## Data

Drawings come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset)
by Google, available under the
[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
