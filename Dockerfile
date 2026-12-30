FROM python:3.14-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py classes.json drawing_cnn.onnx ./
COPY templates ./templates

USER nobody
ENV PORT=10000
CMD gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 app:app
