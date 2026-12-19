FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

# Runtime libs required by OpenCV headless & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY src/ ./src/
COPY wsgi.py ./wsgi.py
COPY artifacts/resnet18_best.pt ./artifacts/resnet18_best.pt
COPY artifacts/model_metadata.json ./artifacts/model_metadata.json
COPY artifacts/evaluation_report.json ./artifacts/evaluation_report.json
COPY artifacts/samples/ ./artifacts/samples/

# Run as non-root user (compatible with Hugging Face Spaces UID 1000)
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["sh", "-c", "gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:${PORT} wsgi:app"]
