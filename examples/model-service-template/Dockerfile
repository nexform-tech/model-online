FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_CONFIG=/app/config.json \
    MODEL_HOST=0.0.0.0 \
    MODEL_PORT=8200

WORKDIR /app

COPY server.py ./server.py
COPY config.example.json ./config.example.json

RUN useradd --create-home --uid 10001 model \
    && chown -R model:model /app
USER model

EXPOSE 8200
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('MODEL_PORT', '8200') + '/health', timeout=3)"]

# Mount a config.json (and optionally a read-only weights directory) at runtime.
CMD ["python", "server.py"]
