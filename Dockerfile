FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install --no-cache-dir "numpy>=1.24"

COPY server.py ./
RUN useradd --create-home --uid 10001 model
USER model

EXPOSE 8200
ENTRYPOINT ["python", "server.py"]
CMD ["--config", "/models/config.json", "--host", "0.0.0.0", "--port", "8200"]
