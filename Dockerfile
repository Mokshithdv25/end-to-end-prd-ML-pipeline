FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/artifacts/model.joblib

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir ".[api]" \
    && python -m gridpulse_ml.train --rows 6000 --artifact-dir artifacts

EXPOSE 8000

CMD ["uvicorn", "gridpulse_ml.api:app", "--host", "0.0.0.0", "--port", "8000"]
