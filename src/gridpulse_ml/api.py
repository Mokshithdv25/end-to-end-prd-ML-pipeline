from __future__ import annotations

from functools import lru_cache
from time import perf_counter

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from gridpulse_ml.service import SurgeRiskService

REQUEST_COUNT = Counter("gridpulse_prediction_requests_total", "Prediction requests", ["endpoint"])
PREDICTION_LATENCY = Histogram("gridpulse_prediction_latency_seconds", "Prediction latency")

app = FastAPI(
    title="GridPulse ML Inference API",
    description="Predict EV charging station surge risk with a production-style ML artifact.",
    version="0.1.0",
)


class PredictionRequest(BaseModel):
    station_id: str = Field(..., examples=["ST-014"])
    region: str = Field(..., examples=["urban_core"])
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    is_weekend: int = Field(..., ge=0, le=1)
    temperature_c: float
    humidity_pct: float = Field(..., ge=0, le=100)
    precip_mm: float = Field(..., ge=0)
    traffic_index: float = Field(..., ge=0, le=100)
    local_event_score: float = Field(..., ge=0, le=10)
    grid_carbon_intensity: float = Field(..., ge=0)
    energy_price_cents_kwh: float = Field(..., ge=0)
    available_ports: int = Field(..., ge=0)
    recent_sessions_1h: int = Field(..., ge=0)
    avg_session_kwh: float = Field(..., ge=0)


class BatchPredictionRequest(BaseModel):
    rows: list[PredictionRequest] = Field(..., min_length=1, max_length=250)


@lru_cache(maxsize=1)
def get_service() -> SurgeRiskService:
    return SurgeRiskService()


@app.get("/health")
def health() -> dict[str, object]:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}
    return {
        "status": "ok",
        "model_loaded": True,
        "model_version": service.info["model_version"],
        "trained_at": service.info["trained_at"],
    }


@app.get("/model-info")
def model_info() -> dict[str, object]:
    return get_service().info


@app.post("/predict")
def predict(payload: PredictionRequest) -> dict[str, object]:
    REQUEST_COUNT.labels(endpoint="/predict").inc()
    start = perf_counter()
    try:
        return get_service().predict_one(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        PREDICTION_LATENCY.observe(perf_counter() - start)


@app.post("/batch-predict")
def batch_predict(payload: BatchPredictionRequest) -> dict[str, object]:
    REQUEST_COUNT.labels(endpoint="/batch-predict").inc()
    start = perf_counter()
    try:
        predictions = get_service().predict_many([row.model_dump() for row in payload.rows])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        PREDICTION_LATENCY.observe(perf_counter() - start)
    return {"predictions": predictions, "count": len(predictions)}


@app.get("/metrics")
def prometheus_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
