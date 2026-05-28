from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from gridpulse_ml.config import DEFAULT_MODEL_PATH, RAW_FEATURE_COLUMNS
from gridpulse_ml.features import prepare_inference_frame


def recommendation_for_probability(probability: float, threshold: float) -> str:
    if probability >= max(0.78, threshold + 0.18):
        return (
            "activate surge playbook: reserve ports, raise staffing alert, "
            "and notify routing partners"
        )
    if probability >= threshold:
        return "prepare mitigation: monitor queue depth and pre-stage overflow routing"
    if probability >= max(0.35, threshold - 0.12):
        return "watch closely: keep station in elevated monitoring"
    return "normal operations"


class SurgeRiskService:
    def __init__(self, model_path: str | Path | None = None) -> None:
        resolved_path = Path(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"model artifact not found at {resolved_path}. Run `make train` before serving."
            )
        self.model_path = resolved_path
        self.artifact: dict[str, Any] = joblib.load(resolved_path)
        self.model = self.artifact["model"]
        self.threshold = float(self.artifact["threshold"])

    @property
    def info(self) -> dict[str, Any]:
        return {
            "model_path": str(self.model_path),
            "model_version": self.artifact["model_version"],
            "trained_at": self.artifact["trained_at"],
            "threshold": self.threshold,
            "metrics": self.artifact["metrics"],
            "features": self.artifact["features"],
        }

    def predict_one(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        missing = [column for column in RAW_FEATURE_COLUMNS if column not in payload]
        if missing:
            raise ValueError(f"payload is missing required features: {missing}")

        raw_frame = pd.DataFrame([{column: payload[column] for column in RAW_FEATURE_COLUMNS}])
        frame = prepare_inference_frame(raw_frame)
        probability = float(self.model.predict_proba(frame)[0, 1])
        return {
            "surge_probability": round(probability, 4),
            "surge_risk": bool(probability >= self.threshold),
            "decision_threshold": self.threshold,
            "recommendation": recommendation_for_probability(probability, self.threshold),
            "model_version": self.artifact["model_version"],
        }

    def predict_many(self, payloads: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [self.predict_one(payload) for payload in payloads]
