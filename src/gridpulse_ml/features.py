from __future__ import annotations

import pandas as pd

from gridpulse_ml.config import (
    FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
)

REGION_VALUES = {"urban_core", "suburban", "airport", "highway", "campus"}


def validate_raw_frame(frame: pd.DataFrame, require_target: bool = True) -> None:
    expected = RAW_FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError(f"raw frame is missing required columns: {missing}")

    if frame[RAW_FEATURE_COLUMNS].isna().any().any():
        raise ValueError("raw frame contains missing feature values")

    invalid_regions = (
        set(frame["region"].astype(str).str.strip().str.lower().unique()) - REGION_VALUES
    )
    if invalid_regions:
        raise ValueError(f"raw frame contains unsupported regions: {sorted(invalid_regions)}")

    if require_target:
        target_values = set(frame[TARGET_COLUMN].dropna().astype(int).unique())
        if target_values != {0, 1}:
            raise ValueError("training target must contain both 0 and 1 classes")


def clean_raw_sessions(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned["station_id"] = cleaned["station_id"].astype(str).str.strip().str.upper()
    cleaned["region"] = cleaned["region"].astype(str).str.strip().str.lower()

    bounds = {
        "hour": (0, 23),
        "day_of_week": (0, 6),
        "is_weekend": (0, 1),
        "humidity_pct": (0, 100),
        "precip_mm": (0, None),
        "traffic_index": (0, 100),
        "local_event_score": (0, 10),
        "grid_carbon_intensity": (0, None),
        "energy_price_cents_kwh": (0, None),
        "available_ports": (0, None),
        "recent_sessions_1h": (0, None),
        "avg_session_kwh": (0, None),
    }
    for column, (lower, upper) in bounds.items():
        cleaned[column] = pd.to_numeric(cleaned[column], errors="raise")
        cleaned[column] = cleaned[column].clip(lower=lower, upper=upper)

    for column in ["hour", "day_of_week", "is_weekend", "available_ports", "recent_sessions_1h"]:
        cleaned[column] = cleaned[column].round().astype(int)

    return cleaned


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame.copy()
    features["is_peak_hour"] = features["hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)
    features["demand_pressure"] = (
        features["recent_sessions_1h"] / (features["available_ports"].clip(lower=1))
    ).round(4)
    features["ports_per_recent_session"] = (
        features["available_ports"] / (features["recent_sessions_1h"] + 1)
    ).round(4)
    features["event_traffic_interaction"] = (
        features["local_event_score"] * features["traffic_index"] / 100
    ).round(4)
    features["price_to_carbon_ratio"] = (
        features["energy_price_cents_kwh"] / (features["grid_carbon_intensity"].clip(lower=1))
    ).round(6)
    features["weather_stress_index"] = (
        (features["temperature_c"] - 22).clip(lower=0) * 0.7
        + features["humidity_pct"] * 0.03
        + features["precip_mm"].clip(upper=12) * 0.5
    ).round(4)
    return features


def prepare_training_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    validate_raw_frame(raw_frame, require_target=True)
    cleaned = clean_raw_sessions(raw_frame)
    prepared = add_engineered_features(cleaned)
    return prepared[FEATURE_COLUMNS + [TARGET_COLUMN]]


def prepare_inference_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    validate_raw_frame(raw_frame, require_target=False)
    cleaned = clean_raw_sessions(raw_frame)
    prepared = add_engineered_features(cleaned)
    return prepared[FEATURE_COLUMNS]
