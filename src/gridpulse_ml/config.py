from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_VERSION = "2026.05.0"
TARGET_COLUMN = "surge_risk"

RAW_NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "temperature_c",
    "humidity_pct",
    "precip_mm",
    "traffic_index",
    "local_event_score",
    "grid_carbon_intensity",
    "energy_price_cents_kwh",
    "available_ports",
    "recent_sessions_1h",
    "avg_session_kwh",
]

RAW_CATEGORICAL_FEATURES = [
    "station_id",
    "region",
]

ENGINEERED_NUMERIC_FEATURES = [
    "is_peak_hour",
    "demand_pressure",
    "ports_per_recent_session",
    "event_traffic_interaction",
    "price_to_carbon_ratio",
    "weather_stress_index",
]

NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
CATEGORICAL_FEATURES = RAW_CATEGORICAL_FEATURES
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RAW_FEATURE_COLUMNS = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

DEFAULT_MODEL_PATH = ARTIFACT_DIR / "model.joblib"
DEFAULT_REFERENCE_PATH = ARTIFACT_DIR / "training_reference.csv"
DEFAULT_RAW_TRAINING_PATH = DATA_DIR / "raw" / "ev_station_events.csv"
DEFAULT_PROCESSED_TRAINING_PATH = DATA_DIR / "processed" / "training_features.csv"

MIN_ROC_AUC = 0.78
MIN_F1 = 0.64
