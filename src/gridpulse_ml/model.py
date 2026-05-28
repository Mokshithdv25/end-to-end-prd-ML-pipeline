from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gridpulse_ml.config import (
    CATEGORICAL_FEATURES,
    DEFAULT_MODEL_PATH,
    DEFAULT_REFERENCE_PATH,
    FEATURE_COLUMNS,
    MODEL_VERSION,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class SavedArtifacts:
    model_path: Path
    metrics_path: Path
    reference_path: Path
    schema_path: Path
    model_card_path: Path


def build_pipeline(seed: int = 42) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=140,
        max_depth=11,
        min_samples_leaf=6,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def validate_training_frame(frame: pd.DataFrame) -> None:
    missing = [
        column for column in FEATURE_COLUMNS + [TARGET_COLUMN] if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"training frame is missing required columns: {missing}")
    unique_targets = set(frame[TARGET_COLUMN].dropna().astype(int).unique())
    if unique_targets != {0, 1}:
        raise ValueError("training target must contain both 0 and 1 classes")


def select_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.18, 0.82, 65):
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predictions, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return round(best_threshold, 4)


def evaluate_classifier(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probabilities)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "threshold": threshold,
    }


def train_from_frame(frame: pd.DataFrame, seed: int = 42) -> tuple[dict[str, Any], pd.DataFrame]:
    validate_training_frame(frame)
    features = frame[FEATURE_COLUMNS]
    target = frame[TARGET_COLUMN].astype(int)

    x_train, x_valid, y_train, y_valid = train_test_split(
        features,
        target,
        test_size=0.22,
        random_state=seed,
        stratify=target,
    )

    pipeline = build_pipeline(seed=seed)
    pipeline.fit(x_train, y_train)

    validation_probabilities = pipeline.predict_proba(x_valid)[:, 1]
    threshold = select_threshold(y_valid, validation_probabilities)
    metrics = evaluate_classifier(y_valid, validation_probabilities, threshold)

    artifact = {
        "model": pipeline,
        "threshold": threshold,
        "metrics": metrics,
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(UTC).isoformat(),
        "training_rows": int(len(x_train)),
        "validation_rows": int(len(x_valid)),
        "positive_rate": round(float(target.mean()), 4),
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "all": FEATURE_COLUMNS,
            "target": TARGET_COLUMN,
        },
    }

    reference_window = x_train.sample(n=min(3000, len(x_train)), random_state=seed).copy()
    return artifact, reference_window


def render_model_card(artifact: dict[str, Any]) -> str:
    metrics = artifact["metrics"]
    metric_lines = "\n".join(f"- {name}: {value}" for name, value in metrics.items())
    feature_lines = "\n".join(f"- {column}" for column in artifact["features"]["all"])
    return f"""# GridPulse ML Model Card

## Model

- Version: {artifact["model_version"]}
- Trained at: {artifact["trained_at"]}
- Training rows: {artifact["training_rows"]}
- Validation rows: {artifact["validation_rows"]}
- Positive target rate: {artifact["positive_rate"]}

## Intended use

Predict whether an EV charging station is likely to experience short-term demand surge. The
output is designed for operational routing, staffing, and pricing workflows.

## Validation metrics

{metric_lines}

## Feature schema

{feature_lines}

## Monitoring

The production monitor compares recent serving traffic against `training_reference.csv`.
Numeric features use population stability index. Categorical features use total variation
distance.

## Limitations

This demo uses synthetic data so it can run anywhere. For real deployment, replace the
generator with station telemetry, weather, traffic, pricing, and event feeds.
"""


def save_artifacts(
    artifact: dict[str, Any],
    reference_window: pd.DataFrame,
    artifact_dir: str | Path | None = None,
) -> SavedArtifacts:
    base_dir = Path(artifact_dir) if artifact_dir else DEFAULT_MODEL_PATH.parent
    base_dir.mkdir(parents=True, exist_ok=True)

    model_path = base_dir / DEFAULT_MODEL_PATH.name
    metrics_path = base_dir / "metrics.json"
    reference_path = base_dir / DEFAULT_REFERENCE_PATH.name
    schema_path = base_dir / "schema.json"
    model_card_path = base_dir / "model_card.md"

    joblib.dump(artifact, model_path)
    metrics_path.write_text(json.dumps(artifact["metrics"], indent=2) + "\n", encoding="utf-8")
    reference_window.to_csv(reference_path, index=False)
    schema_path.write_text(json.dumps(artifact["features"], indent=2) + "\n", encoding="utf-8")
    model_card_path.write_text(render_model_card(artifact), encoding="utf-8")

    return SavedArtifacts(
        model_path=model_path,
        metrics_path=metrics_path,
        reference_path=reference_path,
        schema_path=schema_path,
        model_card_path=model_card_path,
    )
