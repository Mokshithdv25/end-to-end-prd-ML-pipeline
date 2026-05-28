from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gridpulse_ml.config import (
    ARTIFACT_DIR,
    CATEGORICAL_FEATURES,
    DEFAULT_REFERENCE_PATH,
    NUMERIC_FEATURES,
    REPORT_DIR,
)
from gridpulse_ml.data import make_synthetic_ev_sessions
from gridpulse_ml.features import prepare_inference_frame


def population_stability_index(expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
    expected_clean = expected.dropna().astype(float)
    actual_clean = actual.dropna().astype(float)
    if expected_clean.empty or actual_clean.empty:
        return 0.0

    edges = np.unique(np.quantile(expected_clean, np.linspace(0, 1, buckets + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts = pd.cut(expected_clean, bins=edges, include_lowest=True).value_counts(
        sort=False
    )
    actual_counts = pd.cut(actual_clean, bins=edges, include_lowest=True).value_counts(
        sort=False
    )

    expected_pct = np.clip(
        expected_counts.to_numpy(dtype=float) / len(expected_clean), 0.0001, None
    )
    actual_pct = np.clip(actual_counts.to_numpy(dtype=float) / len(actual_clean), 0.0001, None)
    return round(float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))), 4)


def categorical_total_variation(expected: pd.Series, actual: pd.Series) -> float:
    expected_dist = expected.astype(str).value_counts(normalize=True)
    actual_dist = actual.astype(str).value_counts(normalize=True)
    categories = sorted(set(expected_dist.index).union(set(actual_dist.index)))
    distance = 0.5 * sum(
        abs(actual_dist.get(category, 0.0) - expected_dist.get(category, 0.0))
        for category in categories
    )
    return round(float(distance), 4)


def compute_drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, Any]:
    numeric_signals = {
        column: population_stability_index(reference[column], current[column])
        for column in NUMERIC_FEATURES
        if column in reference.columns and column in current.columns
    }
    categorical_signals = {
        column: categorical_total_variation(reference[column], current[column])
        for column in CATEGORICAL_FEATURES
        if column in reference.columns and column in current.columns
    }

    high_numeric = {name: value for name, value in numeric_signals.items() if value >= 0.25}
    watch_numeric = {name: value for name, value in numeric_signals.items() if 0.1 <= value < 0.25}
    high_categorical = {name: value for name, value in categorical_signals.items() if value >= 0.2}
    watch_categorical = {
        name: value for name, value in categorical_signals.items() if 0.08 <= value < 0.2
    }

    if high_numeric or high_categorical:
        recommendation = "retrain"
        status = "drift_detected"
    elif watch_numeric or watch_categorical:
        recommendation = "watch"
        status = "watch"
    else:
        recommendation = "healthy"
        status = "healthy"

    return {
        "created_at": datetime.now(UTC).isoformat(),
        "status": status,
        "recommendation": recommendation,
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "numeric_psi": numeric_signals,
        "categorical_tvd": categorical_signals,
        "alerts": {
            "numeric_high": high_numeric,
            "numeric_watch": watch_numeric,
            "categorical_high": high_categorical,
            "categorical_watch": watch_categorical,
        },
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    numeric_lines = "\n".join(
        f"- {name}: {value}" for name, value in sorted(report["numeric_psi"].items())
    )
    categorical_lines = "\n".join(
        f"- {name}: {value}" for name, value in sorted(report["categorical_tvd"].items())
    )
    return f"""# GridPulse ML Drift Report

- Created at: {report["created_at"]}
- Status: {report["status"]}
- Recommendation: {report["recommendation"]}
- Reference rows: {report["reference_rows"]}
- Current rows: {report["current_rows"]}

## Numeric PSI

{numeric_lines}

## Categorical Total Variation Distance

{categorical_lines}

## Alert details

```json
{json.dumps(report["alerts"], indent=2)}
```
"""


def write_monitoring_report(
    report: dict[str, Any],
    report_dir: str | Path = REPORT_DIR,
) -> tuple[Path, Path]:
    output_dir = Path(report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "drift_report.json"
    markdown_path = output_dir / "drift_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GridPulse ML drift monitoring.")
    parser.add_argument(
        "--reference-path",
        type=Path,
        help="Reference CSV. Defaults to artifact baseline.",
    )
    parser.add_argument("--current-path", type=Path, help="Current production-like CSV window.")
    parser.add_argument(
        "--rows",
        type=int,
        default=3000,
        help="Rows to generate when current-path is omitted.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=99,
        help="Random seed for generated current window.",
    )
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_path = args.reference_path or args.artifact_dir / DEFAULT_REFERENCE_PATH.name
    if reference_path.exists():
        reference = pd.read_csv(reference_path)
    else:
        reference = prepare_inference_frame(
            make_synthetic_ev_sessions(rows=args.rows, seed=args.seed, drift="baseline")
        )

    if args.current_path:
        current = prepare_inference_frame(pd.read_csv(args.current_path))
    else:
        current = prepare_inference_frame(
            make_synthetic_ev_sessions(rows=args.rows, seed=args.seed + 1, drift="demand_surge")
        )

    report = compute_drift_report(reference, current)
    json_path, markdown_path = write_monitoring_report(report, args.report_dir)
    print(
        json.dumps(
            {
                "json_path": str(json_path),
                "markdown_path": str(markdown_path),
                "status": report["status"],
                "recommendation": report["recommendation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
