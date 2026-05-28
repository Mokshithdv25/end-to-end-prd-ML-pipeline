from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gridpulse_ml.config import ARTIFACT_DIR
from gridpulse_ml.data import make_synthetic_ev_sessions
from gridpulse_ml.features import prepare_training_frame
from gridpulse_ml.model import save_artifacts, train_from_frame
from gridpulse_ml.validation import validate_metrics, write_validation_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the GridPulse ML surge-risk model.")
    parser.add_argument("--data-path", type=Path, help="Optional CSV with the training schema.")
    parser.add_argument(
        "--processed-data-path",
        type=Path,
        help="Optional cleaned and feature-engineered training CSV.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=8000,
        help="Synthetic rows to generate if no data path is supplied.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=ARTIFACT_DIR,
        help="Where to write model artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.processed_data_path:
        frame = pd.read_csv(args.processed_data_path)
    elif args.data_path:
        raw_frame = pd.read_csv(args.data_path)
        frame = prepare_training_frame(raw_frame)
    else:
        raw_frame = make_synthetic_ev_sessions(rows=args.rows, seed=args.seed, drift="baseline")
        frame = prepare_training_frame(raw_frame)

    artifact, reference_window = train_from_frame(frame, seed=args.seed)
    saved = save_artifacts(artifact, reference_window, artifact_dir=args.artifact_dir)
    validation_report = validate_metrics(artifact["metrics"])
    validation_report_path = write_validation_report(validation_report, args.artifact_dir)
    if not validation_report["passed"]:
        raise SystemExit(f"model validation failed: {validation_report_path}")

    print(
        json.dumps(
            {
                "model_path": str(saved.model_path),
                "metrics_path": str(saved.metrics_path),
                "reference_path": str(saved.reference_path),
                "validation_report_path": str(validation_report_path),
                "validation": validation_report,
                "metrics": artifact["metrics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
