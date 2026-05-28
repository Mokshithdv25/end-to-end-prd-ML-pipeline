from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gridpulse_ml.config import DEFAULT_PROCESSED_TRAINING_PATH, DEFAULT_RAW_TRAINING_PATH
from gridpulse_ml.data import make_synthetic_ev_sessions
from gridpulse_ml.features import prepare_training_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare GridPulse ML training data.")
    parser.add_argument("--input-path", type=Path, help="Optional raw CSV to process.")
    parser.add_argument("--raw-output-path", type=Path, default=DEFAULT_RAW_TRAINING_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_PROCESSED_TRAINING_PATH)
    parser.add_argument("--rows", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_path:
        raw = pd.read_csv(args.input_path)
    else:
        raw = make_synthetic_ev_sessions(rows=args.rows, seed=args.seed, drift="baseline")
        args.raw_output_path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(args.raw_output_path, index=False)

    processed = prepare_training_frame(raw)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(args.output_path, index=False)

    print(
        json.dumps(
            {
                "raw_path": str(args.input_path or args.raw_output_path),
                "processed_path": str(args.output_path),
                "rows": len(processed),
                "columns": list(processed.columns),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
