from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gridpulse_ml.config import MIN_F1, MIN_ROC_AUC


def validate_metrics(
    metrics: dict[str, float],
    min_roc_auc: float = MIN_ROC_AUC,
    min_f1: float = MIN_F1,
) -> dict[str, Any]:
    checks = {
        "roc_auc": {
            "actual": metrics["roc_auc"],
            "minimum": min_roc_auc,
            "passed": metrics["roc_auc"] >= min_roc_auc,
        },
        "f1": {
            "actual": metrics["f1"],
            "minimum": min_f1,
            "passed": metrics["f1"] >= min_f1,
        },
    }
    passed = all(check["passed"] for check in checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "summary": "model accepted" if passed else "model rejected",
    }


def write_validation_report(report: dict[str, Any], artifact_dir: str | Path) -> Path:
    output_path = Path(artifact_dir) / "validation_report.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output_path
