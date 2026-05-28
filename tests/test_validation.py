from gridpulse_ml.validation import validate_metrics


def test_validation_gate_accepts_strong_model_metrics() -> None:
    report = validate_metrics({"roc_auc": 0.84, "f1": 0.7})

    assert report["passed"] is True
    assert report["summary"] == "model accepted"


def test_validation_gate_rejects_weak_model_metrics() -> None:
    report = validate_metrics({"roc_auc": 0.62, "f1": 0.51})

    assert report["passed"] is False
    assert report["checks"]["roc_auc"]["passed"] is False
