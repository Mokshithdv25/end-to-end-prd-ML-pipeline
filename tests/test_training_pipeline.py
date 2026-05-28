from gridpulse_ml.config import FEATURE_COLUMNS
from gridpulse_ml.data import make_synthetic_ev_sessions
from gridpulse_ml.features import prepare_training_frame
from gridpulse_ml.model import save_artifacts, train_from_frame
from gridpulse_ml.service import SurgeRiskService


def test_training_saves_artifacts_and_service_predicts(tmp_path) -> None:
    raw_frame = make_synthetic_ev_sessions(rows=1400, seed=23)
    frame = prepare_training_frame(raw_frame)
    artifact, reference = train_from_frame(frame, seed=23)
    saved = save_artifacts(artifact, reference, artifact_dir=tmp_path)

    assert saved.model_path.exists()
    assert saved.metrics_path.exists()
    assert artifact["metrics"]["roc_auc"] >= 0.78
    assert artifact["metrics"]["f1"] >= 0.65

    service = SurgeRiskService(model_path=saved.model_path)
    payload = raw_frame.iloc[0].drop(labels=["surge_risk"]).to_dict()
    prediction = service.predict_one(payload)

    assert 0 <= prediction["surge_probability"] <= 1
    assert "recommendation" in prediction
    assert prediction["model_version"] == artifact["model_version"]


def test_training_frame_contains_engineered_features() -> None:
    raw_frame = make_synthetic_ev_sessions(rows=500, seed=31)
    prepared = prepare_training_frame(raw_frame)

    assert set(FEATURE_COLUMNS).issubset(prepared.columns)
    assert "demand_pressure" in prepared.columns
    assert prepared["demand_pressure"].max() > prepared["demand_pressure"].min()
