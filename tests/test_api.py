import pytest


def test_api_health_and_prediction(tmp_path, monkeypatch) -> None:
    pytest.importorskip("fastapi")

    from fastapi.testclient import TestClient

    from gridpulse_ml.api import app, get_service
    from gridpulse_ml.data import make_synthetic_ev_sessions
    from gridpulse_ml.features import prepare_training_frame
    from gridpulse_ml.model import save_artifacts, train_from_frame

    raw_frame = make_synthetic_ev_sessions(rows=1200, seed=71)
    training_frame = prepare_training_frame(raw_frame)
    artifact, reference = train_from_frame(training_frame, seed=71)
    saved = save_artifacts(artifact, reference, artifact_dir=tmp_path)

    monkeypatch.setenv("MODEL_PATH", str(saved.model_path))
    get_service.cache_clear()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    payload = raw_frame.iloc[0].drop(labels=["surge_risk"]).to_dict()
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["surge_probability"] <= 1
    assert "recommendation" in body
