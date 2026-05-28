from gridpulse_ml.data import make_synthetic_ev_sessions
from gridpulse_ml.features import prepare_inference_frame
from gridpulse_ml.monitoring import compute_drift_report, write_monitoring_report


def test_monitoring_detects_demand_surge_drift(tmp_path) -> None:
    reference = prepare_inference_frame(
        make_synthetic_ev_sessions(rows=1400, seed=3, drift="baseline")
    )
    current = prepare_inference_frame(
        make_synthetic_ev_sessions(rows=1400, seed=4, drift="demand_surge")
    )

    report = compute_drift_report(reference, current)
    json_path, markdown_path = write_monitoring_report(report, tmp_path)

    assert report["recommendation"] in {"watch", "retrain"}
    assert report["numeric_psi"]["recent_sessions_1h"] >= 0.1
    assert json_path.exists()
    assert markdown_path.exists()
