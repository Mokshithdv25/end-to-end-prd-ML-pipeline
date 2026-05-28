import pytest

from gridpulse_ml.config import RAW_FEATURE_COLUMNS, TARGET_COLUMN
from gridpulse_ml.data import make_synthetic_ev_sessions


def test_synthetic_data_has_expected_schema_and_classes() -> None:
    frame = make_synthetic_ev_sessions(rows=600, seed=7)

    assert list(frame.columns) == RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    assert set(frame[TARGET_COLUMN].unique()) == {0, 1}
    assert frame[RAW_FEATURE_COLUMNS].isna().sum().sum() == 0


def test_drift_mode_changes_operational_distribution() -> None:
    baseline = make_synthetic_ev_sessions(rows=1000, seed=11, drift="baseline")
    current = make_synthetic_ev_sessions(rows=1000, seed=11, drift="demand_surge")

    assert current["traffic_index"].mean() > baseline["traffic_index"].mean()
    assert current["recent_sessions_1h"].mean() > baseline["recent_sessions_1h"].mean()
    assert current["available_ports"].mean() < baseline["available_ports"].mean()


def test_invalid_row_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="rows"):
        make_synthetic_ev_sessions(rows=0)
