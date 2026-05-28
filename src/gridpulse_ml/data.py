from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from gridpulse_ml.config import RAW_FEATURE_COLUMNS, TARGET_COLUMN

REGION_EFFECT = {
    "urban_core": 0.65,
    "airport": 0.55,
    "campus": 0.15,
    "suburban": -0.2,
    "highway": 0.1,
}

REGION_PROBABILITIES = {
    "urban_core": 0.32,
    "suburban": 0.26,
    "airport": 0.13,
    "highway": 0.17,
    "campus": 0.12,
}


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def make_synthetic_ev_sessions(
    rows: int = 8000,
    seed: int = 42,
    drift: str | None = None,
) -> pd.DataFrame:
    """Create a reproducible EV charging surge-risk dataset.

    The generator intentionally combines operational signals that a real charging
    network would observe: traffic, events, grid carbon intensity, price, weather,
    station capacity, and recent demand.
    """
    if rows <= 0:
        raise ValueError("rows must be greater than zero")

    drift_modes = {None, "baseline", "demand_surge", "weather_shift"}
    if drift not in drift_modes:
        raise ValueError(f"drift must be one of {sorted(str(mode) for mode in drift_modes)}")

    rng = np.random.default_rng(seed)
    station_ids = np.array([f"ST-{idx:03d}" for idx in range(1, 31)])
    regions = np.array(list(REGION_PROBABILITIES))
    region_probs = np.array(list(REGION_PROBABILITIES.values()))

    station_id = rng.choice(station_ids, size=rows)
    region = rng.choice(regions, size=rows, p=region_probs)
    hour = rng.integers(0, 24, size=rows)
    day_of_week = rng.integers(0, 7, size=rows)
    is_weekend = (day_of_week >= 5).astype(int)
    is_peak_hour = np.isin(hour, [7, 8, 9, 16, 17, 18]).astype(int)

    temperature_c = rng.normal(22 + 7 * np.sin((hour - 8) / 24 * 2 * np.pi), 5.5, size=rows)
    humidity_pct = np.clip(rng.normal(45, 18, size=rows), 8, 96)
    precip_mm = rng.gamma(shape=0.8, scale=1.3, size=rows) * rng.binomial(1, 0.18, size=rows)

    region_traffic_offset = pd.Series(region).map(
        {"urban_core": 18, "airport": 14, "campus": 7, "highway": 9, "suburban": -2}
    ).to_numpy()
    traffic_index = np.clip(
        rng.normal(44 + 16 * is_peak_hour + region_traffic_offset, 13, size=rows),
        0,
        100,
    )

    local_event_score = np.clip(
        rng.gamma(shape=1.8, scale=1.2, size=rows)
        + rng.binomial(1, 0.11, size=rows) * rng.uniform(3, 7, size=rows),
        0,
        10,
    )

    grid_carbon_intensity = np.clip(
        rng.normal(330 + 18 * is_peak_hour + 0.8 * temperature_c, 45, size=rows),
        130,
        620,
    )
    energy_price_cents_kwh = np.clip(
        rng.normal(
            23 + 4.5 * is_peak_hour + 0.045 * grid_carbon_intensity + 0.4 * local_event_score,
            4.8,
            size=rows,
        ),
        8,
        68,
    )
    available_ports = np.clip(
        rng.poisson(lam=8 - 2.2 * is_peak_hour - 0.22 * local_event_score, size=rows) + 1,
        1,
        22,
    )
    recent_sessions_1h = np.clip(
        rng.poisson(
            lam=4.5
            + 0.09 * traffic_index
            + 0.55 * local_event_score
            + 2.8 * is_peak_hour
            + 1.4 * is_weekend,
            size=rows,
        ),
        0,
        45,
    )
    avg_session_kwh = np.clip(rng.normal(23 + 0.18 * temperature_c, 6.5, size=rows), 6, 62)

    if drift == "demand_surge":
        traffic_index = np.clip(traffic_index + rng.normal(10, 4, size=rows), 0, 100)
        local_event_score = np.clip(local_event_score + rng.uniform(1.5, 3.5, size=rows), 0, 10)
        available_ports = np.clip(available_ports - rng.integers(1, 4, size=rows), 1, 22)
        recent_sessions_1h = np.clip(recent_sessions_1h + rng.poisson(5, size=rows), 0, 60)
        energy_price_cents_kwh = np.clip(
            energy_price_cents_kwh + rng.normal(5, 2, size=rows), 8, 78
        )
    elif drift == "weather_shift":
        temperature_c = np.clip(temperature_c + rng.normal(8, 3, size=rows), -5, 48)
        humidity_pct = np.clip(humidity_pct - rng.normal(9, 4, size=rows), 5, 96)
        grid_carbon_intensity = np.clip(
            grid_carbon_intensity + rng.normal(35, 12, size=rows), 130, 700
        )

    region_effect = pd.Series(region).map(REGION_EFFECT).to_numpy()
    station_number = pd.Series(station_id).str[-3:].astype(int).to_numpy()
    station_effect = ((station_number % 8) - 3.5) * 0.07

    logit = (
        -5.8
        + 0.052 * traffic_index
        + 0.34 * local_event_score
        + 0.11 * recent_sessions_1h
        - 0.18 * available_ports
        + 0.032 * (temperature_c - 22)
        + 0.022 * (energy_price_cents_kwh - 30)
        + 0.0045 * (grid_carbon_intensity - 330)
        + 0.47 * is_peak_hour
        + 0.22 * is_weekend
        + region_effect
        + station_effect
        + rng.normal(0, 0.42, size=rows)
    )
    surge_probability = _sigmoid(logit)
    surge_risk = rng.binomial(1, surge_probability)

    frame = pd.DataFrame(
        {
            "station_id": station_id,
            "region": region,
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "temperature_c": temperature_c.round(2),
            "humidity_pct": humidity_pct.round(2),
            "precip_mm": precip_mm.round(2),
            "traffic_index": traffic_index.round(2),
            "local_event_score": local_event_score.round(2),
            "grid_carbon_intensity": grid_carbon_intensity.round(2),
            "energy_price_cents_kwh": energy_price_cents_kwh.round(2),
            "available_ports": available_ports.astype(int),
            "recent_sessions_1h": recent_sessions_1h.astype(int),
            "avg_session_kwh": avg_session_kwh.round(2),
            TARGET_COLUMN: surge_risk.astype(int),
        }
    )

    return frame[RAW_FEATURE_COLUMNS + [TARGET_COLUMN]]


def write_dataset(
    path: str | Path,
    rows: int = 8000,
    seed: int = 42,
    drift: str | None = None,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_ev_sessions(rows=rows, seed=seed, drift=drift).to_csv(output_path, index=False)
    return output_path
