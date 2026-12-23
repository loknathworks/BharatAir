"""Unit tests for leakage-safe feature engineering (offline only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.settings import LAG_HOURS, ROLLING_WINDOWS, TARGET_COLUMN, WEATHER_COLUMNS
from src.feature_engineering import (
    CALENDAR_FEATURES,
    DIFF_FEATURES,
    build_forecast_row,
    build_training_features,
    city_feature_name,
    defaults_from_enriched,
    feature_columns_for,
)


def make_city_frame(
    city: str = "Delhi",
    hours: int = 220,
    start: str = "2026-03-01 00:00",
) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=hours, freq="h")
    steps = np.arange(hours, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "city": city,
            "aqi_cpcb": 50.0 + 0.5 * steps,
            "temperature_2m": 25.0,
            "relative_humidity_2m": 50.0,
            "wind_speed_10m": 10.0,
        }
    )


def test_feature_columns_are_canonical_and_unique() -> None:
    cities = ["Delhi", "Indore"]
    columns = feature_columns_for(cities)
    assert len(columns) == len(set(columns))
    assert columns[: len(CALENDAR_FEATURES)] == CALENDAR_FEATURES
    for weather in WEATHER_COLUMNS:
        assert weather in columns
    for hour in LAG_HOURS:
        assert f"aqi_lag_{hour}" in columns
    for window in ROLLING_WINDOWS:
        for stat in ("mean", "std", "min", "max"):
            assert f"aqi_roll_{window}_{stat}" in columns
    for diff in DIFF_FEATURES:
        assert diff in columns
    assert city_feature_name("Delhi") == "city_delhi"
    assert city_feature_name("New Delhi") == "city_new_delhi"
    assert columns[-2:] == ["city_delhi", "city_indore"]


def test_training_features_wait_for_full_history_and_use_past_values_only() -> None:
    data = make_city_frame(hours=220)
    X, y, enriched = build_training_features(data, ["Delhi"])

    # 168-hour lags/rolling windows need 168 earlier rows before a row is usable.
    assert len(X) == 220 - 168 == len(y) == len(enriched)
    assert X.shape[1] == len(feature_columns_for(["Delhi"]))
    assert not X.isna().any().any()
    assert not y.isna().any()

    targets = data["aqi_cpcb"].to_numpy()
    first_index = 168
    first = X.iloc[0]
    # The first feature row is for hour 168 and only sees targets 0..167.
    assert enriched["timestamp"].iloc[0] == data["timestamp"].iloc[first_index]
    assert y.iloc[0] == pytest.approx(targets[first_index])
    assert first["aqi_lag_1"] == pytest.approx(targets[first_index - 1])
    assert first["aqi_lag_168"] == pytest.approx(targets[first_index - 168])
    assert first["aqi_roll_6_mean"] == pytest.approx(np.mean(targets[first_index - 6 : first_index]))
    assert first["aqi_roll_6_max"] == pytest.approx(np.max(targets[first_index - 6 : first_index]))
    assert first["aqi_roll_168_mean"] == pytest.approx(np.mean(targets[:first_index]))
    # The current target must never enter its own lag/rolling features.
    assert first["aqi_roll_6_max"] < targets[first_index]
    assert first["aqi_diff_1_24"] == pytest.approx(targets[first_index - 1] - targets[first_index - 24])
    assert first["hour"] == float(data["timestamp"].iloc[first_index].hour)
    assert first["city_delhi"] == 1.0


def test_future_targets_do_not_change_earlier_feature_rows() -> None:
    data = make_city_frame(hours=220)
    X_before, _, enriched_before = build_training_features(data, ["Delhi"])

    changed = data.copy()
    cutoff = 180
    changed.loc[changed.index >= cutoff, "aqi_cpcb"] = 400.0
    X_after, _, enriched_after = build_training_features(changed, ["Delhi"])

    unaffected = enriched_before["timestamp"] <= data["timestamp"].iloc[cutoff]
    assert unaffected.sum() > 5
    pd.testing.assert_frame_equal(
        X_before.loc[unaffected].reset_index(drop=True),
        X_after.loc[unaffected].reset_index(drop=True),
    )
    # Rows after the cutoff do pick up the changed past values (and target).
    assert not X_before.iloc[-1].equals(X_after.iloc[-1])
    assert (enriched_after["timestamp"] > data["timestamp"].iloc[cutoff]).sum() > 0


def test_training_features_keep_cities_independent() -> None:
    delhi = make_city_frame("Delhi", hours=200)
    indore = make_city_frame("Indore", hours=200)
    indore["aqi_cpcb"] = indore["aqi_cpcb"] + 80.0
    combined = pd.concat([delhi, indore], ignore_index=True)

    X, y, enriched = build_training_features(combined, ["Delhi", "Indore"])
    assert len(X) == 2 * (200 - 168)

    delhi_rows = enriched["city"] == "Delhi"
    indore_rows = enriched["city"] == "Indore"
    assert X.loc[delhi_rows, "city_delhi"].eq(1.0).all()
    assert X.loc[delhi_rows, "city_indore"].eq(0.0).all()
    assert X.loc[indore_rows, "city_indore"].eq(1.0).all()
    # Indore's lag-1 feature must come from Indore's own previous target, never Delhi's.
    first_indore = X.loc[indore_rows].iloc[0]
    indore_targets = indore["aqi_cpcb"].to_numpy()
    assert first_indore["aqi_lag_1"] == pytest.approx(indore_targets[167])
    assert first_indore["aqi_lag_168"] == pytest.approx(indore_targets[0])


def test_training_features_validate_inputs_and_complete_rows() -> None:
    with pytest.raises(ValueError):
        build_training_features(pd.DataFrame({"timestamp": [], "city": []}), ["Delhi"])
    short = make_city_frame(hours=100)
    with pytest.raises(ValueError):
        build_training_features(short, ["Delhi"])

    # A missing weather value leaves that row unusable; the target is never imputed.
    data = make_city_frame(hours=180)
    data.loc[170, "temperature_2m"] = np.nan
    X, _, enriched = build_training_features(data, ["Delhi"])
    assert data["timestamp"].iloc[170] not in set(enriched["timestamp"])
    assert len(X) == 180 - 168 - 1


def test_build_forecast_row_matches_training_features_for_same_timestamp() -> None:
    data = make_city_frame(hours=200)
    X, _, enriched = build_training_features(data, ["Delhi"])
    feature_names = feature_columns_for(["Delhi"])

    row_index = 3
    timestamp = enriched["timestamp"].iloc[row_index]
    history_before = data[data["timestamp"] < timestamp]["aqi_cpcb"].to_numpy()
    assert len(history_before) == 168 + row_index

    weather = {"temperature_2m": 25.0, "relative_humidity_2m": 50.0, "wind_speed_10m": 10.0}
    row = build_forecast_row(
        history_values=history_before,
        timestamp=timestamp,
        weather=weather,
        city="Delhi",
        city_list=["Delhi"],
        feature_names=feature_names,
        defaults={},
    )
    assert row.shape == (1, len(feature_names))
    np.testing.assert_allclose(row.ravel(), X.iloc[row_index].to_numpy(), rtol=1e-9, atol=1e-9)
    assert row.ravel()[feature_names.index("aqi_lag_1")] == pytest.approx(history_before[-1])


def test_build_forecast_row_handles_unseen_city_missing_weather_and_defaults() -> None:
    data = make_city_frame(hours=200)
    _, _, enriched = build_training_features(data, ["Delhi"])
    defaults = defaults_from_enriched(enriched)
    feature_names = feature_columns_for(["Delhi", "Indore"])
    history = data["aqi_cpcb"].to_numpy()[:168]

    row = build_forecast_row(
        history_values=history,
        timestamp=pd.Timestamp("2026-03-09 08:00"),
        weather={"temperature_2m": float("nan"), "wind_speed_10m": 12.0},
        city="Surat",  # not a preset training city
        city_list=["Delhi", "Indore"],
        feature_names=feature_names,
        defaults=defaults,
    ).ravel()
    values = dict(zip(feature_names, row))
    assert values["city_delhi"] == 0.0 and values["city_indore"] == 0.0
    # Missing/NaN weather falls back to training medians from defaults.
    assert values["temperature_2m"] == pytest.approx(defaults["temperature_2m"])
    assert values["relative_humidity_2m"] == pytest.approx(defaults["relative_humidity_2m"])
    assert values["wind_speed_10m"] == pytest.approx(12.0)
    assert np.isfinite(row).all()

    # A city name matches case-insensitively ("indore" -> city_indore = 1).
    indore_row = build_forecast_row(
        history_values=history,
        timestamp=pd.Timestamp("2026-03-09 08:00"),
        weather=None,
        city="indore",
        city_list=["Delhi", "Indore"],
        feature_names=feature_names,
        defaults=defaults,
    ).ravel()
    indore_values = dict(zip(feature_names, indore_row))
    assert indore_values["city_indore"] == 1.0
    assert indore_values["city_delhi"] == 0.0


def test_defaults_from_enriched_returns_numeric_medians() -> None:
    data = make_city_frame(hours=200)
    _, _, enriched = build_training_features(data, ["Delhi"])
    enriched.loc[enriched.index[:10], "temperature_2m"] = np.nan
    defaults = defaults_from_enriched(enriched)
    assert defaults[TARGET_COLUMN] == pytest.approx(enriched[TARGET_COLUMN].median())
    assert defaults["aqi_lag_1"] == pytest.approx(enriched["aqi_lag_1"].median())
    assert isinstance(defaults["temperature_2m"], float)
