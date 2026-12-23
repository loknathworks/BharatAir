"""Offline tests for recursive forecasting, backtesting, summaries and artifact loading.

These tests use a tiny fake model and synthetic history so they need neither
network access nor the real trained model file.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import feature_columns_for
from src.forecasting import (
    ForecastError,
    ModelNotFoundError,
    artifact_exists,
    backtest_recent,
    generate_forecast,
    hourly_to_daily,
    load_artifact,
    summarize_forecast,
)
from src.preprocessing import aqi_category

CITY_LIST = ["Delhi", "Indore"]


class RecordingConstantModel:
    """Fake sklearn-like model: returns a constant and records the feature frames it saw."""

    def __init__(self, value: float = 123.0) -> None:
        self.value = value
        self.calls: list[pd.DataFrame] = []

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.calls.append(pd.DataFrame(X).copy())
        return np.full(len(X), self.value, dtype=float)


def make_history(
    hours: int = 220,
    start: str = "2026-02-01 00:00",
    city: str = "Delhi",
    extra_weather_hours: int = 0,
    weather_after_anchor: float | None = None,
) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=hours + extra_weather_hours, freq="h")
    steps = np.arange(len(timestamps), dtype=float)
    aqi = 90.0 + 15.0 * np.sin(steps / 24.0 * 2 * np.pi) + 5.0 * np.sin(steps / 168.0 * 2 * np.pi)

    temperature = np.full(len(timestamps), 24.0)
    if extra_weather_hours and weather_after_anchor is not None:
        temperature[hours:] = weather_after_anchor

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "city": city,
            "aqi_cpcb": aqi,
            "dominant_pollutant": "pm2_5",
            "temperature_2m": temperature,
            "relative_humidity_2m": 55.0,
            "wind_speed_10m": 9.0,
        }
    )
    # Future weather-only rows carry no observed AQI.
    frame.loc[hours:, ["aqi_cpcb", "dominant_pollutant"]] = np.nan
    return frame


def make_artifact(model: RecordingConstantModel | None = None) -> dict:
    return {
        "model": model or RecordingConstantModel(),
        "feature_names": feature_columns_for(CITY_LIST),
        "city_list": CITY_LIST,
        "defaults": {},
        "default_city": "Delhi",
        # Round RMSE of 1.0, 1.5, 2.0 ... by lead hour.
        "horizon_rmse": [1.0 + 0.5 * index for index in range(168)],
        "test_metrics": {"rmse": 4.0},
    }


def make_bundle(history: pd.DataFrame, anchor_time=None) -> dict:
    observed = history[history["aqi_cpcb"].notna()]
    if anchor_time is None:
        anchor_time = observed["timestamp"].max()
    return {"history": history, "city": "Delhi", "anchor_time": anchor_time}


# ---------------------------------------------------------------------------
# generate_forecast
# ---------------------------------------------------------------------------
def test_generate_forecast_returns_expected_horizons_and_columns() -> None:
    bundle = make_bundle(make_history(hours=220))
    artifact = make_artifact()
    origin = bundle["anchor_time"]

    for horizon in (1, 24, 48, 168):
        forecast = generate_forecast(bundle, artifact, horizon_hours=horizon)
        assert len(forecast) == horizon
        assert forecast["horizon_hours"].tolist() == list(range(1, horizon + 1))
        assert forecast["origin_time"].iloc[0] == origin
        assert forecast["city"].iloc[0] == "Delhi"
        # Target timestamps start one hour after the origin and are hourly.
        assert forecast["timestamp"].iloc[0] == origin + pd.Timedelta(hours=1)
        assert forecast["timestamp"].iloc[-1] == origin + pd.Timedelta(hours=horizon)
        assert (forecast["aqi_predicted"] == 123.0).all()
        assert forecast["category"].tolist() == [aqi_category(123.0)] * horizon
        for column in ("lower_95", "upper_95", "rmse", "category"):
            assert column in forecast.columns
        assert forecast["lower_95"].between(0, 500).all()
        assert forecast["upper_95"].between(0, 500).all()


def test_generate_forecast_bands_use_horizon_rmse_and_widen() -> None:
    bundle = make_bundle(make_history(hours=220))
    artifact = make_artifact()
    forecast = generate_forecast(bundle, artifact, horizon_hours=48)

    first, last = forecast.iloc[0], forecast.iloc[-1]
    assert first["rmse"] == pytest.approx(1.0)
    assert first["lower_95"] == pytest.approx(123.0 - 1.96 * 1.0, abs=0.1)
    assert first["upper_95"] == pytest.approx(123.0 + 1.96 * 1.0, abs=0.1)
    assert last["rmse"] == pytest.approx(1.0 + 0.5 * 47)
    widths = (forecast["upper_95"] - forecast["lower_95"]).to_numpy()
    assert np.all(np.diff(widths) > 0)


def test_generate_forecast_uses_future_weather_forecast_rows() -> None:
    history = make_history(hours=220, extra_weather_hours=48, weather_after_anchor=31.5)
    bundle = make_bundle(history)
    model = RecordingConstantModel()
    artifact = make_artifact(model)

    forecast = generate_forecast(bundle, artifact, horizon_hours=24)
    assert len(model.calls) == 24
    first_features = model.calls[0].iloc[0]
    assert first_features["temperature_2m"] == pytest.approx(31.5)
    assert first_features["relative_humidity_2m"] == pytest.approx(55.0)
    # Calendar feature for the target timestamp.
    assert first_features["hour"] == float(forecast["timestamp"].iloc[0].hour)


def test_future_actual_aqi_never_influences_forecast_from_origin() -> None:
    history = make_history(hours=220)
    origin = history["timestamp"].iloc[190]
    artifact = make_artifact(RecordingConstantModel())

    clean = generate_forecast(make_bundle(history), artifact, horizon_hours=12, origin_time=origin)

    tampered_history = history.copy()
    # Wild "actual" values after the origin must be ignored by the model.
    tampered_history.loc[tampered_history["timestamp"] > origin, "aqi_cpcb"] = 499.0
    tampered_model = RecordingConstantModel()
    tampered = generate_forecast(
        make_bundle(tampered_history), make_artifact(tampered_model), horizon_hours=12, origin_time=origin
    )

    pd.testing.assert_frame_equal(clean, tampered)
    # The first forecast row only saw AQI values at or before the origin.
    origin_position = int(np.where(history["timestamp"].to_numpy() == origin.to_datetime64())[0][0])
    expected_last_lag = history["aqi_cpcb"].iloc[origin_position]
    first_features = tampered_model.calls[0].iloc[0]
    assert first_features["aqi_lag_1"] == pytest.approx(expected_last_lag)
    assert first_features["aqi_lag_1"] != pytest.approx(499.0)


def test_generate_forecast_rejects_bad_horizons_and_insufficient_history() -> None:
    bundle = make_bundle(make_history(hours=220))
    artifact = make_artifact()
    for bad in (0, -5, 169, 500):
        with pytest.raises(ForecastError):
            generate_forecast(bundle, artifact, horizon_hours=bad)

    empty_bundle = {"history": pd.DataFrame(), "city": "Delhi", "anchor_time": pd.Timestamp("2026-02-01")}
    with pytest.raises(ForecastError):
        generate_forecast(empty_bundle, artifact, horizon_hours=24)

    short_bundle = make_bundle(make_history(hours=100))
    with pytest.raises(ForecastError):
        generate_forecast(short_bundle, artifact, horizon_hours=24)

    # A gap inside the recent history window blocks the forecast.
    gapped = make_history(hours=220)
    gapped = gapped.drop(index=200).reset_index(drop=True)
    with pytest.raises(ForecastError):
        generate_forecast(make_bundle(gapped), artifact, horizon_hours=24)


def test_low_horizon_rmse_falls_back_to_one_step_error_rule() -> None:
    bundle = make_bundle(make_history(hours=220))
    artifact = make_artifact()
    artifact.pop("horizon_rmse")
    forecast = generate_forecast(bundle, artifact, horizon_hours=10)
    # Fallback: test RMSE * (1 + 0.035 * (h - 1)); h=1 -> 4.0, h=10 -> 4.0 * 1.315.
    assert forecast["rmse"].iloc[0] == pytest.approx(4.0)
    assert forecast["rmse"].iloc[-1] == pytest.approx(4.0 * (1.0 + 0.035 * 9), abs=0.01)


# ---------------------------------------------------------------------------
# backtest_recent
# ---------------------------------------------------------------------------
def test_backtest_recent_scores_last_hours_and_ignores_post_origin_actuals() -> None:
    history = make_history(hours=240)
    anchor = history["timestamp"].iloc[-1]
    origin = anchor - pd.Timedelta(hours=24)
    model = RecordingConstantModel(123.0)
    artifact = make_artifact(model)
    bundle = make_bundle(history, anchor_time=anchor)

    merged = backtest_recent(bundle, artifact, hours=24)
    assert len(merged) == 24
    for column in ("aqi_actual", "aqi_predicted", "error", "abs_error", "actual_category", "dominant_pollutant"):
        assert column in merged.columns
    assert merged["timestamp"].iloc[0] == origin + pd.Timedelta(hours=1)
    assert merged["timestamp"].iloc[-1] == anchor
    expected_actual = history.set_index("timestamp").loc[merged["timestamp"], "aqi_cpcb"].to_numpy()
    np.testing.assert_allclose(merged["aqi_actual"].to_numpy(), expected_actual)
    np.testing.assert_allclose(merged["aqi_predicted"].to_numpy(), 123.0)
    np.testing.assert_allclose(merged["error"].to_numpy(), 123.0 - expected_actual)
    np.testing.assert_allclose(merged["abs_error"].to_numpy(), np.abs(123.0 - expected_actual))
    assert merged["actual_category"].tolist() == [aqi_category(value) for value in expected_actual]

    # The model only ever saw the first 24 feature rows built from data up to the origin...
    assert len(model.calls) == 24
    # ...and tampering with actuals after the origin must not change any model input.
    tampered_history = history.copy()
    tampered_history.loc[tampered_history["timestamp"] > origin, "aqi_cpcb"] = 10.0
    tampered_model = RecordingConstantModel(123.0)
    backtest_recent(make_bundle(tampered_history, anchor_time=anchor), make_artifact(tampered_model), hours=24)
    for first, second in zip(model.calls, tampered_model.calls):
        pd.testing.assert_frame_equal(first, second)


def test_backtest_recent_validates_hours_and_history() -> None:
    bundle = make_bundle(make_history(hours=240))
    artifact = make_artifact()
    with pytest.raises(ForecastError):
        backtest_recent(bundle, artifact, hours=0)
    with pytest.raises(ForecastError):
        backtest_recent(bundle, artifact, hours=200)
    short_bundle = make_bundle(make_history(hours=180))  # 180 - 24 = 156 < 169 needed
    with pytest.raises(ForecastError):
        backtest_recent(short_bundle, artifact, hours=24)
    with pytest.raises(ForecastError):
        backtest_recent({"history": pd.DataFrame(), "city": "Delhi"}, artifact, hours=24)


# ---------------------------------------------------------------------------
# hourly_to_daily and summarize_forecast
# ---------------------------------------------------------------------------
def test_hourly_to_daily_aggregates_per_calendar_day() -> None:
    forecast = generate_forecast(make_bundle(make_history(hours=220)), make_artifact(), horizon_hours=48)
    daily = hourly_to_daily(forecast)

    expected_dates = sorted(set(pd.to_datetime(forecast["timestamp"]).dt.date))
    assert daily["date"].tolist() == expected_dates
    for _, row in daily.iterrows():
        group = forecast[pd.to_datetime(forecast["timestamp"]).dt.date == row["date"]].sort_values("timestamp")
        assert row["aqi_mean"] == pytest.approx(round(float(group["aqi_predicted"].mean()), 1))
        assert row["aqi_min"] == pytest.approx(round(float(group["aqi_predicted"].min()), 1))
        assert row["aqi_max"] == pytest.approx(round(float(group["aqi_predicted"].max()), 1))
        assert row["peak_hour"] == group.loc[group["aqi_predicted"].idxmax(), "timestamp"].strftime("%H:%M")
        assert row["category"] == aqi_category(row["aqi_mean"])
        assert row["upper_95"] >= row["lower_95"]
    assert len(daily) >= 2


def test_hourly_to_daily_handles_empty_forecast() -> None:
    daily = hourly_to_daily(pd.DataFrame())
    assert daily.empty
    for column in ("date", "aqi_mean", "aqi_min", "aqi_max", "lower_95", "upper_95", "category", "peak_hour"):
        assert column in daily.columns


def make_forecast_frame(values: list[float], rmse: float = 5.0) -> pd.DataFrame:
    start = pd.Timestamp("2026-02-10 01:00")
    timestamps = pd.date_range(start, periods=len(values), freq="h")
    predicted = np.asarray(values, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "horizon_hours": np.arange(1, len(values) + 1),
            "aqi_predicted": predicted,
            "lower_95": np.clip(predicted - 1.96 * rmse, 0, 500),
            "upper_95": np.clip(predicted + 1.96 * rmse, 0, 500),
            "rmse": rmse,
            "category": [aqi_category(value) for value in predicted],
            "city": "Delhi",
            "origin_time": start - pd.Timedelta(hours=1),
        }
    )


def test_summarize_forecast_computes_peak_low_and_direction() -> None:
    frame = make_forecast_frame(list(np.linspace(80.0, 120.0, 24)))
    mean_value = float(np.mean(frame["aqi_predicted"]))

    stable = summarize_forecast(frame, current_aqi=mean_value)
    assert stable["available"] is True
    assert stable["horizon_hours"] == 24
    assert stable["mean"] == pytest.approx(round(mean_value, 1))
    assert stable["peak"] == pytest.approx(120.0)
    assert stable["low"] == pytest.approx(80.0)
    assert stable["peak_time"] == frame["timestamp"].iloc[-1]
    assert stable["low_time"] == frame["timestamp"].iloc[0]
    assert stable["end"] == pytest.approx(120.0)
    assert stable["direction"] == "stable"
    assert stable["endpoint_rmse"] == pytest.approx(5.0)
    assert stable["endpoint_lower"] == pytest.approx(frame["lower_95"].iloc[-1])
    assert stable["endpoint_upper"] == pytest.approx(frame["upper_95"].iloc[-1])
    assert "24 hours" in stable["text"]

    rising = summarize_forecast(frame, current_aqi=50.0)
    assert rising["direction"] == "rising"
    falling = summarize_forecast(frame, current_aqi=200.0)
    assert falling["direction"] == "falling"
    # Without a current value, the first prediction is used as the reference.
    no_current = summarize_forecast(frame)
    assert no_current["direction"] in {"rising", "falling", "stable"}


def test_summarize_forecast_handles_empty_input() -> None:
    result = summarize_forecast(pd.DataFrame())
    assert result["available"] is False
    assert "text" in result
    assert summarize_forecast(None)["available"] is False


def test_summarize_forecast_mentions_long_horizon_uncertainty() -> None:
    frame = make_forecast_frame(list(np.linspace(100.0, 130.0, 168)))
    summary = summarize_forecast(frame, current_aqi=100.0)
    assert summary["horizon_hours"] == 168
    assert summary["direction"] == "rising"
    assert "less certain" in summary["text"]


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------
def test_load_artifact_errors_are_explicit(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.joblib"
    assert artifact_exists(missing) is False
    with pytest.raises(ModelNotFoundError):
        load_artifact(missing)

    incomplete = tmp_path / "incomplete.joblib"
    joblib.dump({"model": object()}, incomplete)
    assert artifact_exists(incomplete) is True
    with pytest.raises(ModelNotFoundError):
        load_artifact(incomplete)

    not_a_dict = tmp_path / "list.joblib"
    joblib.dump([1, 2, 3], not_a_dict)
    with pytest.raises(ModelNotFoundError):
        load_artifact(not_a_dict)

    valid = tmp_path / "valid.joblib"
    payload = {"model": RecordingConstantModel(), "feature_names": ["a"], "city_list": ["Delhi"]}
    joblib.dump(payload, valid)
    loaded = load_artifact(valid)
    assert loaded["feature_names"] == ["a"]
