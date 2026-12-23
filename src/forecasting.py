"""Recursive multi-step AQI forecasting and forecast interpretation."""

from __future__ import annotations

import logging
import math
from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config.settings import FORECAST_HORIZON_HOURS, MODEL_PATH, WEATHER_COLUMNS
from src.feature_engineering import build_forecast_row
from src.preprocessing import aqi_category

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained model artifact is not available."""


class ForecastError(RuntimeError):
    """Raised when a forecast cannot be generated from the available context."""


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------
def load_artifact(model_path: str | Path = MODEL_PATH) -> dict[str, Any]:
    path = Path(model_path)
    if not path.exists():
        raise ModelNotFoundError(
            "No trained model was found. Run `python -m src.train_model --download` "
            "from the project root to collect data and train the model."
        )
    try:
        artifact = joblib.load(path)
    except Exception as exc:  # noqa: BLE001
        raise ModelNotFoundError(f"Could not load the trained model: {exc}") from exc

    if not isinstance(artifact, dict):
        raise ModelNotFoundError("The model artifact has an unexpected format.")
    for key in ("model", "feature_names", "city_list"):
        if key not in artifact:
            raise ModelNotFoundError(f"The model artifact is missing '{key}'.")
    return artifact


def artifact_exists(model_path: str | Path = MODEL_PATH) -> bool:
    return Path(model_path).exists()


# ---------------------------------------------------------------------------
# Forecast generation
# ---------------------------------------------------------------------------
def _horizon_rmse(artifact: dict[str, Any], horizon: int) -> float:
    """Return the horizon-specific backtest RMSE, with a conservative fallback."""
    horizon_rmse = artifact.get("horizon_rmse")
    if isinstance(horizon_rmse, dict):
        value = horizon_rmse.get(str(horizon), horizon_rmse.get(horizon))
        if value is not None and np.isfinite(value):
            return float(value)
    elif isinstance(horizon_rmse, (list, tuple)) and len(horizon_rmse) > 0:
        index = min(max(horizon, 1), len(horizon_rmse)) - 1
        value = horizon_rmse[index]
        if value is not None and np.isfinite(value):
            return float(value)

    test_metrics = artifact.get("test_metrics") or {}
    base_rmse = float(test_metrics.get("rmse") or (artifact.get("metrics") or {}).get("rmse") or 20.0)
    # Conservative growth rule only used if horizon-level backtest is missing.
    return float(base_rmse * (1.0 + 0.035 * max(0, horizon - 1)))


def _prepare_actual_history(
    history: pd.DataFrame,
    origin_time: pd.Timestamp,
    min_history: int,
) -> pd.DataFrame:
    required = {"timestamp", "aqi_cpcb"}

    if history is None or history.empty:
        raise ForecastError("No city history is available to build a forecast.")
    missing = required.difference(history.columns)
    if missing:
        raise ForecastError(f"City history is missing columns: {sorted(missing)}")

    data = history.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp", "aqi_cpcb"])
    data = data[data["timestamp"] <= origin_time].sort_values("timestamp")
    data = data.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    if len(data) < min_history:
        raise ForecastError(
            f"At least {min_history} hours of observed AQI history are needed; "
            f"only {len(data)} are available."
        )

    # Check that the most recent `min_history` rows are continuous hourly data.
    recent = data.tail(min_history)
    expected = pd.date_range(recent["timestamp"].iloc[0], periods=min_history, freq="h")
    if not np.array_equal(recent["timestamp"].to_numpy(), expected.to_numpy()):
        raise ForecastError(
            "The recent AQI history has gaps, so a reliable forecast cannot be built."
        )
    return data


def generate_forecast(
    bundle: dict[str, Any],
    artifact: dict[str, Any],
    horizon_hours: int = 48,
    origin_time: Any | None = None,
    min_history: int = 169,
) -> pd.DataFrame:
    """Generate a 1..168-hour recursive forecast using observed history + weather.

    Parameters
    ----------
    bundle:
        Dictionary from ``data_loader.load_city_bundle`` containing ``history``,
        ``city``, and ``anchor_time``. For backtesting, ``history`` may contain
        actual observations after ``origin_time``; they are not used as model
        inputs for targets after the origin.
    artifact:
        Loaded model artifact.
    horizon_hours:
        Number of hourly steps to forecast (24, 48, or up to 168).
    origin_time:
        Forecast origin. Defaults to the latest calculated observation.
    """
    if horizon_hours < 1 or horizon_hours > FORECAST_HORIZON_HOURS:
        raise ForecastError(
            f"horizon_hours must be between 1 and {FORECAST_HORIZON_HOURS}."
        )

    history = bundle.get("history")
    if history is None or history.empty:
        raise ForecastError("No city history is available to build a forecast.")

    if origin_time is None:
        origin_time = bundle.get("anchor_time")
        if origin_time is None:
            actual_rows = history[history["aqi_cpcb"].notna()] if "aqi_cpcb" in history else history.iloc[0:0]
            if actual_rows.empty:
                raise ForecastError("No calculated AQI observation is available.")
            origin_time = actual_rows["timestamp"].max()
    origin = pd.Timestamp(origin_time).floor("h")

    actual = _prepare_actual_history(history, origin, min_history=min_history)
    model = artifact["model"]
    feature_names = list(artifact["feature_names"])
    city_list = list(artifact["city_list"])
    defaults = dict(artifact.get("defaults") or {})
    city = bundle.get("city") or artifact.get("default_city") or "Unknown"

    values: list[float] = actual["aqi_cpcb"].astype(float).tolist()
    target_index = pd.date_range(origin + timedelta(hours=1), periods=horizon_hours, freq="h")

    weather_columns = [c for c in WEATHER_COLUMNS if c in history.columns]
    weather_frame = (
        history.loc[history["timestamp"] > origin, ["timestamp", *weather_columns]]
        .copy()
        .set_index("timestamp")
    )
    for column in WEATHER_COLUMNS:
        if column not in weather_frame.columns:
            weather_frame[column] = np.nan
    weather_frame = weather_frame.reindex(target_index).ffill()

    records: list[dict[str, Any]] = []
    for step, timestamp in enumerate(target_index, start=1):
        weather = weather_frame.loc[timestamp].to_dict() if timestamp in weather_frame.index else {}
        feature_row = build_forecast_row(
            history_values=values,
            timestamp=timestamp,
            weather=weather,
            city=city,
            city_list=city_list,
            feature_names=feature_names,
            defaults=defaults,
        )
        # Pass a DataFrame with named columns so sklearn/XGBoost do not warn
        # about missing feature names and validate the column order.
        feature_frame = pd.DataFrame(feature_row, columns=feature_names)
        prediction = float(np.asarray(model.predict(feature_frame)).ravel()[0])
        prediction = float(np.clip(prediction, 0.0, 500.0))
        values.append(prediction)

        rmse = _horizon_rmse(artifact, step)
        margin = 1.96 * rmse
        records.append(
            {
                "timestamp": timestamp,
                "horizon_hours": step,
                "aqi_predicted": round(prediction, 1),
                "lower_95": round(max(0.0, prediction - margin), 1),
                "upper_95": round(min(500.0, prediction + margin), 1),
                "rmse": round(rmse, 2),
                "category": aqi_category(prediction),
            }
        )

    forecast = pd.DataFrame.from_records(records)
    forecast["city"] = city
    forecast["origin_time"] = origin
    return forecast


def backtest_recent(
    bundle: dict[str, Any],
    artifact: dict[str, Any],
    hours: int = 48,
    min_history: int = 169,
) -> pd.DataFrame:
    """Compare recursive forecasts with actual observations for the last N hours.

    The model only receives data up to ``origin = anchor - hours``; actual AQI
    values after the origin are used solely to score the predictions.
    """
    if hours < 1 or hours > FORECAST_HORIZON_HOURS:
        raise ForecastError("Backtest hours must be between 1 and 168.")
    history = bundle.get("history")
    if history is None or history.empty:
        raise ForecastError("No city history is available for backtesting.")

    anchor = pd.Timestamp(bundle.get("anchor_time") or history["timestamp"].max()).floor("h")
    origin = anchor - timedelta(hours=hours)

    # Need enough observed history before the backtest origin.
    available = history[(history["timestamp"] <= origin) & (history["aqi_cpcb"].notna())]
    if len(available) < min_history:
        raise ForecastError(
            f"Not enough history before {origin:%d %b %Y %H:%M} for a {hours}-hour backtest."
        )

    predictions = generate_forecast(
        bundle=bundle,
        artifact=artifact,
        horizon_hours=hours,
        origin_time=origin,
        min_history=min_history,
    )
    actual = (
        history.loc[history["timestamp"] <= anchor, ["timestamp", "aqi_cpcb", "dominant_pollutant"]]
        .dropna(subset=["aqi_cpcb"])
        .copy()
    )
    merged = predictions.merge(actual, on="timestamp", how="inner")
    merged = merged.rename(columns={"aqi_cpcb": "aqi_actual"})
    merged["error"] = merged["aqi_predicted"] - merged["aqi_actual"]
    merged["abs_error"] = merged["error"].abs()
    merged["actual_category"] = merged["aqi_actual"].map(aqi_category)
    return merged


# ---------------------------------------------------------------------------
# Derived views and interpretation
# ---------------------------------------------------------------------------
def hourly_to_daily(forecast: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly predictions into calendar-day summaries."""
    if forecast.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "day_label",
                "aqi_mean",
                "aqi_min",
                "aqi_max",
                "lower_95",
                "upper_95",
                "category",
                "peak_hour",
            ]
        )

    data = forecast.copy()
    data["date"] = pd.to_datetime(data["timestamp"]).dt.date
    rows: list[dict[str, Any]] = []
    for date_value, group in data.groupby("date", sort=True):
        group = group.sort_values("timestamp")
        peak_row = group.loc[group["aqi_predicted"].idxmax()]
        mean_aqi = float(group["aqi_predicted"].mean())
        rows.append(
            {
                "date": date_value,
                "day_label": pd.Timestamp(date_value).strftime("%a, %d %b"),
                "aqi_mean": round(mean_aqi, 1),
                "aqi_min": round(float(group["aqi_predicted"].min()), 1),
                "aqi_max": round(float(group["aqi_predicted"].max()), 1),
                "lower_95": round(float(group["lower_95"].mean()), 1),
                "upper_95": round(float(group["upper_95"].mean()), 1),
                "category": aqi_category(mean_aqi),
                "peak_hour": pd.Timestamp(peak_row["timestamp"]).strftime("%H:%M"),
                "peak_aqi": round(float(peak_row["aqi_predicted"]), 1),
            }
        )
    return pd.DataFrame(rows)


def summarize_forecast(
    forecast: pd.DataFrame,
    current_aqi: float | None = None,
) -> dict[str, Any]:
    """Return a compact deterministic summary used by the UI and chatbot."""
    if forecast is None or forecast.empty:
        return {
            "available": False,
            "text": "No forecast is available.",
        }

    data = forecast.sort_values("horizon_hours")
    peak_row = data.loc[data["aqi_predicted"].idxmax()]
    low_row = data.loc[data["aqi_predicted"].idxmin()]
    mean_aqi = float(data["aqi_predicted"].mean())
    start_aqi = float(data["aqi_predicted"].iloc[0])
    end_aqi = float(data["aqi_predicted"].iloc[-1])

    if current_aqi is None or not np.isfinite(current_aqi):
        reference = start_aqi
    else:
        reference = float(current_aqi)

    difference = mean_aqi - reference
    threshold = max(3.0, 0.05 * reference)
    if difference > threshold:
        direction = "rising"
        trend_phrase = "slightly higher on average than now"
    elif difference < -threshold:
        direction = "falling"
        trend_phrase = "slightly lower on average than now"
    else:
        direction = "stable"
        trend_phrase = "broadly similar to now"

    horizon = int(data["horizon_hours"].max())
    endpoint_rmse = float(data["rmse"].iloc[-1])
    positions = {
        24: "tomorrow",
        48: "the day after tomorrow",
        72: "in three days",
    }.get(horizon, f"at hour {horizon}")

    longest_horizon = horizon > 48
    confidence_note = (
        "Longer-range hours are less certain because errors accumulate in a recursive forecast."
        if longest_horizon
        else "Forecast intervals widen with lead time as uncertainty accumulates."
    )

    text = (
        f"Model AQI is expected to be {trend_phrase} over the next {horizon} hours. "
        f"The average is {mean_aqi:.0f} ({aqi_category(mean_aqi)}), with a peak near "
        f"{peak_row['aqi_predicted']:.0f} ({peak_row['category']}) around "
        f"{pd.Timestamp(peak_row['timestamp']):%a %d %b, %H:%M} and a low near "
        f"{low_row['aqi_predicted']:.0f} around {pd.Timestamp(low_row['timestamp']):%a %d %b, %H:%M}. "
        f"Around {positions}, the model predicts about {end_aqi:.0f} "
        f"(95% uncertainty band {data['lower_95'].iloc[-1]:.0f}–{data['upper_95'].iloc[-1]:.0f}). "
        f"{confidence_note}"
    )

    return {
        "available": True,
        "horizon_hours": horizon,
        "mean": round(mean_aqi, 1),
        "peak": round(float(peak_row["aqi_predicted"]), 1),
        "peak_time": pd.Timestamp(peak_row["timestamp"]),
        "peak_category": peak_row["category"],
        "low": round(float(low_row["aqi_predicted"]), 1),
        "low_time": pd.Timestamp(low_row["timestamp"]),
        "end": round(end_aqi, 1),
        "direction": direction,
        "endpoint_rmse": round(endpoint_rmse, 1),
        "endpoint_lower": round(float(data["lower_95"].iloc[-1]), 1),
        "endpoint_upper": round(float(data["upper_95"].iloc[-1]), 1),
        "text": text,
    }
