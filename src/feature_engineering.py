"""Leakage-safe feature engineering for hourly AQI forecasting.

Features deliberately use only information that is available at the forecast
origin or from the weather forecast:

* lagged and rolling AQI values (always shifted by at least one hour),
* calendar cycles,
* forecast weather (temperature, humidity, wind),
* city identity (one-hot for preset cities; unseen cities use all zeros).

Future pollutant concentrations are *not* used as inputs, so a forecast never
depends on future air-quality measurements.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

from config.settings import (
    LAG_HOURS,
    ROLLING_WINDOWS,
    TARGET_COLUMN,
    WEATHER_COLUMNS,
)

ROLLING_STATS = ["mean", "std", "min", "max"]
CALENDAR_FEATURES = [
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
]
DIFF_FEATURES = ["aqi_diff_1_24", "aqi_diff_24_48", "aqi_diff_1_168"]


def city_slug(city: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(city).strip().lower()).strip("_")
    return slug or "unknown"


def city_feature_name(city: str) -> str:
    return f"city_{city_slug(city)}"


def feature_columns_for(city_list: Iterable[str]) -> list[str]:
    """Canonical ordered feature list shared by training and inference."""
    columns: list[str] = []
    columns.extend(CALENDAR_FEATURES)
    columns.extend(WEATHER_COLUMNS)
    columns.extend(f"aqi_lag_{hour}" for hour in LAG_HOURS)
    for window in ROLLING_WINDOWS:
        columns.extend(f"aqi_roll_{window}_{stat}" for stat in ROLLING_STATS)
    columns.extend(DIFF_FEATURES)
    columns.extend(city_feature_name(city) for city in city_list)
    return columns


def _calendar_features(timestamp: pd.Timestamp) -> dict[str, float]:
    ts = pd.Timestamp(timestamp)
    hour = float(ts.hour)
    day_of_week = float(ts.dayofweek)
    day_of_year = float(ts.dayofyear)
    return {
        "hour": hour,
        "dayofweek": day_of_week,
        "month": float(ts.month),
        "is_weekend": 1.0 if ts.dayofweek >= 5 else 0.0,
        "hour_sin": math.sin(2 * math.pi * hour / 24.0),
        "hour_cos": math.cos(2 * math.pi * hour / 24.0),
        "dow_sin": math.sin(2 * math.pi * day_of_week / 7.0),
        "dow_cos": math.cos(2 * math.pi * day_of_week / 7.0),
        "doy_sin": math.sin(2 * math.pi * day_of_year / 365.25),
        "doy_cos": math.cos(2 * math.pi * day_of_year / 365.25),
    }


def _add_series_features(group: pd.DataFrame) -> pd.DataFrame:
    """Add lags/rolling statistics for one city, sorted chronologically."""
    data = group.sort_values("timestamp").copy()
    series = data[TARGET_COLUMN].astype(float)

    for hour in LAG_HOURS:
        data[f"aqi_lag_{hour}"] = series.shift(hour)

    # Shift by one before rolling so the current target never enters a feature.
    shifted = series.shift(1)
    for window in ROLLING_WINDOWS:
        rolling = shifted.rolling(window=window, min_periods=window)
        data[f"aqi_roll_{window}_mean"] = rolling.mean()
        data[f"aqi_roll_{window}_std"] = rolling.std()
        data[f"aqi_roll_{window}_min"] = rolling.min()
        data[f"aqi_roll_{window}_max"] = rolling.max()

    data["aqi_diff_1_24"] = data["aqi_lag_1"] - data["aqi_lag_24"]
    data["aqi_diff_24_48"] = data["aqi_lag_24"] - data["aqi_lag_48"]
    data["aqi_diff_1_168"] = data["aqi_lag_1"] - data["aqi_lag_168"]
    return data


def build_training_features(
    data: pd.DataFrame,
    city_list: Iterable[str] | None = None,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build leakage-safe training features for a multi-city hourly frame.

    Returns ``(X, y, enriched_frame)`` where ``enriched_frame`` contains the
    timestamps, cities, lags, and target aligned with ``X``.
    """
    required = {"timestamp", "city", target_column}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Training data is missing required columns: {sorted(missing)}")

    frame = data.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "city"])
    frame[target_column] = pd.to_numeric(frame[target_column], errors="coerce")
    if target_column != TARGET_COLUMN:
        frame[TARGET_COLUMN] = frame[target_column]
    frame = frame.sort_values(["city", "timestamp"]).reset_index(drop=True)

    if city_list is None:
        city_list = sorted(frame["city"].dropna().unique().tolist())
    city_list = list(city_list)

    for column in WEATHER_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    parts: list[pd.DataFrame] = []
    for _, group in frame.groupby("city", sort=False):
        part = _add_series_features(group)
        parts.append(part)
    enriched = pd.concat(parts, ignore_index=True) if parts else frame.iloc[0:0].copy()

    # Calendar features.
    timestamps = pd.to_datetime(enriched["timestamp"])
    enriched["hour"] = timestamps.dt.hour.astype(float)
    enriched["dayofweek"] = timestamps.dt.dayofweek.astype(float)
    enriched["month"] = timestamps.dt.month.astype(float)
    enriched["is_weekend"] = (timestamps.dt.dayofweek >= 5).astype(float)
    for name, period, source in [
        ("hour_sin", 24.0, enriched["hour"]),
        ("hour_cos", 24.0, enriched["hour"]),
        ("dow_sin", 7.0, enriched["dayofweek"]),
        ("dow_cos", 7.0, enriched["dayofweek"]),
        ("doy_sin", 365.25, timestamps.dt.dayofyear.astype(float)),
        ("doy_cos", 365.25, timestamps.dt.dayofyear.astype(float)),
    ]:
        enriched[name] = np.sin(2 * math.pi * source / period) if name.endswith("_sin") else np.cos(2 * math.pi * source / period)

    # City one-hot features.
    for city in city_list:
        enriched[city_feature_name(city)] = (enriched["city"] == city).astype(float)

    features = feature_columns_for(city_list)
    for column in features:
        if column not in enriched.columns:
            enriched[column] = 0.0

    # A complete 168-hour history and complete weather are required. No target
    # value is ever imputed.
    mask = enriched[features + [TARGET_COLUMN]].notna().all(axis=1)
    enriched = enriched.loc[mask].reset_index(drop=True)
    if enriched.empty:
        raise ValueError(
            "No complete training rows remain after feature engineering. "
            "At least 8 days of continuous hourly history are required."
        )

    X = enriched[features].astype(float)
    y = enriched[TARGET_COLUMN].astype(float)
    return X, y, enriched


def defaults_from_enriched(enriched: pd.DataFrame) -> dict[str, float]:
    """Feature medians from the training split, used only for missing weather."""
    defaults: dict[str, float] = {}
    for column in enriched.columns:
        series = pd.to_numeric(enriched[column], errors="coerce")
        if series.notna().any():
            defaults[column] = float(series.median())
    return defaults


def build_forecast_row(
    history_values: np.ndarray | list[float],
    timestamp: pd.Timestamp,
    weather: dict[str, float] | pd.Series | None,
    city: str,
    city_list: Iterable[str],
    feature_names: list[str],
    defaults: dict[str, float] | None = None,
) -> np.ndarray:
    """Build one feature row for recursive multi-step forecasting.

    ``history_values`` must contain AQI values strictly *before* ``timestamp``
    in chronological order. At least 168 values are required.
    """
    values = np.asarray(history_values, dtype=float)
    defaults = defaults or {}
    row: dict[str, float] = {}

    row.update(_calendar_features(pd.Timestamp(timestamp)))

    weather_data = weather if weather is not None else {}
    for column in WEATHER_COLUMNS:
        raw_value = weather_data.get(column, np.nan)
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            value = np.nan
        if not np.isfinite(value):
            value = float(defaults.get(column, 0.0))
        row[column] = value

    for hour in LAG_HOURS:
        row[f"aqi_lag_{hour}"] = float(values[-hour]) if len(values) >= hour else np.nan

    for window in ROLLING_WINDOWS:
        if len(values) >= window:
            tail = values[-window:]
            row[f"aqi_roll_{window}_mean"] = float(np.mean(tail))
            row[f"aqi_roll_{window}_std"] = float(np.std(tail, ddof=1))
            row[f"aqi_roll_{window}_min"] = float(np.min(tail))
            row[f"aqi_roll_{window}_max"] = float(np.max(tail))
        else:
            row[f"aqi_roll_{window}_mean"] = np.nan
            row[f"aqi_roll_{window}_std"] = np.nan
            row[f"aqi_roll_{window}_min"] = np.nan
            row[f"aqi_roll_{window}_max"] = np.nan

    row["aqi_diff_1_24"] = row["aqi_lag_1"] - row["aqi_lag_24"]
    row["aqi_diff_24_48"] = row["aqi_lag_24"] - row["aqi_lag_48"]
    row["aqi_diff_1_168"] = row["aqi_lag_1"] - row["aqi_lag_168"]

    city_list = list(city_list)
    city_lookup = {c.casefold(): c for c in city_list}
    canonical_city = city_lookup.get(str(city).strip().casefold())
    for candidate in city_list:
        row[city_feature_name(candidate)] = 1.0 if candidate == canonical_city else 0.0

    output = np.empty(len(feature_names), dtype=float)
    for index, feature in enumerate(feature_names):
        value = row.get(feature, defaults.get(feature, 0.0))
        if value is None or not np.isfinite(value):
            value = float(defaults.get(feature, 0.0))
        output[index] = float(value)
    return output.reshape(1, -1)
