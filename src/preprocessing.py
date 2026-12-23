"""Data cleaning, validation, and CPCB-style AQI calculation.

Important distinction
---------------------
Open-Meteo returns pollutant concentrations and its own US/European AQI values.
Bharat AI does **not** present PM2.5 or the API's ``us_aqi`` field as an
Indian AQI. Instead it calculates a CPCB-style AQI from trailing pollutant
averages using the official CPCB sub-index breakpoints:

* PM2.5, PM10, NO2 and SO2 use a trailing 24-hour average.
* CO and O3 use a trailing 8-hour average.
* CO is converted from µg/m³ (Open-Meteo) to mg/m³ (CPCB breakpoint unit).
* AQI is the maximum available sub-index, requiring at least 3 pollutants.

The result is a *calculated* AQI for research/decision support. It is not an
official CPCB station AQI, which is computed from regulatory monitor averages
and published by CPCB/SPCB agencies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config.settings import POLLUTANT_COLUMNS, WEATHER_COLUMNS

# ---------------------------------------------------------------------------
# Domain definitions
# ---------------------------------------------------------------------------
POLLUTANT_LABELS = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "nitrogen_dioxide": "NO₂",
    "sulphur_dioxide": "SO₂",
    "carbon_monoxide": "CO",
    "ozone": "O₃",
}

POLLUTANT_UNITS = {
    "pm2_5": "µg/m³",
    "pm10": "µg/m³",
    "nitrogen_dioxide": "µg/m³",
    "sulphur_dioxide": "µg/m³",
    "carbon_monoxide": "µg/m³",
    "ozone": "µg/m³",
}

# Official CPCB averaging periods used for each pollutant's sub-index.
AVERAGING_HOURS = {
    "pm2_5": 24,
    "pm10": 24,
    "nitrogen_dioxide": 24,
    "sulphur_dioxide": 24,
    "carbon_monoxide": 8,
    "ozone": 8,
}

# Piecewise-linear CPCB breakpoints: (concentration bounds, AQI bounds).
# Continuous bounds are used so the sub-index can be linearly interpolated.
CPCB_BREAKPOINTS: dict[str, dict[str, list[float]]] = {
    "pm2_5": {
        "concentration": [0, 30, 60, 90, 120, 250, 500],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "pm10": {
        "concentration": [0, 50, 100, 250, 350, 430, 600],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "nitrogen_dioxide": {
        "concentration": [0, 40, 80, 180, 280, 400, 600],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "sulphur_dioxide": {
        "concentration": [0, 40, 80, 380, 800, 1600, 2000],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    # CO breakpoints are in mg/m³. Open-Meteo reports CO in µg/m³.
    "carbon_monoxide": {
        "concentration": [0, 1, 2, 10, 17, 34, 50],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "ozone": {
        "concentration": [0, 50, 100, 168, 208, 748, 1000],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
}

# Physically plausible ranges. Values outside these ranges are treated as
# invalid readings (set to NaN) rather than silently clipped to a "good" value.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "pm2_5": (0, 2000),
    "pm10": (0, 3000),
    "nitrogen_dioxide": (0, 2000),
    "sulphur_dioxide": (0, 2000),
    "carbon_monoxide": (0, 60000),
    "ozone": (0, 1200),
    "us_aqi_api": (0, 600),
    "temperature_2m": (-60, 60),
    "relative_humidity_2m": (0, 100),
    "wind_speed_10m": (0, 250),
}

AQI_CATEGORY_BOUNDS = [
    (50, "Good"),
    (100, "Satisfactory"),
    (200, "Moderate"),
    (300, "Poor"),
    (400, "Very Poor"),
    (float("inf"), "Severe"),
]

AQI_COLORS = {
    "Good": "#22c55e",
    "Satisfactory": "#84cc16",
    "Moderate": "#facc15",
    "Poor": "#fb923c",
    "Very Poor": "#ef4444",
    "Severe": "#b91c1c",
    "No data": "#64748b",
}


# ---------------------------------------------------------------------------
# AQI functions
# ---------------------------------------------------------------------------
def _as_float_array(values: Any) -> tuple[np.ndarray, bool]:
    """Return a float array and whether the input was a scalar."""
    is_scalar = np.isscalar(values) or values is None
    array = np.asarray(values, dtype=float)
    return array, is_scalar


def calculate_sub_index(pollutant: str, concentration: Any) -> Any:
    """Convert a pollutant concentration into its CPCB sub-index (0-500).

    NaN inputs stay NaN. Values above the last breakpoint saturate at 500.
    """
    if pollutant not in CPCB_BREAKPOINTS:
        raise ValueError(f"Unsupported pollutant: {pollutant}")

    breaks = CPCB_BREAKPOINTS[pollutant]
    values, is_scalar = _as_float_array(concentration)

    # Open-Meteo CO is in µg/m³; CPCB CO breakpoints are in mg/m³.
    if pollutant == "carbon_monoxide":
        values = values / 1000.0

    sub_index = np.interp(values, breaks["concentration"], breaks["aqi"])
    sub_index = np.clip(sub_index, 0, 500)
    # np.interp turns NaN into NaN, but make the intent explicit.
    sub_index = np.where(np.isnan(values), np.nan, sub_index)
    return float(sub_index) if is_scalar else sub_index


def calculate_aqi_from_concentrations(
    concentrations: dict[str, float] | pd.DataFrame,
    min_pollutants: int = 3,
) -> dict[str, Any] | pd.Series:
    """Calculate CPCB-style AQI for a single set of concentrations.

    For a dictionary input, returns a dictionary with ``aqi``, ``category``,
    ``dominant_pollutant`` and the per-pollutant ``sub_indices``.
    For a DataFrame input, returns a DataFrame with the corresponding columns.
    """
    if isinstance(concentrations, dict):
        sub_indices: dict[str, float] = {}
        for pollutant in POLLUTANT_COLUMNS:
            value = concentrations.get(pollutant)
            if value is None or pd.isna(value):
                continue
            sub_indices[pollutant] = float(calculate_sub_index(pollutant, float(value)))

        if len(sub_indices) < min_pollutants:
            return {
                "aqi": np.nan,
                "category": "No data",
                "dominant_pollutant": None,
                "sub_indices": sub_indices,
            }

        dominant = max(sub_indices, key=sub_indices.get)
        aqi = float(sub_indices[dominant])
        return {
            "aqi": round(aqi, 1),
            "category": aqi_category(aqi),
            "dominant_pollutant": dominant,
            "sub_indices": sub_indices,
        }

    frame = pd.DataFrame(index=concentrations.index)
    for pollutant in POLLUTANT_COLUMNS:
        if pollutant in concentrations.columns:
            frame[pollutant] = calculate_sub_index(pollutant, concentrations[pollutant])

    if frame.empty:
        return pd.DataFrame(
            columns=["aqi", "category", "dominant_pollutant"],
            index=concentrations.index,
        )

    valid_count = frame.notna().sum(axis=1)
    aqi = frame.max(axis=1).where(valid_count >= min_pollutants)
    dominant = frame.idxmax(axis=1).where(valid_count >= min_pollutants)
    return pd.DataFrame(
        {
            "aqi": aqi.round(1),
            "category": aqi.map(aqi_category),
            "dominant_pollutant": dominant,
        },
        index=concentrations.index,
    )


def compute_cpcb_aqi_series(
    frame: pd.DataFrame,
    min_pollutants: int = 3,
) -> pd.DataFrame:
    """Compute trailing-average CPCB-style AQI columns for one city.

    The input must be sorted chronologically at a consistent hourly interval.
    Every rolling average ends at the current row (no future data is used),
    so the target is safe for time-series forecasting.
    """
    data = frame.sort_values("timestamp").copy()
    sub_indices = pd.DataFrame(index=data.index)

    for pollutant in POLLUTANT_COLUMNS:
        if pollutant not in data.columns:
            continue
        window = AVERAGING_HOURS[pollutant]
        min_periods = max(1, int(round(window * 0.75)))
        rolling_average = (
            data[pollutant]
            .astype(float)
            .rolling(window=window, min_periods=min_periods)
            .mean()
        )
        sub_indices[f"sub_{pollutant}"] = calculate_sub_index(pollutant, rolling_average)

    if sub_indices.empty:
        data["aqi_cpcb"] = np.nan
        data["dominant_pollutant"] = None
        data["aqi_pollutants_used"] = 0
        return data

    valid_count = sub_indices.notna().sum(axis=1)
    valid_mask = valid_count >= min_pollutants
    aqi = pd.Series(np.nan, index=sub_indices.index, dtype=float)
    dominant = pd.Series(np.nan, index=sub_indices.index, dtype=object)
    if valid_mask.any():
        valid_rows = sub_indices.loc[valid_mask]
        aqi.loc[valid_mask] = valid_rows.max(axis=1)
        dominant.loc[valid_mask] = (
            valid_rows.idxmax(axis=1).str.replace("sub_", "", regex=False)
        )
    data["aqi_cpcb"] = aqi.round(1)
    data["dominant_pollutant"] = dominant
    data["aqi_pollutants_used"] = valid_count
    for column in sub_indices.columns:
        data[column] = sub_indices[column].round(1)
    return data


def aqi_category(aqi: Any) -> Any:
    """Map a CPCB-style AQI value to its standard category label."""
    if np.isscalar(aqi) or aqi is None:
        if aqi is None or pd.isna(aqi):
            return "No data"
        for upper, label in AQI_CATEGORY_BOUNDS:
            if float(aqi) <= upper:
                return label
        return "Severe"

    series = pd.Series(aqi, dtype=float)
    categories = pd.Series("No data", index=series.index, dtype=object)
    for upper, label in AQI_CATEGORY_BOUNDS:
        mask = series.notna() & (series <= upper)
        categories.loc[mask & (categories == "No data")] = label
    return categories


# ---------------------------------------------------------------------------
# Cleaning and preparation
# ---------------------------------------------------------------------------
def _regularize_hourly(frame: pd.DataFrame) -> pd.DataFrame:
    """Parse, sort, de-duplicate, and resample observations to hourly rows."""
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"])

    numeric_columns = [
        column
        for column in data.columns
        if column != "timestamp" and pd.api.types.is_numeric_dtype(data[column])
        or column in VALID_RANGES
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Average duplicate timestamps, then make sure every hour has a row.
    data["timestamp"] = data["timestamp"].dt.floor("h")
    data = (
        data.groupby("timestamp", as_index=False)[numeric_columns]
        .mean()
        .sort_values("timestamp")
    )
    full_index = pd.date_range(
        data["timestamp"].min(), data["timestamp"].max(), freq="h"
    )
    data = data.set_index("timestamp").reindex(full_index)
    data.index.name = "timestamp"
    return data.reset_index()


def _replace_invalid_values(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    for column, (lower, upper) in VALID_RANGES.items():
        if column not in data.columns:
            continue
        values = pd.to_numeric(data[column], errors="coerce")
        data[column] = values.where((values >= lower) & (values <= upper), np.nan)
    return data


def upsert_current_reading(
    frame: pd.DataFrame,
    current: dict[str, Any] | None,
    current_time: Any,
) -> pd.DataFrame:
    """Overlay the API's latest ``current`` readings onto the matching hour.

    The hourly endpoint and the current endpoint can differ by a few minutes.
    The latest current observation is placed at the current hour so that the
    rolling AQI calculation reflects the freshest reading.
    """
    if not current:
        return frame
    anchor = pd.to_datetime(current_time, errors="coerce")
    if pd.isna(anchor):
        return frame
    anchor = anchor.floor("h")

    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    if anchor not in set(data["timestamp"]):
        extra = {column: np.nan for column in data.columns if column != "timestamp"}
        extra["timestamp"] = anchor
        data = pd.concat([data, pd.DataFrame([extra])], ignore_index=True)

    mask = data["timestamp"] == anchor
    for column in POLLUTANT_COLUMNS:
        value = current.get(column)
        if value is not None and not pd.isna(value):
            data.loc[mask, column] = float(value)
    return data.sort_values("timestamp").reset_index(drop=True)


def prepare_city_history(
    combined: pd.DataFrame,
    anchor_time: Any,
    min_history_hours: int = 24,
) -> pd.DataFrame:
    """Clean combined air-quality/weather rows and add CPCB-style AQI.

    Rows after ``anchor_time`` are kept for weather forecasts, but their
    pollutant columns are blanked so API air-quality forecasts can never be
    mistaken for observed readings or training targets.

    Returns a chronologically sorted hourly frame containing observed history
    (with ``aqi_cpcb`` and sub-index columns) and future weather rows.
    """
    if combined is None or len(combined) == 0:
        raise ValueError("No air-quality rows were returned by the data source.")

    anchor = pd.to_datetime(anchor_time).floor("h")
    data = _regularize_hourly(combined)
    data = _replace_invalid_values(data)

    actual_mask = data["timestamp"] <= anchor

    # Keep future weather, but never future air-quality values.
    for column in POLLUTANT_COLUMNS + ["us_aqi_api"]:
        if column in data.columns:
            data.loc[~actual_mask, column] = np.nan

    actual = data.loc[actual_mask].copy().reset_index(drop=True)
    future = data.loc[~actual_mask].copy().reset_index(drop=True)

    if len(actual) < min_history_hours:
        raise ValueError(
            "Not enough hourly history was returned to build a reliable AQI series."
        )

    # Short gaps are interpolated only inside the observed history. Longer
    # gaps stay missing and are excluded from training by feature engineering.
    for column in POLLUTANT_COLUMNS:
        if column in actual.columns:
            actual[column] = actual[column].interpolate(limit=2, limit_area="inside")
    for column in WEATHER_COLUMNS:
        if column in actual.columns:
            actual[column] = actual[column].interpolate(limit=6, limit_area="inside")

    actual = compute_cpcb_aqi_series(actual)

    if not future.empty:
        for column in ["aqi_cpcb", "dominant_pollutant", "aqi_pollutants_used"]:
            if column not in future.columns:
                future[column] = np.nan
        return pd.concat([actual, future], ignore_index=True).sort_values("timestamp")

    return actual.sort_values("timestamp").reset_index(drop=True)


def latest_observation(history: pd.DataFrame) -> dict[str, Any]:
    """Return the newest observed row (with a valid AQI) as a plain dictionary."""
    actual = history[history["aqi_cpcb"].notna()].sort_values("timestamp")
    if actual.empty:
        raise ValueError("No calculated AQI observation is available yet.")
    row = actual.iloc[-1]
    result = row.to_dict()
    result["timestamp"] = pd.Timestamp(result["timestamp"])
    result["category"] = aqi_category(result.get("aqi_cpcb"))
    return result


def data_freshness(timestamp: Any, reference_time: Any | None = None) -> dict[str, Any]:
    """Describe how old a reading is in plain language."""
    ts = pd.Timestamp(timestamp)
    reference = (
        pd.Timestamp(reference_time) if reference_time is not None else pd.Timestamp.now()
    )
    if ts.tzinfo is not None and reference.tzinfo is None:
        reference = reference.tz_localize(ts.tzinfo)
    elif ts.tzinfo is None and reference.tzinfo is not None:
        reference = reference.tz_localize(None)

    age_hours = max(0.0, (reference - ts).total_seconds() / 3600.0)
    if age_hours <= 2:
        status = "Fresh"
    elif age_hours <= 6:
        status = "Delayed"
    else:
        status = "Stale"

    if age_hours < 1:
        age_label = f"{int(round(age_hours * 60))} min ago"
    elif age_hours < 48:
        age_label = f"{age_hours:.1f} hours ago"
    else:
        age_label = f"{age_hours / 24:.1f} days ago"

    return {"status": status, "age_hours": age_hours, "age_label": age_label}
