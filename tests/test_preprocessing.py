"""Unit tests for cleaning and CPCB-style AQI calculation (offline only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.settings import POLLUTANT_COLUMNS, WEATHER_COLUMNS
from src.preprocessing import (
    AVERAGING_HOURS,
    aqi_category,
    calculate_aqi_from_concentrations,
    calculate_sub_index,
    compute_cpcb_aqi_series,
    data_freshness,
    latest_observation,
    prepare_city_history,
    upsert_current_reading,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_combined(hours: int = 36, start: str = "2026-01-01 00:00") -> pd.DataFrame:
    """Constant plausible concentrations: PM2.5 60, PM10 100, NO2 40, SO2 40, CO 1000, O3 50."""
    timestamps = pd.date_range(start, periods=hours, freq="h")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "pm2_5": 60.0,
            "pm10": 100.0,
            "nitrogen_dioxide": 40.0,
            "sulphur_dioxide": 40.0,
            "carbon_monoxide": 1000.0,
            "ozone": 50.0,
            "us_aqi_api": 150.0,
            "temperature_2m": 22.0,
            "relative_humidity_2m": 55.0,
            "wind_speed_10m": 8.0,
        }
    )


# ---------------------------------------------------------------------------
# Sub-index breakpoints
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("pollutant", "concentration", "expected"),
    [
        ("pm2_5", 0, 0),
        ("pm2_5", 30, 50),
        ("pm2_5", 60, 100),
        ("pm2_5", 90, 200),
        ("pm2_5", 120, 300),
        ("pm2_5", 250, 400),
        ("pm2_5", 500, 500),
        ("pm10", 50, 50),
        ("pm10", 100, 100),
        ("pm10", 250, 200),
        ("nitrogen_dioxide", 40, 50),
        ("nitrogen_dioxide", 80, 100),
        ("sulphur_dioxide", 40, 50),
        ("sulphur_dioxide", 80, 100),
        ("ozone", 50, 50),
        ("ozone", 100, 100),
        ("ozone", 168, 200),
    ],
)
def test_sub_index_at_cpcb_breakpoints(pollutant: str, concentration: float, expected: float) -> None:
    assert calculate_sub_index(pollutant, concentration) == pytest.approx(expected)


def test_sub_index_interpolates_between_breakpoints() -> None:
    # PM2.5 breakpoints: 60 -> 100 AQI, 90 -> 200 AQI, so 75 -> 150.
    assert calculate_sub_index("pm2_5", 75) == pytest.approx(150.0)
    # Linear inside 0-30 -> 0-50: 15 -> 25.
    assert calculate_sub_index("pm2_5", 15) == pytest.approx(25.0)


def test_sub_index_converts_co_from_micrograms_to_milligrams() -> None:
    # Open-Meteo CO is µg/m³; CPCB breakpoints are mg/m³.
    assert calculate_sub_index("carbon_monoxide", 1000) == pytest.approx(50.0)
    assert calculate_sub_index("carbon_monoxide", 2000) == pytest.approx(100.0)
    assert calculate_sub_index("carbon_monoxide", 50000) == pytest.approx(500.0)


def test_sub_index_saturates_above_last_breakpoint() -> None:
    assert calculate_sub_index("pm2_5", 900) == pytest.approx(500.0)
    assert calculate_sub_index("pm10", 5000) == pytest.approx(500.0)


def test_sub_index_keeps_nan_and_rejects_unknown_pollutant() -> None:
    assert np.isnan(calculate_sub_index("pm2_5", float("nan")))
    result = calculate_sub_index("pm2_5", np.array([np.nan, 60.0]))
    assert np.isnan(result[0]) and result[1] == pytest.approx(100.0)
    with pytest.raises(ValueError):
        calculate_sub_index("co2", 10)


# ---------------------------------------------------------------------------
# AQI categories and dict/DataFrame calculation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("aqi", "expected"),
    [
        (None, "No data"),
        (float("nan"), "No data"),
        (0, "Good"),
        (50, "Good"),
        (51, "Satisfactory"),
        (100, "Satisfactory"),
        (101, "Moderate"),
        (200, "Moderate"),
        (201, "Poor"),
        (300, "Poor"),
        (301, "Very Poor"),
        (400, "Very Poor"),
        (401, "Severe"),
        (500, "Severe"),
    ],
)
def test_aqi_category_boundaries(aqi, expected: str) -> None:
    assert aqi_category(aqi) == expected


def test_aqi_category_series() -> None:
    categories = aqi_category(pd.Series([25.0, 75.0, 150.0, np.nan, 450.0]))
    assert categories.tolist() == ["Good", "Satisfactory", "Moderate", "No data", "Severe"]


def test_calculate_aqi_dict_requires_three_pollutants_and_picks_max() -> None:
    # Only two pollutants -> no AQI.
    insufficient = calculate_aqi_from_concentrations({"pm2_5": 80, "pm10": 100})
    assert np.isnan(insufficient["aqi"])
    assert insufficient["category"] == "No data"
    assert insufficient["dominant_pollutant"] is None

    result = calculate_aqi_from_concentrations(
        {"pm2_5": 60, "pm10": 100, "nitrogen_dioxide": 40, "carbon_monoxide": 3000}
    )
    # PM2.5 sub-index 100, PM10 100, NO2 50, CO 3000 µg/m³ = 3 mg/m³ ->
    # 100 + (3 - 2) / (10 - 2) * (200 - 100) = 112.5, which dominates.
    assert result["dominant_pollutant"] == "carbon_monoxide"
    assert result["aqi"] == pytest.approx(112.5)
    assert result["category"] == "Moderate"
    assert result["sub_indices"]["pm2_5"] == pytest.approx(100.0)
    assert result["sub_indices"]["carbon_monoxide"] == pytest.approx(112.5)


def test_calculate_aqi_dataframe_input() -> None:
    frame = pd.DataFrame(
        {
            "pm2_5": [60.0, 80.0, 20.0],
            "pm10": [100.0, 100.0, 30.0],
            "nitrogen_dioxide": [40.0, 40.0, 20.0],
            "carbon_monoxide": [1000.0, np.nan, np.nan],
        }
    )
    result = calculate_aqi_from_concentrations(frame)
    # Row 1: PM2.5 60 -> 100 overall. Row 2: PM2.5 80 -> 100 + (80-60)/(90-60)*100 = 166.7.
    assert result["aqi"].tolist()[:2] == pytest.approx([100.0, 166.7])
    assert result["dominant_pollutant"].iloc[0] == "pm2_5"
    assert result["dominant_pollutant"].iloc[1] == "pm2_5"
    # Row 2 has only 3 valid pollutants -> still valid (sub-indices 33.3 for PM2.5, 30 for PM10, 25 for NO2).
    assert result["aqi"].iloc[2] == pytest.approx(33.3)
    assert result["dominant_pollutant"].iloc[2] == "pm2_5"


# ---------------------------------------------------------------------------
# Rolling CPCB series
# ---------------------------------------------------------------------------
def test_rolling_series_waits_for_enough_history_and_is_time_causal() -> None:
    hours = 60
    timestamps = pd.date_range("2026-01-01", periods=hours, freq="h")
    data = pd.DataFrame(
        {
            "timestamp": timestamps,
            "pm2_5": 60.0,
            "pm10": 100.0,
            "nitrogen_dioxide": 40.0,
            "sulphur_dioxide": 40.0,
            "carbon_monoxide": 1000.0,
            "ozone": 50.0,
        }
    )
    result = compute_cpcb_aqi_series(data)

    # 24h windows need 18 of 24 periods, so the first valid AQI is at row 17
    # (before that only CO and O3 are available -> fewer than 3 pollutants).
    assert result["aqi_cpcb"].iloc[:17].isna().all()
    assert result["aqi_cpcb"].iloc[17] == pytest.approx(100.0)
    assert result["dominant_pollutant"].iloc[17] == "pm2_5"
    assert result["aqi_pollutants_used"].iloc[17] == 6

    # Changing future concentrations must not change earlier AQI rows.
    changed = data.copy()
    changed.loc[changed.index > 40, "pm2_5"] = 400.0
    changed_result = compute_cpcb_aqi_series(changed)
    pd.testing.assert_series_equal(
        result.loc[result.index <= 40, "aqi_cpcb"],
        changed_result.loc[changed_result.index <= 40, "aqi_cpcb"],
    )
    # But the change does show up after the 24h trailing window has passed.
    assert changed_result["aqi_cpcb"].iloc[-1] > result["aqi_cpcb"].iloc[-1]


def test_rolling_series_has_no_aqi_when_pollutants_missing() -> None:
    timestamps = pd.date_range("2026-01-01", periods=40, freq="h")
    data = pd.DataFrame({"timestamp": timestamps, "pm2_5": 60.0, "pm10": 100.0})
    result = compute_cpcb_aqi_series(data)
    assert result["aqi_cpcb"].isna().all()
    assert result["dominant_pollutant"].isna().all()


def test_averaging_windows_match_cpcb_definition() -> None:
    assert AVERAGING_HOURS["pm2_5"] == 24
    assert AVERAGING_HOURS["pm10"] == 24
    assert AVERAGING_HOURS["nitrogen_dioxide"] == 24
    assert AVERAGING_HOURS["sulphur_dioxide"] == 24
    assert AVERAGING_HOURS["carbon_monoxide"] == 8
    assert AVERAGING_HOURS["ozone"] == 8


# ---------------------------------------------------------------------------
# prepare_city_history
# ---------------------------------------------------------------------------
def test_prepare_city_history_blanks_future_pollutants_but_keeps_weather() -> None:
    combined = make_combined(hours=36)
    anchor = combined["timestamp"].iloc[29]

    # Simulate an API that also returns pollutant forecast values after the anchor.
    combined_future = combined.copy()
    combined_future.loc[combined_future["timestamp"] > anchor, POLLUTANT_COLUMNS] = 9999.0

    clean = prepare_city_history(combined, anchor)
    polluted_future = prepare_city_history(combined_future, anchor)

    expected_columns = ["aqi_cpcb", "dominant_pollutant", "aqi_pollutants_used"] + [
        f"sub_{pollutant}" for pollutant in POLLUTANT_COLUMNS
    ]
    for frame in (clean, polluted_future):
        future = frame[frame["timestamp"] > anchor]
        assert len(future) == 6
        # No future air-quality values survive.
        assert future[POLLUTANT_COLUMNS].isna().all().all()
        assert future["us_aqi_api"].isna().all()
        assert future["aqi_cpcb"].isna().all()
        assert future["dominant_pollutant"].isna().all()
        # Weather forecast rows are kept.
        assert future["temperature_2m"].notna().all()
        assert future["temperature_2m"].iloc[0] == pytest.approx(22.0)
        for column in expected_columns:
            assert column in frame.columns

        observed = frame[frame["timestamp"] <= anchor]
        assert observed["aqi_cpcb"].notna().sum() == len(observed) - 17
        assert observed["aqi_cpcb"].dropna().iloc[0] == pytest.approx(100.0)
        assert observed["dominant_pollutant"].dropna().iloc[-1] == "pm2_5"
        assert observed["aqi_pollutants_used"].iloc[-1] == 6

    # Future pollutant values never leak into the observed AQI series.
    left = clean[clean["timestamp"] <= anchor]["aqi_cpcb"].reset_index(drop=True)
    right = polluted_future[polluted_future["timestamp"] <= anchor]["aqi_cpcb"].reset_index(drop=True)
    pd.testing.assert_series_equal(left, right)


def test_prepare_city_history_handles_duplicates_gaps_and_invalid_values() -> None:
    combined = make_combined(hours=30)
    anchor = combined["timestamp"].iloc[-1]

    # Duplicate one timestamp with values averaging to 60, and drop another hour.
    duplicate = combined.iloc[[11]].copy()
    duplicate["pm2_5"] = 90.0
    combined.loc[11, "pm2_5"] = 30.0
    combined = pd.concat([combined, duplicate], ignore_index=True)
    combined = combined[combined["timestamp"] != combined["timestamp"].iloc[4]].reset_index(drop=True)

    clean = prepare_city_history(combined, anchor)
    # Every hour is present after resampling.
    expected_index = pd.date_range(clean["timestamp"].min(), clean["timestamp"].max(), freq="h")
    assert clean["timestamp"].tolist() == expected_index.tolist()
    # Duplicate at hour 11 was averaged to 60.
    assert clean.loc[clean["timestamp"] == pd.Timestamp("2026-01-01 11:00"), "pm2_5"].iloc[0] == pytest.approx(60.0)
    # The dropped hour was re-inserted by resampling; a one-hour interior gap is
    # interpolated from its observed neighbours.
    gap_value = clean.loc[clean["timestamp"] == pd.Timestamp("2026-01-01 04:00"), "pm2_5"].iloc[0]
    assert gap_value == pytest.approx(60.0)

    # Out-of-range readings are invalidated, never silently clipped into valid values.
    invalid = make_combined(hours=30)
    invalid_anchor = invalid["timestamp"].iloc[-1]
    invalid.loc[invalid.index[24:], "pm2_5"] = -50.0
    invalid.loc[invalid.index[20:], "pm10"] = 99999.0
    invalid.loc[invalid.index[22:], "temperature_2m"] = 150.0
    cleaned_invalid = prepare_city_history(invalid, invalid_anchor)

    assert cleaned_invalid["pm2_5"].dropna().ge(0).all()
    assert cleaned_invalid["pm2_5"].max() <= 2000
    assert cleaned_invalid["pm10"].max() <= 3000
    # Interior interpolation fills at most two hours; the rest of the bad block stays NaN.
    assert pd.isna(cleaned_invalid.loc[cleaned_invalid.index[27], "pm2_5"])
    assert pd.isna(cleaned_invalid.loc[cleaned_invalid.index[27], "pm10"])
    # Temperature observations are interpolated only briefly and never exceed the valid range.
    assert cleaned_invalid["temperature_2m"].dropna().le(60).all()


def test_prepare_city_history_validates_input() -> None:
    with pytest.raises(ValueError):
        prepare_city_history(pd.DataFrame(), "2026-01-02 00:00")
    short = make_combined(hours=10)
    with pytest.raises(ValueError):
        prepare_city_history(short, short["timestamp"].iloc[-1], min_history_hours=24)


def test_upsert_current_reading_overlays_matching_hour_and_appends_missing_hour() -> None:
    combined = make_combined(hours=30)
    clean = prepare_city_history(combined, combined["timestamp"].iloc[-1])
    anchor_time = pd.Timestamp("2026-01-01 14:40")

    updated = upsert_current_reading(clean, {"pm2_5": 55.5, "pm10": None}, anchor_time)
    hour_row = updated[updated["timestamp"] == pd.Timestamp("2026-01-01 14:00")].iloc[0]
    assert hour_row["pm2_5"] == pytest.approx(55.5)
    assert hour_row["pm10"] == pytest.approx(100.0)  # None leaves the existing value untouched

    # A current time outside the frame adds a new row instead of being dropped.
    later = upsert_current_reading(updated, {"pm2_5": 70.0}, pd.Timestamp("2026-01-02 06:15"))
    assert later["timestamp"].max() == pd.Timestamp("2026-01-02 06:00")
    assert later.loc[later["timestamp"] == pd.Timestamp("2026-01-02 06:00"), "pm2_5"].iloc[0] == pytest.approx(70.0)

    # Empty or invalid current payloads leave the frame unchanged.
    same = upsert_current_reading(updated, None, anchor_time)
    pd.testing.assert_frame_equal(updated, same)
    bad_time = upsert_current_reading(updated, {"pm2_5": 10.0}, "not-a-time")
    pd.testing.assert_frame_equal(updated, bad_time)


def test_latest_observation_returns_last_valid_row() -> None:
    combined = make_combined(hours=36)
    anchor = combined["timestamp"].iloc[29]
    clean = prepare_city_history(combined, anchor)
    latest = latest_observation(clean)
    assert latest["timestamp"] == anchor
    assert latest["aqi_cpcb"] == pytest.approx(100.0)
    assert latest["category"] == "Satisfactory"

    empty = pd.DataFrame({"timestamp": [anchor], "aqi_cpcb": [np.nan]})
    with pytest.raises(ValueError):
        latest_observation(empty)


# ---------------------------------------------------------------------------
# Freshness
# ---------------------------------------------------------------------------
def test_data_freshness_status_and_labels() -> None:
    reference = pd.Timestamp("2026-01-02 12:00")

    fresh = data_freshness(reference - pd.Timedelta(hours=1), reference)
    assert fresh["status"] == "Fresh"
    assert fresh["age_label"] == "1.0 hours ago"

    recent = data_freshness(reference - pd.Timedelta(minutes=20), reference)
    assert recent["status"] == "Fresh"
    assert recent["age_label"] == "20 min ago"

    delayed = data_freshness(reference - pd.Timedelta(hours=4), reference)
    assert delayed["status"] == "Delayed"

    stale = data_freshness(reference - pd.Timedelta(hours=10), reference)
    assert stale["status"] == "Stale"
    assert stale["age_label"] == "10.0 hours ago"

    old = data_freshness(reference - pd.Timedelta(days=3), reference)
    assert old["status"] == "Stale"
    assert old["age_label"] == "3.0 days ago"

    # Future timestamps are clamped to zero age instead of producing negative ages.
    future = data_freshness(reference + pd.Timedelta(hours=1), reference)
    assert future["age_hours"] == 0.0
    assert future["status"] == "Fresh"
    assert future["age_label"] == "0 min ago"
