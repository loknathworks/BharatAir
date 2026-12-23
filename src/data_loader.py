"""Live and historical data access for Bharat AI.

Primary source: Open-Meteo Air Quality API (CAMS-based) for pollutant
concentrations and Open-Meteo Forecast API for weather. No API key is needed.
Failures are raised as ``DataSourceError``; the app never silently invents or
substitutes measurements.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from config.settings import (
    AIR_API_CURRENT_VARS,
    AIR_API_HOURLY_VARS,
    AIR_QUALITY_URL,
    API_ATTRIBUTION,
    API_RETRIES,
    API_SOURCE_NAME,
    CITIES,
    FORECAST_DAYS,
    GEOCODING_URL,
    PAST_DAYS_HISTORY,
    POLLUTANT_COLUMNS,
    REQUEST_TIMEOUT,
    TIMEZONE,
    WEATHER_COLUMNS,
    WEATHER_HOURLY_VARS,
    WEATHER_URL,
)
from src.preprocessing import (
    latest_observation,
    prepare_city_history,
    upsert_current_reading,
)

logger = logging.getLogger(__name__)


class DataSourceError(RuntimeError):
    """Raised when live or historical data cannot be retrieved or parsed."""


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(API_RETRIES + 1):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": "BharatAI/1.0 (educational capstone project)"},
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise DataSourceError("The data service returned an unexpected response.")
            if payload.get("error"):
                raise DataSourceError(str(payload.get("reason") or "Data service error."))
            return payload
        except (requests.RequestException, ValueError, DataSourceError) as exc:
            last_error = exc
            if attempt < API_RETRIES:
                time.sleep(1.0 + attempt)
            else:
                break

    logger.warning("Request failed for %s: %s", url, last_error)
    raise DataSourceError(
        "Could not reach the Open-Meteo data service. Check your internet "
        f"connection and try again. ({type(last_error).__name__})"
    )


def _parse_local_time(value: Any) -> pd.Timestamp | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slug(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


# ---------------------------------------------------------------------------
# City resolution
# ---------------------------------------------------------------------------
def resolve_city(city: str | dict[str, Any]) -> dict[str, Any]:
    """Resolve a city name to coordinates, preferring the preset Indian list.

    Unknown names are looked up with the Open-Meteo geocoding API. Only Indian
    results are accepted so every forecast in the app stays within the intended
    domain.
    """
    if isinstance(city, dict) and city.get("latitude") is not None:
        return {
            "name": city.get("name", "Unknown"),
            "latitude": float(city["latitude"]),
            "longitude": float(city["longitude"]),
            "state": city.get("state", ""),
            "country": city.get("country", "India"),
            "is_preset": bool(city.get("is_preset", False)),
            "source": city.get("source", "Provided coordinates"),
        }

    name = str(city).strip()
    if not name:
        raise DataSourceError("Please enter a city name.")

    for preset_name, info in CITIES.items():
        if preset_name.casefold() == name.casefold():
            return {
                "name": preset_name,
                "latitude": float(info["latitude"]),
                "longitude": float(info["longitude"]),
                "state": str(info.get("state", "")),
                "country": "India",
                "is_preset": True,
                "source": "Preset Indian city list",
            }

    payload = _get_json(
        GEOCODING_URL,
        {
            "name": name,
            "count": 10,
            "language": "en",
            "format": "json",
            "countryCode": "IN",
        },
    )
    results = payload.get("results") or []
    indian_results = [item for item in results if item.get("country_code") == "IN"]
    if not indian_results:
        raise DataSourceError(
            f"Could not find an Indian city matching '{name}'. Try a nearby major city."
        )

    best = indian_results[0]
    return {
        "name": best.get("name", name),
        "latitude": float(best["latitude"]),
        "longitude": float(best["longitude"]),
        "state": best.get("admin1", ""),
        "country": best.get("country", "India"),
        "is_preset": False,
        "source": "Open-Meteo Geocoding API",
    }


# ---------------------------------------------------------------------------
# Raw API calls
# ---------------------------------------------------------------------------
def fetch_air_quality(
    latitude: float,
    longitude: float,
    past_days: int = PAST_DAYS_HISTORY,
    forecast_days: int = FORECAST_DAYS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch hourly air-quality fields plus the latest ``current`` reading."""
    past_days = int(max(1, min(92, past_days)))
    forecast_days = int(max(1, min(7, forecast_days)))

    payload = _get_json(
        AIR_QUALITY_URL,
        {
            "latitude": round(float(latitude), 4),
            "longitude": round(float(longitude), 4),
            "current": ",".join(AIR_API_CURRENT_VARS),
            "hourly": ",".join(AIR_API_HOURLY_VARS),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": TIMEZONE,
        },
    )

    hourly = payload.get("hourly")
    if not hourly or not hourly.get("time"):
        raise DataSourceError("The air-quality service did not return hourly data.")

    frame = pd.DataFrame({"timestamp": pd.to_datetime(hourly["time"], errors="coerce")})
    for variable in AIR_API_HOURLY_VARS:
        source_name = "us_aqi" if variable == "us_aqi" else variable
        target_name = "us_aqi_api" if variable == "us_aqi" else variable
        if variable in hourly:
            frame[target_name] = pd.to_numeric(hourly[variable], errors="coerce")
        elif source_name in hourly:
            frame[target_name] = pd.to_numeric(hourly[source_name], errors="coerce")

    current_raw = payload.get("current") or {}
    current: dict[str, Any] = {}
    for key, value in current_raw.items():
        if key in {"time", "interval"}:
            continue
        target_key = "us_aqi_api" if key == "us_aqi" else key
        current[target_key] = value

    current_time = _parse_local_time(current_raw.get("time"))
    if current_time is None:
        valid_times = frame["timestamp"].dropna()
        current_time = valid_times.max() if not valid_times.empty else None

    meta = {
        "source": API_SOURCE_NAME,
        "air_quality_source": "Open-Meteo Air Quality API (CAMS-based model/reanalysis data)",
        "weather_source": "Open-Meteo Weather Forecast API",
        "attribution": API_ATTRIBUTION,
        "endpoint": AIR_QUALITY_URL,
        "timezone": payload.get("timezone", TIMEZONE),
        "timezone_abbreviation": payload.get("timezone_abbreviation", "IST"),
        "latitude": payload.get("latitude", latitude),
        "longitude": payload.get("longitude", longitude),
        "elevation": payload.get("elevation"),
        "hourly_units": payload.get("hourly_units", payload.get("current_units", {})),
        "current": current,
        "current_time": current_time,
        "fetched_at_utc": _utc_now_iso(),
    }
    return frame, meta


def fetch_weather(
    latitude: float,
    longitude: float,
    past_days: int = PAST_DAYS_HISTORY,
    forecast_days: int = FORECAST_DAYS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch hourly weather observations and forecast weather."""
    past_days = int(max(1, min(92, past_days)))
    forecast_days = int(max(1, min(16, forecast_days)))

    payload = _get_json(
        WEATHER_URL,
        {
            "latitude": round(float(latitude), 4),
            "longitude": round(float(longitude), 4),
            "hourly": ",".join(WEATHER_HOURLY_VARS),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": TIMEZONE,
        },
    )

    hourly = payload.get("hourly")
    if not hourly or not hourly.get("time"):
        raise DataSourceError("The weather service did not return hourly data.")

    frame = pd.DataFrame({"timestamp": pd.to_datetime(hourly["time"], errors="coerce")})
    for variable in WEATHER_HOURLY_VARS:
        raw_values = hourly.get(variable)
        if raw_values is None:
            frame[variable] = np.nan
        else:
            frame[variable] = pd.to_numeric(raw_values, errors="coerce")

    meta = {
        "weather_endpoint": WEATHER_URL,
        "weather_units": payload.get("hourly_units", {}),
        "weather_fetched_at_utc": _utc_now_iso(),
    }
    return frame, meta


# ---------------------------------------------------------------------------
# Combined city bundle used by Streamlit pages
# ---------------------------------------------------------------------------
def load_city_bundle(
    city: str | dict[str, Any],
    past_days: int = PAST_DAYS_HISTORY,
    forecast_days: int = FORECAST_DAYS,
    require_weather: bool = False,
) -> dict[str, Any]:
    """Fetch, merge, clean, and enrich one city's air-quality data.

    Returns a dictionary with:
    * ``history``: hourly frame with observed AQI columns and future weather
    * ``anchor_time``: latest observation time used as the forecast origin
    * ``meta``: source, timestamps, units, and API current readings
    * ``current``: newest calculated observation (not the raw API AQI)
    """
    location = resolve_city(city)
    latitude, longitude = location["latitude"], location["longitude"]

    # Air quality and weather are independent requests, so issue them together.
    with ThreadPoolExecutor(max_workers=2) as pool:
        air_future = pool.submit(
            fetch_air_quality, latitude, longitude, past_days, forecast_days
        )
        weather_future = pool.submit(
            fetch_weather, latitude, longitude, past_days, forecast_days
        )
        air_frame, air_meta = air_future.result()

        weather_frame: pd.DataFrame | None
        weather_meta: dict[str, Any] = {}
        weather_error: str | None = None
        try:
            weather_frame, weather_meta = weather_future.result()
        except DataSourceError as exc:
            if require_weather:
                raise
            weather_frame = None
            weather_error = str(exc)
            logger.warning("Weather unavailable for %s: %s", location["name"], exc)

    if weather_frame is not None and not weather_frame.empty:
        merged = air_frame.merge(weather_frame, on="timestamp", how="outer")
    else:
        merged = air_frame.copy()
        for column in WEATHER_COLUMNS:
            merged[column] = np.nan

    anchor_time = air_meta.get("current_time")
    if anchor_time is None:
        valid = merged["timestamp"].dropna()
        anchor_time = valid.max() if not valid.empty else pd.Timestamp.now()
    anchor_time = pd.Timestamp(anchor_time)

    # Put the freshest API current reading at the current hour before AQI calc.
    merged = upsert_current_reading(merged, air_meta.get("current"), anchor_time)
    history = prepare_city_history(merged, anchor_time=anchor_time)

    meta = {**air_meta, **weather_meta}
    meta["weather_error"] = weather_error
    meta["anchor_time"] = anchor_time.floor("h")
    meta["city"] = location["name"]
    meta["state"] = location.get("state", "")
    meta["requested_coordinates"] = {
        "latitude": latitude,
        "longitude": longitude,
    }

    try:
        current = latest_observation(history)
    except ValueError:
        current = {}

    return {
        "city": location["name"],
        "location": location,
        "history": history,
        "anchor_time": anchor_time,
        "current": current,
        "meta": meta,
    }


def fetch_multi_city_bundles(
    city_names: list[str] | None = None,
    past_days: int = 2,
    forecast_days: int = 1,
    max_workers: int = 6,
) -> dict[str, dict[str, Any]]:
    """Fetch current air-quality context for several cities concurrently.

    Individual city failures are returned as ``{"error": "..."}`` so one bad
    request does not take down the entire comparison page.
    """
    names = city_names or list(CITIES.keys())
    results: dict[str, dict[str, Any]] = {}

    def _load(name: str) -> dict[str, Any]:
        try:
            return load_city_bundle(
                name,
                past_days=past_days,
                forecast_days=forecast_days,
                require_weather=False,
            )
        except Exception as exc:  # noqa: BLE001 - report failure per city
            logger.warning("City bundle failed for %s: %s", name, exc)
            return {"error": str(exc), "city": name}

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(names)))) as pool:
        futures = {pool.submit(_load, name): name for name in names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as exc:  # noqa: BLE001
                results[name] = {"error": str(exc), "city": name}

    # Preserve requested order for deterministic tables/charts.
    return {name: results.get(name, {"error": "No response", "city": name}) for name in names}
