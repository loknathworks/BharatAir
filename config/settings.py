"""Central configuration for Bharat AI.

All paths are resolved relative to the project root so the app works from
VS Code, Streamlit Community Cloud, and the command line without changes.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
APP_NAME = "Bharat AI"
APP_TAGLINE = "Intelligent Air Quality Forecasting & Monitoring"
APP_VERSION = "1.0.0"
DEFAULT_CITY = "Indore"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
MODELS_DIR = ROOT_DIR / "models"
SAVED_MODEL_DIR = MODELS_DIR / "saved_model"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

TRAINING_RAW_PATH = RAW_DIR / "training_raw.csv"
TRAINING_PROCESSED_PATH = PROCESSED_DIR / "training_data.csv"
MODEL_PATH = SAVED_MODEL_DIR / "aqi_model.joblib"
METRICS_PATH = SAVED_MODEL_DIR / "metrics.json"
SAMPLE_DATASET_PATH = SAMPLE_DIR / "indore_sample.csv"

for _directory in (RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, SAVED_MODEL_DIR, ARTIFACTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
TIMEZONE = "Asia/Kolkata"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
REQUEST_TIMEOUT = 30
API_RETRIES = 2
PAST_DAYS_HISTORY = 92
FORECAST_DAYS = 7
FORECAST_HORIZON_HOURS = 24 * FORECAST_DAYS
# New BHARAT_AI_* names are preferred; the earlier AIR_GUARD_* names still work.
CACHE_TTL_SECONDS = _env_int(
    "BHARAT_AI_CACHE_TTL", _env_int("AIR_GUARD_CACHE_TTL", 600)
)

AIR_API_CURRENT_VARS = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "ozone",
]
AIR_API_HOURLY_VARS = AIR_API_CURRENT_VARS + ["us_aqi"]
WEATHER_HOURLY_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m"]

API_SOURCE_NAME = "Open-Meteo Air Quality API (CAMS-based) + Open-Meteo Weather API"
API_ATTRIBUTION = (
    "Air quality and weather data by Open-Meteo.com (CC BY 4.0). "
    "Air-quality fields are CAMS-based model/reanalysis data, not an official "
    "CPCB station reading."
)

# Preset Indian cities. Any other Indian city can be resolved through the
# Open-Meteo geocoding API from the dashboard city search.
CITIES: dict[str, dict[str, float | str]] = {
    "Delhi": {"latitude": 28.6139, "longitude": 77.2090, "state": "Delhi"},
    "Mumbai": {"latitude": 19.0760, "longitude": 72.8777, "state": "Maharashtra"},
    "Kolkata": {"latitude": 22.5726, "longitude": 88.3639, "state": "West Bengal"},
    "Chennai": {"latitude": 13.0827, "longitude": 80.2707, "state": "Tamil Nadu"},
    "Bengaluru": {"latitude": 12.9716, "longitude": 77.5946, "state": "Karnataka"},
    "Hyderabad": {"latitude": 17.3850, "longitude": 78.4867, "state": "Telangana"},
    "Pune": {"latitude": 18.5204, "longitude": 73.8567, "state": "Maharashtra"},
    "Ahmedabad": {"latitude": 23.0225, "longitude": 72.5714, "state": "Gujarat"},
    "Jaipur": {"latitude": 26.9124, "longitude": 75.7873, "state": "Rajasthan"},
    "Lucknow": {"latitude": 26.8467, "longitude": 80.9462, "state": "Uttar Pradesh"},
    "Bhopal": {"latitude": 23.2599, "longitude": 77.4126, "state": "Madhya Pradesh"},
    "Indore": {"latitude": 22.7196, "longitude": 75.8577, "state": "Madhya Pradesh"},
}
CITY_NAMES = list(CITIES.keys())

# ---------------------------------------------------------------------------
# Machine learning
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
# Remaining 15% is the untouched chronological test set.
MIN_TRAINING_ROWS = 500
WALK_FORWARD_SPLITS = 3
BACKTEST_ORIGIN_STEP_HOURS = 24
MIN_HISTORY_HOURS = 24 * 8  # 8 days of hourly context for forecasting
MIN_VALIDATION_RMSE_IMPROVEMENT = 0.0  # best ML model chosen on validation RMSE

TARGET_COLUMN = "aqi_cpcb"
LAG_HOURS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
ROLLING_WINDOWS = [6, 12, 24, 48, 168]
WEATHER_COLUMNS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m"]
POLLUTANT_COLUMNS = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "ozone",
]

# ---------------------------------------------------------------------------
# AI assistant (DeepSeek uses an OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 700
CHAT_HISTORY_LIMIT = 12

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("BHARAT_AI_LOG_LEVEL") or os.getenv("AIR_GUARD_LOG_LEVEL", "INFO")
