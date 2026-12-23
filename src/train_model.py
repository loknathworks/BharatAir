"""Train, validate, backtest, and persist the Bharat AI AQI model.

Usage (from the project root, inside the virtual environment):

    python -m src.train_model --download
    python -m src.train_model

``--download`` collects fresh 92-day hourly history for the preset Indian
cities from Open-Meteo before training. Without it, the script uses the
existing processed dataset if present, otherwise it downloads automatically.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from config.settings import (
    APP_VERSION,
    CITY_NAMES,
    METRICS_PATH,
    MIN_TRAINING_ROWS,
    MODEL_PATH,
    PAST_DAYS_HISTORY,
    POLLUTANT_COLUMNS,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DIR,
    SAMPLE_DATASET_PATH,
    TARGET_COLUMN,
    TRAINING_PROCESSED_PATH,
    TRAINING_RAW_PATH,
    VAL_FRACTION,
    TRAIN_FRACTION,
    WALK_FORWARD_SPLITS,
    WEATHER_COLUMNS,
)
from src.data_loader import DataSourceError, load_city_bundle
from src.evaluation import chronological_split, regression_metrics, walk_forward_splits
from src.explainability import compute_feature_importance
from src.feature_engineering import (
    build_forecast_row,
    build_training_features,
    defaults_from_enriched,
    feature_columns_for,
)
from src.forecasting import ForecastError, generate_forecast
from src.preprocessing import POLLUTANT_LABELS

logger = logging.getLogger("bharat_ai.train")

CORE_COLUMNS = [
    "timestamp",
    "city",
    *POLLUTANT_COLUMNS,
    "us_aqi_api",
    *WEATHER_COLUMNS,
    TARGET_COLUMN,
    "dominant_pollutant",
    "aqi_pollutants_used",
]


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
def _empty_column() -> Any:
    return np.nan


def _collect_one_city(city: str, past_days: int) -> pd.DataFrame:
    bundle = load_city_bundle(
        city,
        past_days=past_days,
        forecast_days=1,
        require_weather=True,
    )
    history = bundle["history"].copy()
    history = history[history["timestamp"] <= bundle["anchor_time"]].copy()
    history["city"] = city
    history = history[history[TARGET_COLUMN].notna()].copy()
    for column in CORE_COLUMNS:
        if column not in history.columns:
            history[column] = _empty_column()
    return history[CORE_COLUMNS]


def collect_training_data(
    city_names: list[str] | None = None,
    past_days: int = PAST_DAYS_HISTORY,
    max_workers: int = 4,
) -> pd.DataFrame:
    """Download observed hourly history for multiple Indian cities."""
    names = city_names or list(CITY_NAMES)
    frames: list[pd.DataFrame] = []
    failures: dict[str, str] = {}

    logger.info("Downloading %s days of history for %s cities...", past_days, len(names))
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(names)))) as pool:
        futures = {pool.submit(_collect_one_city, name, past_days): name for name in names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                frame = future.result()
                if frame.empty:
                    raise DataSourceError("No valid observations were returned.")
                frames.append(frame)
                logger.info(
                    "  %-10s %5s rows | %s -> %s",
                    name,
                    f"{len(frame):,}",
                    frame["timestamp"].min().strftime("%d %b %H:%M"),
                    frame["timestamp"].max().strftime("%d %b %H:%M"),
                )
            except Exception as exc:  # noqa: BLE001
                failures[name] = str(exc)
                logger.warning("  %-10s FAILED: %s", name, exc)

    if not frames:
        details = "; ".join(f"{name}: {message}" for name, message in failures.items())
        raise DataSourceError(f"Could not collect training data for any city. {details}")

    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp", "city", TARGET_COLUMN])
    data = data.sort_values(["city", "timestamp"]).drop_duplicates(
        subset=["city", "timestamp"], keep="last"
    )
    data = data.reset_index(drop=True)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(TRAINING_RAW_PATH, index=False)
    logger.info("Raw training data saved: %s (%s rows)", TRAINING_RAW_PATH, f"{len(data):,}")

    # Small real-data sample for offline sanity checks/demonstrations. The live
    # app never substitutes this sample for live API data.
    sample_city = "Indore" if "Indore" in set(data["city"]) else data["city"].iloc[0]
    sample = data[data["city"] == sample_city].head(24 * 10).copy()
    SAMPLE_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_DATASET_PATH, index=False)

    if failures:
        logger.warning("Some cities could not be downloaded: %s", ", ".join(failures))
    return data


def load_training_data(path: Path = TRAINING_PROCESSED_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Training data not found at {path}")
    data = pd.read_csv(path)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    return data


# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------
def candidate_factories() -> list[tuple[str, Callable[[], Any]]]:
    """Return fresh candidate model factories (one per algorithm)."""
    factories: list[tuple[str, Callable[[], Any]]] = [
        (
            "Random Forest",
            lambda: RandomForestRegressor(
                n_estimators=180,
                max_depth=18,
                min_samples_leaf=3,
                max_features=0.7,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Gradient Boosting",
            lambda: GradientBoostingRegressor(
                n_estimators=180,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.85,
                min_samples_leaf=5,
                max_features=0.8,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    try:
        from xgboost import XGBRegressor

        factories.append(
            (
                "XGBoost",
                lambda: XGBRegressor(
                    n_estimators=450,
                    learning_rate=0.035,
                    max_depth=5,
                    min_child_weight=3,
                    subsample=0.85,
                    colsample_bytree=0.8,
                    reg_lambda=1.5,
                    reg_alpha=0.0,
                    objective="reg:squarederror",
                    eval_metric="rmse",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            )
        )
    except ImportError:
        logger.warning("XGBoost is not installed; it will be skipped.")

    return factories


def _model_table_row(
    name: str,
    model_type: str,
    cv_metrics: dict[str, Any] | None,
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    selected: bool,
    fit_seconds: float | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model": name,
        "type": model_type,
        "selected": bool(selected),
        "cv": cv_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "cv_rmse": None if cv_metrics is None else cv_metrics.get("rmse"),
        "val_rmse": val_metrics.get("rmse"),
        "val_mae": val_metrics.get("mae"),
        "val_r2": val_metrics.get("r2"),
        "val_mape": val_metrics.get("mape"),
        "test_rmse": test_metrics.get("rmse"),
        "test_mae": test_metrics.get("mae"),
        "test_r2": test_metrics.get("r2"),
        "test_mape": test_metrics.get("mape"),
    }
    if fit_seconds is not None:
        row["fit_seconds"] = round(float(fit_seconds), 2)
    return row


# ---------------------------------------------------------------------------
# Horizon-level backtesting
# ---------------------------------------------------------------------------
def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if np.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _backtest_horizons_sequential(
    actual_data: pd.DataFrame,
    model: Any,
    feature_names: list[str],
    city_list: list[str],
    defaults: dict[str, float],
    backtest_start: pd.Timestamp,
    backtest_end: pd.Timestamp,
    max_horizon: int = 168,
    step_hours: int = 24,
) -> dict[str, Any]:
    """Unused sequential backtest kept as a reference implementation.

    Forecast origins are placed every ``step_hours`` from just before
    ``backtest_start`` through ``backtest_end``. At each origin the model sees
    only data up to that origin; later observations are for scoring only.
    The persistence baseline predicts the origin AQI for every future hour.
    """
    start = pd.Timestamp(backtest_start).floor("h")
    end = pd.Timestamp(backtest_end).floor("h")
    horizon_length = int(max_horizon)

    model_sq = np.zeros(horizon_length + 1, dtype=float)
    model_abs = np.zeros(horizon_length + 1, dtype=float)
    model_err = np.zeros(horizon_length + 1, dtype=float)
    base_sq = np.zeros(horizon_length + 1, dtype=float)
    base_abs = np.zeros(horizon_length + 1, dtype=float)
    counts = np.zeros(horizon_length + 1, dtype=int)

    stub_artifact = {
        "model": model,
        "feature_names": feature_names,
        "city_list": city_list,
        "defaults": defaults,
        "horizon_rmse": [0.0] * horizon_length,
        "test_metrics": {},
    }

    origins_used = 0
    data = actual_data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp", "city", TARGET_COLUMN])
    history_columns = ["timestamp", TARGET_COLUMN, *WEATHER_COLUMNS]

    for city in city_list:
        city_frame = (
            data[data["city"] == city][history_columns]
            .sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="last")
            .reset_index(drop=True)
        )
        if city_frame.empty:
            continue

        origin = start - timedelta(hours=1)
        last_origin = end - timedelta(hours=step_hours)
        while origin <= last_origin:
            available = city_frame[
                (city_frame["timestamp"] <= origin) & city_frame[TARGET_COLUMN].notna()
            ]
            if len(available) < 169:
                origin += timedelta(hours=step_hours)
                continue

            remaining_hours = int((end - origin).total_seconds() // 3600)
            horizon = min(horizon_length, remaining_hours, step_hours * 7)
            horizon = max(0, horizon)
            if horizon < 1:
                origin += timedelta(hours=step_hours)
                continue

            bundle = {
                "city": city,
                "history": city_frame,
                "anchor_time": origin,
            }
            try:
                forecast = generate_forecast(
                    bundle=bundle,
                    artifact=stub_artifact,
                    horizon_hours=horizon,
                    origin_time=origin,
                    min_history=169,
                )
            except ForecastError as exc:
                logger.warning("Backtest skipped for %s at %s: %s", city, origin, exc)
                origin += timedelta(hours=step_hours)
                continue

            actual_future = city_frame[["timestamp", TARGET_COLUMN]].dropna()
            merged = forecast.merge(actual_future, on="timestamp", how="inner")
            if merged.empty:
                origin += timedelta(hours=step_hours)
                continue

            origin_aqi = float(available.sort_values("timestamp")[TARGET_COLUMN].iloc[-1])
            for row in merged.itertuples(index=False):
                h = int(row.horizon_hours)
                if h < 1 or h > horizon_length:
                    continue
                actual_value = float(row.aqi_cpcb)
                error = float(row.aqi_predicted) - actual_value
                baseline_error = origin_aqi - actual_value
                model_sq[h] += error * error
                model_abs[h] += abs(error)
                model_err[h] += error
                base_sq[h] += baseline_error * baseline_error
                base_abs[h] += abs(baseline_error)
                counts[h] += 1

            origins_used += 1
            origin += timedelta(hours=step_hours)

    if origins_used == 0 or counts[1:].sum() == 0:
        raise RuntimeError("Horizon backtesting produced no usable forecasts.")

    horizon_rmse: list[float] = []
    horizon_mae: list[float] = []
    baseline_rmse: list[float] = []
    baseline_mae: list[float] = []
    horizon_bias: list[float] = []
    horizon_counts: list[int] = []

    last_model_rmse = 20.0
    last_base_rmse = 20.0
    for h in range(1, horizon_length + 1):
        if counts[h] > 0:
            model_rmse_h = float(np.sqrt(model_sq[h] / counts[h]))
            base_rmse_h = float(np.sqrt(base_sq[h] / counts[h]))
            last_model_rmse = model_rmse_h
            last_base_rmse = base_rmse_h
            horizon_rmse.append(round(model_rmse_h, 3))
            horizon_mae.append(round(float(model_abs[h] / counts[h]), 3))
            baseline_rmse.append(round(base_rmse_h, 3))
            baseline_mae.append(round(float(base_abs[h] / counts[h]), 3))
            horizon_bias.append(round(float(model_err[h] / counts[h]), 3))
            horizon_counts.append(int(counts[h]))
        else:
            # Conservative interpolation if a long horizon lacks samples.
            scale = np.sqrt(h / max(1, max(i for i in range(1, horizon_length + 1) if counts[i] > 0)))
            horizon_rmse.append(round(last_model_rmse * scale, 3))
            horizon_mae.append(round(float(np.mean(horizon_mae[-24:]) if horizon_mae else last_model_rmse) * scale, 3))
            baseline_rmse.append(round(last_base_rmse * scale, 3))
            baseline_mae.append(round(float(np.mean(baseline_mae[-24:]) if baseline_mae else last_base_rmse) * scale, 3))
            horizon_bias.append(0.0)
            horizon_counts.append(0)

    multi_step: dict[str, dict[str, Any]] = {}
    for horizon in (24, 48, 72, 168):
        if horizon > horizon_length:
            continue
        model_rmse_h = horizon_rmse[horizon - 1]
        base_rmse_h = baseline_rmse[horizon - 1]
        multi_step[str(horizon)] = {
            "horizon_hours": horizon,
            "model_rmse": round(model_rmse_h, 2),
            "model_mae": round(horizon_mae[horizon - 1], 2),
            "baseline_rmse": round(base_rmse_h, 2),
            "baseline_mae": round(baseline_mae[horizon - 1], 2),
            "rmse_skill_vs_persistence": round(1.0 - model_rmse_h / base_rmse_h, 3) if base_rmse_h > 0 else None,
            "samples": int(horizon_counts[horizon - 1]),
        }

    return _summarize_horizon_errors(
        counts,
        model_sq,
        model_abs,
        model_err,
        base_sq,
        base_abs,
        origins_used,
        horizon_length,
    )


def _summarize_horizon_errors(
    counts: np.ndarray,
    model_sq: np.ndarray,
    model_abs: np.ndarray,
    model_err: np.ndarray,
    base_sq: np.ndarray,
    base_abs: np.ndarray,
    origins_used: int,
    horizon_length: int,
) -> dict[str, Any]:
    """Convert accumulated squared/absolute errors into horizon metrics."""
    horizon_rmse: list[float] = []
    horizon_mae: list[float] = []
    baseline_rmse: list[float] = []
    baseline_mae: list[float] = []
    horizon_bias: list[float] = []
    horizon_counts: list[int] = []

    last_model_rmse = 20.0
    last_base_rmse = 20.0
    last_populated = max((i for i in range(1, horizon_length + 1) if counts[i] > 0), default=1)

    for h in range(1, horizon_length + 1):
        if counts[h] > 0:
            model_rmse_h = float(np.sqrt(model_sq[h] / counts[h]))
            base_rmse_h = float(np.sqrt(base_sq[h] / counts[h]))
            last_model_rmse = model_rmse_h
            last_base_rmse = base_rmse_h
            horizon_rmse.append(round(model_rmse_h, 3))
            horizon_mae.append(round(float(model_abs[h] / counts[h]), 3))
            baseline_rmse.append(round(base_rmse_h, 3))
            baseline_mae.append(round(float(base_abs[h] / counts[h]), 3))
            horizon_bias.append(round(float(model_err[h] / counts[h]), 3))
            horizon_counts.append(int(counts[h]))
        else:
            # Conservative extrapolation only if a long horizon lacks samples.
            scale = float(np.sqrt(h / max(1, last_populated)))
            horizon_rmse.append(round(last_model_rmse * scale, 3))
            horizon_mae.append(
                round(float(np.mean(horizon_mae[-24:]) if horizon_mae else last_model_rmse) * scale, 3)
            )
            baseline_rmse.append(round(last_base_rmse * scale, 3))
            baseline_mae.append(
                round(float(np.mean(baseline_mae[-24:]) if baseline_mae else last_base_rmse) * scale, 3)
            )
            horizon_bias.append(0.0)
            horizon_counts.append(0)

    multi_step: dict[str, dict[str, Any]] = {}
    for horizon in (24, 48, 72, 168):
        if horizon > horizon_length:
            continue
        model_rmse_h = horizon_rmse[horizon - 1]
        base_rmse_h = baseline_rmse[horizon - 1]
        multi_step[str(horizon)] = {
            "horizon_hours": horizon,
            "model_rmse": round(model_rmse_h, 2),
            "model_mae": round(horizon_mae[horizon - 1], 2),
            "baseline_rmse": round(base_rmse_h, 2),
            "baseline_mae": round(baseline_mae[horizon - 1], 2),
            "rmse_skill_vs_persistence": round(1.0 - model_rmse_h / base_rmse_h, 3)
            if base_rmse_h > 0
            else None,
            "samples": int(horizon_counts[horizon - 1]),
        }

    return {
        "method": (
            "Recursive forecasts from daily origins over the validation+test period; "
            "persistence baseline predicts the origin AQI for all horizons."
        ),
        "origins_used": int(origins_used),
        "horizon_rmse": horizon_rmse,
        "horizon_mae": horizon_mae,
        "horizon_bias": horizon_bias,
        "horizon_counts": horizon_counts,
        "baseline_horizon_rmse": baseline_rmse,
        "baseline_horizon_mae": baseline_mae,
        "multi_step": multi_step,
    }


def backtest_horizons(
    actual_data: pd.DataFrame,
    model: Any,
    feature_names: list[str],
    city_list: list[str],
    defaults: dict[str, float],
    backtest_start: pd.Timestamp,
    backtest_end: pd.Timestamp,
    max_horizon: int = 168,
    step_hours: int = 24,
) -> dict[str, Any]:
    """Batched recursive backtest of forecast error by lead time.

    Forecast origins are placed every ``step_hours`` from just before
    ``backtest_start`` through ``backtest_end``. At each horizon step, all
    active origins are advanced together in one batch prediction. Each origin
    only ever sees actual AQI values up to its own origin plus its own prior
    predictions, so the recursion is identical to live forecasting while being
    dramatically faster than predicting one origin at a time (especially for
    Random Forest).
    """
    start = pd.Timestamp(backtest_start).floor("h")
    end = pd.Timestamp(backtest_end).floor("h")
    horizon_length = int(max_horizon)

    data = actual_data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp", "city", TARGET_COLUMN])
    history_columns = ["timestamp", TARGET_COLUMN, *WEATHER_COLUMNS]

    origins: list[dict[str, Any]] = []
    for city in city_list:
        city_frame = (
            data[data["city"] == city][history_columns]
            .sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="last")
            .reset_index(drop=True)
        )
        if city_frame.empty:
            continue

        weather = city_frame.set_index("timestamp")[WEATHER_COLUMNS].astype(float).ffill()
        actual_series = (
            city_frame.dropna(subset=[TARGET_COLUMN])
            .set_index("timestamp")[TARGET_COLUMN]
            .astype(float)
        )
        origin = start - timedelta(hours=1)
        while origin + timedelta(hours=step_hours) <= end:
            available = actual_series[actual_series.index <= origin]
            if len(available) >= 169:
                recent_index = available.index[-169:]
                expected = pd.date_range(recent_index[0], periods=169, freq="h")
                if np.array_equal(recent_index.to_numpy(), expected.to_numpy()):
                    max_future = min(origin + timedelta(hours=horizon_length), end)
                    future = actual_series[
                        (actual_series.index > origin) & (actual_series.index <= max_future)
                    ].to_dict()
                    if future:
                        origins.append(
                            {
                                "city": city,
                                "origin": origin,
                                "origin_aqi": float(available.iloc[-1]),
                                "values": available.iloc[-200:].astype(float).tolist(),
                                "future": future,
                                "weather": weather,
                            }
                        )
            origin += timedelta(hours=step_hours)

    if not origins:
        raise RuntimeError("Horizon backtesting could not create any valid forecast origins.")

    model_sq = np.zeros(horizon_length + 1, dtype=float)
    model_abs = np.zeros(horizon_length + 1, dtype=float)
    model_err = np.zeros(horizon_length + 1, dtype=float)
    base_sq = np.zeros(horizon_length + 1, dtype=float)
    base_abs = np.zeros(horizon_length + 1, dtype=float)
    counts = np.zeros(horizon_length + 1, dtype=int)

    for step in range(1, horizon_length + 1):
        rows: list[np.ndarray] = []
        active: list[tuple[dict[str, Any], pd.Timestamp]] = []
        for origin in origins:
            timestamp = origin["origin"] + timedelta(hours=step)
            if timestamp > end:
                continue
            weather_frame = origin["weather"]
            weather_row = (
                weather_frame.loc[timestamp].to_dict()
                if timestamp in weather_frame.index
                else {}
            )
            row = build_forecast_row(
                history_values=origin["values"],
                timestamp=timestamp,
                weather=weather_row,
                city=origin["city"],
                city_list=city_list,
                feature_names=feature_names,
                defaults=defaults,
            ).ravel()
            rows.append(row)
            active.append((origin, timestamp))

        if not rows:
            break

        batch = pd.DataFrame(np.vstack(rows), columns=feature_names)
        predictions = np.clip(np.asarray(model.predict(batch), dtype=float), 0.0, 500.0)

        for (origin, timestamp), prediction in zip(active, predictions):
            origin["values"].append(float(prediction))
            actual_value = origin["future"].get(timestamp)
            if actual_value is None or not np.isfinite(actual_value):
                continue
            error = float(prediction) - float(actual_value)
            baseline_error = origin["origin_aqi"] - float(actual_value)
            model_sq[step] += error * error
            model_abs[step] += abs(error)
            model_err[step] += error
            base_sq[step] += baseline_error * baseline_error
            base_abs[step] += abs(baseline_error)
            counts[step] += 1

        if step % 24 == 0 or step == 1:
            logger.info(
                "  backtest step %3d/%d | %3d active origins | %s scored samples",
                step,
                horizon_length,
                len(rows),
                f"{int(counts[step]):,}",
            )

    if counts[1:].sum() == 0:
        raise RuntimeError("Horizon backtesting produced no usable forecasts.")

    return _summarize_horizon_errors(
        counts,
        model_sq,
        model_abs,
        model_err,
        base_sq,
        base_abs,
        len(origins),
        horizon_length,
    )


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------
def train_pipeline(
    raw_data: pd.DataFrame,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    max_horizon: int = 168,
    run_backtest: bool = True,
) -> dict[str, Any]:
    """Run the complete chronological ML pipeline and save artifacts."""
    started_at = time.time()
    data = raw_data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp", "city", TARGET_COLUMN])
    data = data.sort_values(["city", "timestamp"]).reset_index(drop=True)

    if len(data) < MIN_TRAINING_ROWS:
        raise ValueError(
            f"Only {len(data)} valid rows are available; at least {MIN_TRAINING_ROWS} are required."
        )

    present_cities = set(data["city"].unique())
    city_list = [city for city in CITY_NAMES if city in present_cities]
    city_list.extend(sorted(present_cities.difference(city_list)))
    feature_names = feature_columns_for(city_list)

    logger.info("Building leakage-safe features for %s rows across %s cities...", f"{len(data):,}", len(city_list))
    X_all, y_all, enriched = build_training_features(data, city_list=city_list)
    enriched.to_csv(TRAINING_PROCESSED_PATH, index=False)
    logger.info("Processed feature table saved: %s (%s rows)", TRAINING_PROCESSED_PATH, f"{len(enriched):,}")

    train, validation, test, split_info = chronological_split(
        enriched, train_fraction=TRAIN_FRACTION, val_fraction=VAL_FRACTION
    )
    logger.info(
        "Chronological splits | train %s rows (%s -> %s) | val %s rows (%s -> %s) | test %s rows (%s -> %s)",
        f"{len(train):,}", split_info["train_start"] .strftime("%d %b %Y"), split_info["train_end"].strftime("%d %b %Y"),
        f"{len(validation):,}", split_info["validation_start"].strftime("%d %b %Y"), split_info["validation_end"].strftime("%d %b %Y"),
        f"{len(test):,}", split_info["test_start"].strftime("%d %b %Y"), split_info["test_end"].strftime("%d %b %Y"),
    )

    X_train, y_train = train[feature_names].astype(float), train[TARGET_COLUMN].astype(float)
    X_val, y_val = validation[feature_names].astype(float), validation[TARGET_COLUMN].astype(float)
    X_test, y_test = test[feature_names].astype(float), test[TARGET_COLUMN].astype(float)
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    training_frame = pd.concat([train, validation], ignore_index=True)
    all_defaults = defaults_from_enriched(training_frame)
    defaults = {name: float(all_defaults.get(name, 0.0)) for name in feature_names}

    factories = candidate_factories()
    if not factories:
        raise RuntimeError("No candidate ML models are available. Install scikit-learn/xgboost.")

    # ------------------------------------------------------------------
    # 1. Expanding-window walk-forward validation on the training split
    # ------------------------------------------------------------------
    logger.info("Running %s-fold expanding-window walk-forward validation...", WALK_FORWARD_SPLITS)
    splits = walk_forward_splits(train["timestamp"], n_splits=WALK_FORWARD_SPLITS)
    cv_true_parts: list[np.ndarray] = []
    cv_baseline_parts: list[np.ndarray] = []
    cv_prediction_parts: dict[str, list[np.ndarray]] = {name: [] for name, _ in factories}

    for fold_index, (train_idx, val_idx) in enumerate(splits, start=1):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
        cv_true_parts.append(y_va.to_numpy())
        cv_baseline_parts.append(X_va["aqi_lag_1"].to_numpy())
        fold_started = time.time()
        for name, factory in factories:
            model = factory()
            model.fit(X_tr, y_tr)
            cv_prediction_parts[name].append(np.asarray(model.predict(X_va), dtype=float))
        logger.info("  Walk-forward fold %s/%s complete in %.1fs", fold_index, len(splits), time.time() - fold_started)

    cv_metrics: dict[str, dict[str, Any]] = {}
    if cv_true_parts:
        cv_true = np.concatenate(cv_true_parts)
        cv_metrics["Persistence baseline"] = regression_metrics(cv_true, np.concatenate(cv_baseline_parts))
        for name, _ in factories:
            cv_metrics[name] = regression_metrics(cv_true, np.concatenate(cv_prediction_parts[name]))

    # ------------------------------------------------------------------
    # 2. Train on train split -> evaluate on chronological validation split
    # ------------------------------------------------------------------
    logger.info("Fitting candidates on the training split and evaluating on validation...")
    val_metrics: dict[str, dict[str, Any]] = {}
    fit_seconds: dict[str, float] = {}
    for name, factory in factories:
        fit_started = time.time()
        model = factory()
        model.fit(X_train, y_train)
        fit_seconds[name] = time.time() - fit_started
        predictions = np.asarray(model.predict(X_val), dtype=float)
        val_metrics[name] = regression_metrics(y_val, predictions)
        logger.info(
            "  %-18s val RMSE %.2f | MAE %.2f | R² %s",
            name,
            val_metrics[name]["rmse"],
            val_metrics[name]["mae"],
            f"{val_metrics[name]['r2']:.4f}" if val_metrics[name]["r2"] is not None else "n/a",
        )

    baseline_val_metrics = regression_metrics(y_val, X_val["aqi_lag_1"])
    best_name = min(val_metrics, key=lambda key: _safe_float(val_metrics[key].get("rmse"), float("inf")))
    baseline_val_rmse = _safe_float(baseline_val_metrics.get("rmse"), float("inf"))
    logger.info(
        "Selected model on validation RMSE: %s (%.2f vs persistence %.2f)",
        best_name,
        val_metrics[best_name]["rmse"],
        baseline_val_rmse,
    )

    # ------------------------------------------------------------------
    # 3. Refit all candidates on train+validation -> untouched test set
    # ------------------------------------------------------------------
    logger.info("Refitting candidates on train+validation and evaluating on the untouched test split...")
    test_metrics: dict[str, dict[str, Any]] = {}
    final_models: dict[str, Any] = {}
    for name, factory in factories:
        model = factory()
        model.fit(X_train_val, y_train_val)
        final_models[name] = model
        predictions = np.asarray(model.predict(X_test), dtype=float)
        test_metrics[name] = regression_metrics(y_test, predictions)
        logger.info(
            "  %-18s test RMSE %.2f | MAE %.2f | R² %s",
            name,
            test_metrics[name]["rmse"],
            test_metrics[name]["mae"],
            f"{test_metrics[name]['r2']:.4f}" if test_metrics[name]["r2"] is not None else "n/a",
        )

    baseline_test_metrics = regression_metrics(y_test, X_test["aqi_lag_1"])
    final_model = final_models[best_name]

    # ------------------------------------------------------------------
    # 4. Model comparison table
    # ------------------------------------------------------------------
    model_results: list[dict[str, Any]] = [
        _model_table_row(
            "Persistence baseline",
            "baseline",
            cv_metrics.get("Persistence baseline"),
            baseline_val_metrics,
            baseline_test_metrics,
            selected=False,
        )
    ]
    for name, _ in factories:
        model_results.append(
            _model_table_row(
                name,
                "ml",
                cv_metrics.get(name),
                val_metrics[name],
                test_metrics[name],
                selected=(name == best_name),
                fit_seconds=fit_seconds.get(name),
            )
        )

    # ------------------------------------------------------------------
    # 5. Feature importance (native tree importance, permutation fallback)
    # ------------------------------------------------------------------
    feature_importance = compute_feature_importance(
        final_model,
        feature_names,
        X_sample=X_test.head(600),
        y_sample=y_test.head(600),
        random_state=RANDOM_STATE,
    )

    # ------------------------------------------------------------------
    # 6. Horizon-level backtest for uncertainty bands and multi-step skill
    # ------------------------------------------------------------------
    backtest: dict[str, Any] = {}
    horizon_rmse: list[float] = []
    horizon_mae: list[float] = []
    baseline_rmse: list[float] = []
    if run_backtest:
        logger.info("Backtesting recursive forecasts by horizon on recent history (this can take a minute)...")
        backtest_started = time.time()
        backtest = backtest_horizons(
            actual_data=data,
            model=final_model,
            feature_names=feature_names,
            city_list=city_list,
            defaults=defaults,
            backtest_start=split_info["validation_start"],
            backtest_end=split_info["test_end"],
            max_horizon=max_horizon,
        )
        horizon_rmse = backtest["horizon_rmse"]
        horizon_mae = backtest["horizon_mae"]
        baseline_rmse = backtest["baseline_horizon_rmse"]
        logger.info("Horizon backtest finished in %.1fs", time.time() - backtest_started)
        for key, summary in backtest["multi_step"].items():
            logger.info(
                "  %3sh horizon: model RMSE %.2f | persistence RMSE %.2f | skill %.1f%%",
                key,
                summary["model_rmse"],
                summary["baseline_rmse"],
                100.0 * summary["rmse_skill_vs_persistence"] if summary["rmse_skill_vs_persistence"] is not None else 0.0,
            )
    else:
        test_rmse = _safe_float(test_metrics[best_name].get("rmse"), 20.0)
        horizon_rmse = [round(test_rmse * (1.0 + 0.04 * (h - 1)), 3) for h in range(1, max_horizon + 1)]
        horizon_mae = [round(_safe_float(test_metrics[best_name].get("mae"), test_rmse) * (1.0 + 0.04 * (h - 1)), 3) for h in range(1, max_horizon + 1)]
        baseline_rmse = [round(test_rmse * 1.25 * (1.0 + 0.05 * (h - 1)), 3) for h in range(1, max_horizon + 1)]

    trained_at = datetime.now(timezone.utc)
    artifact: dict[str, Any] = {
        "app_version": APP_VERSION,
        "trained_at_utc": trained_at.isoformat(timespec="seconds"),
        "model": final_model,
        "model_name": best_name,
        "model_type": "ml",
        "selection_method": "Lowest root mean squared error on the chronological validation split among ML candidates.",
        "baseline_val_rmse": baseline_val_rmse,
        "baseline_beats_best_ml_on_validation": bool(baseline_val_rmse <= _safe_float(val_metrics[best_name].get("rmse"), float("inf"))),
        "feature_names": feature_names,
        "city_list": city_list,
        "default_city": city_list[0] if city_list else "Indore",
        "defaults": defaults,
        "target": TARGET_COLUMN,
        "target_description": (
            "CPCB-style AQI calculated from trailing 24-hour averages of PM2.5, PM10, NO2 and SO2, "
            "and trailing 8-hour averages of CO and O3 (CO converted to mg/m³); maximum sub-index "
            "with at least 3 pollutants available."
        ),
        "target_units": "AQI index (0-500)",
        "n_samples": int(len(enriched)),
        "n_raw_rows": int(len(data)),
        "n_cities": int(len(city_list)),
        "data_start": pd.Timestamp(data["timestamp"].min()).isoformat(),
        "data_end": pd.Timestamp(data["timestamp"].max()).isoformat(),
        "train_end": split_info["train_end"].isoformat(),
        "validation_end": split_info["validation_end"].isoformat(),
        "test_end": split_info["test_end"].isoformat(),
        "split_info": {
            key: (value.isoformat() if isinstance(value, pd.Timestamp) else value)
            for key, value in split_info.items()
        },
        "split_method": (
            "Chronological 70/15/15 split by timestamp (no shuffling); all cities at the same "
            "timestamp stay in one split. Lags use only past values. Test set is untouched until "
            "final evaluation."
        ),
        "walk_forward": {
            "method": f"{WALK_FORWARD_SPLITS}-fold expanding-window walk-forward validation grouped by timestamp on the training split.",
            "folds": len(splits),
        },
        "model_results": model_results,
        "models": model_results,
        "metrics": test_metrics[best_name],
        "validation_metrics": val_metrics[best_name],
        "test_metrics": test_metrics[best_name],
        "baseline_test_metrics": baseline_test_metrics,
        "feature_importance_raw": feature_importance,
        "horizon_rmse": horizon_rmse,
        "horizon_mae": horizon_mae,
        "baseline_horizon_rmse": baseline_rmse,
        "horizon_counts": backtest.get("horizon_counts", []),
        "backtest": backtest,
        "max_horizon": max_horizon,
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "limitations": [
            "Input air-quality fields come from Open-Meteo's CAMS-based model/reanalysis service, not official CPCB monitoring stations.",
            "Calculated AQI follows CPCB sub-index breakpoints and averaging windows but is not an official CPCB/SPCB AQI bulletin.",
            "Forecasts are recursive: after the first step, predictions feed into later lags, so errors accumulate and uncertainty widens with lead time.",
            "Forecast weather is used as an exogenous input; an unexpected change in weather or emissions can make actual AQI differ from the forecast.",
            "The model is trained on the preset Indian cities. Unseen cities use the cross-city model without a city-specific intercept and are less certain.",
            "The 7-day outlook is lower confidence than the 24- and 48-hour forecasts and should not be treated as a regulatory or medical warning.",
        ],
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path, compress=3)
    logger.info("Model artifact saved: %s", model_path)

    metrics_payload = _json_safe({key: value for key, value in artifact.items() if key != "model"})
    metrics_payload["training_seconds"] = round(time.time() - started_at, 2)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2, ensure_ascii=False)
    logger.info("Metrics saved: %s", metrics_path)

    try:
        write_model_card(artifact, metrics_payload)
    except Exception as exc:  # noqa: BLE001 - model card is non-critical
        logger.warning("Could not write model card: %s", exc)

    return artifact


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy/pandas values into JSON-serializable types."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.ndarray,)):
        return _json_safe(value.tolist())
    return value


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
        if not np.isfinite(number):
            return "n/a"
        return f"{number:.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def write_model_card(artifact: dict[str, Any], metrics_payload: dict[str, Any]) -> Path:
    """Write a concise Markdown model card for documentation/viva use."""
    artifacts_dir = PROCESSED_DIR.parent.parent / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    path = artifacts_dir / "model_card.md"

    lines: list[str] = []
    lines.append("# Bharat AI - Model Card\n")
    lines.append(f"- **Generated:** {artifact['trained_at_utc']}")
    lines.append(f"- **Selected model:** {artifact['model_name']}")
    lines.append(f"- **Target:** {artifact['target_description']}")
    lines.append(f"- **Rows used:** {artifact['n_samples']:,} hourly feature rows from {artifact['n_cities']} Indian cities")
    lines.append(f"- **Raw observed data range:** {artifact['data_start']} to {artifact['data_end']}\n")

    lines.append("## Chronological splits\n")
    lines.append(f"- Train ends: {artifact['train_end']}")
    lines.append(f"- Validation ends: {artifact['validation_end']}")
    lines.append(f"- Test ends: {artifact['test_end']}")
    lines.append(f"- {artifact['split_method']}\n")

    lines.append("## Model comparison\n")
    lines.append("| Model | Walk-forward RMSE | Validation RMSE | Validation MAE | Test RMSE | Test MAE | Test R² | Test MAPE (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in artifact["model_results"]:
        marker = " **(selected)**" if row.get("selected") else ""
        lines.append(
            f"| {row['model']}{marker} | {_fmt(row.get('cv_rmse'))} | {_fmt(row.get('val_rmse'))} | "
            f"{_fmt(row.get('val_mae'))} | {_fmt(row.get('test_rmse'))} | {_fmt(row.get('test_mae'))} | "
            f"{_fmt(row.get('test_r2'), 4)} | {_fmt(row.get('test_mape'))} |"
        )
    lines.append("")
    lines.append("Walk-forward and validation metrics are one-step-ahead predictions. The test columns come from models refit on train+validation and evaluated once on the untouched final 15% of timestamps. MAPE is reported only when every actual AQI is greater than zero.\n")

    multi_step = (artifact.get("backtest") or {}).get("multi_step") or {}
    if multi_step:
        lines.append("## Multi-step backtest\n")
        lines.append("Recursive forecasts from daily origins over the validation+test period, compared with a persistence baseline (origin AQI held constant):\n")
        lines.append("| Lead time | Model RMSE | Model MAE | Persistence RMSE | RMSE skill vs persistence | Samples |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for key in sorted(multi_step, key=int):
            item = multi_step[key]
            skill = item.get("rmse_skill_vs_persistence")
            lines.append(
                f"| {item['horizon_hours']} h | {_fmt(item['model_rmse'])} | {_fmt(item['model_mae'])} | "
                f"{_fmt(item['baseline_rmse'])} | {('n/a' if skill is None else f'{skill * 100:.1f}%')} | {item['samples']} |"
            )
        lines.append("")

    lines.append("## Top feature signals\n")
    for item in artifact.get("feature_importance_raw", [])[:10]:
        lines.append(f"- {item['label']} ({item['importance'] * 100:.1f}%)")
    lines.append("")

    lines.append("## Limitations\n")
    for limitation in artifact.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def load_or_collect_data(download: bool) -> pd.DataFrame:
    if download or not TRAINING_PROCESSED_PATH.exists():
        return collect_training_data()
    logger.info("Using existing processed dataset: %s", TRAINING_PROCESSED_PATH)
    return load_training_data()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the Bharat AI forecasting model.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download 92 days of fresh hourly data for preset cities before training.",
    )
    parser.add_argument(
        "--cities",
        default="",
        help="Optional comma-separated city names to download (requires --download).",
    )
    parser.add_argument(
        "--no-backtest",
        action="store_true",
        help="Skip horizon-level recursive backtesting (faster, but uncertainty bands use a fallback).",
    )
    parser.add_argument("--max-horizon", type=int, default=168, help="Backtest horizon in hours (default 168).")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        if args.download or not TRAINING_PROCESSED_PATH.exists():
            cities = [name.strip() for name in args.cities.split(",") if name.strip()] or None
            raw = collect_training_data(city_names=cities)
        else:
            raw = load_training_data()
        artifact = train_pipeline(
            raw,
            max_horizon=max(24, min(168, args.max_horizon)),
            run_backtest=not args.no_backtest,
        )
    except (DataSourceError, FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("Training failed: %s", exc)
        return 1

    print("\n" + "=" * 82)
    print("BHARAT AI - TRAINING COMPLETE")
    print("=" * 82)
    print(f"Selected model : {artifact['model_name']}")
    print(f"Training rows  : {artifact['n_samples']:,} across {artifact['n_cities']} cities")
    print(f"Data range     : {artifact['data_start'][:16]} -> {artifact['data_end'][:16]}")
    print(f"Artifact       : {MODEL_PATH}")
    print(f"Metrics JSON   : {METRICS_PATH}")
    print("\nModel comparison (one-step-ahead metrics):")
    header = f"{'Model':<30}{'WF RMSE':>9}{'Val RMSE':>10}{'Val MAE':>9}{'Test RMSE':>11}{'Test MAE':>10}{'Test R2':>9}{'Test MAPE':>10}"
    print(header)
    print("-" * len(header))
    for row in artifact["model_results"]:
        name = row["model"] + (" *" if row.get("selected") else "")
        print(
            f"{name:<30}{_fmt(row.get('cv_rmse')):>9}{_fmt(row.get('val_rmse')):>10}"
            f"{_fmt(row.get('val_mae')):>9}{_fmt(row.get('test_rmse')):>11}{_fmt(row.get('test_mae')):>10}"
            f"{_fmt(row.get('test_r2'), 4):>9}{_fmt(row.get('test_mape')):>10}"
        )
    print("\n* Selected on validation RMSE. WF = expanding-window walk-forward on training split.")
    multi_step = (artifact.get("backtest") or {}).get("multi_step") or {}
    if multi_step:
        print("\nMulti-step backtest (recursive vs persistence baseline):")
        for key in sorted(multi_step, key=int):
            item = multi_step[key]
            skill = item.get("rmse_skill_vs_persistence")
            print(
                f"  {item['horizon_hours']:>3}h | model RMSE {item['model_rmse']:6.2f} | "
                f"persistence RMSE {item['baseline_rmse']:6.2f} | "
                f"skill {('n/a' if skill is None else f'{skill * 100:+.1f}%')} | samples {item['samples']}"
            )
    print("\nNext step: .\\.venv\\Scripts\\streamlit.exe run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
