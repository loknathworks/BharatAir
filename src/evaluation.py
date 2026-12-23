"""Chronological evaluation helpers for Bharat AI."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config.settings import TRAIN_FRACTION, VAL_FRACTION


def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float | None]:
    """Compute MAE, RMSE, R², and (only when meaningful) MAPE in percent."""
    actual = np.asarray(list(y_true), dtype=float)
    predicted = np.asarray(list(y_pred), dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[mask], predicted[mask]

    if actual.size == 0:
        return {"mae": None, "rmse": None, "r2": None, "mape": None, "n": 0}

    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2 = float(r2_score(actual, predicted)) if actual.size >= 2 and np.var(actual) > 0 else None

    # MAPE is undefined/unstable when actual values include zero. AQI is
    # strictly positive in practice, so report it only when all actuals > 0.
    mape: float | None = None
    if np.all(actual > 0):
        mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100.0)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "n": int(actual.size),
    }


def chronological_split(
    data: pd.DataFrame,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split a multi-city frame into train/validation/test by timestamp.

    All rows at a given timestamp stay in the same split, and splits are
    strictly chronological: train < validation < test. No shuffling is used.
    """
    if data is None or data.empty:
        raise ValueError("Cannot split an empty dataset.")
    if "timestamp" not in data.columns:
        raise ValueError("Chronological splitting requires a 'timestamp' column.")
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 - train_fraction):
        raise ValueError("train_fraction and val_fraction must leave a non-empty test set.")

    frame = data.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    unique_times = np.sort(frame["timestamp"].unique())
    n_times = len(unique_times)

    train_count = max(1, int(np.floor(n_times * train_fraction)))
    val_count = max(1, int(np.floor(n_times * val_fraction)))
    test_count = n_times - train_count - val_count
    if test_count < 1:
        raise ValueError("Dataset is too short for chronological train/validation/test splits.")

    # With very short samples, borrow one timestamp from training if needed.
    train_cut = unique_times[train_count - 1]
    val_cut = unique_times[min(n_times - 1, train_count + val_count - 1)]

    train = frame[frame["timestamp"] <= train_cut].reset_index(drop=True)
    validation = frame[(frame["timestamp"] > train_cut) & (frame["timestamp"] <= val_cut)].reset_index(drop=True)
    test = frame[frame["timestamp"] > val_cut].reset_index(drop=True)

    info = {
        "train_start": pd.Timestamp(train["timestamp"].min()),
        "train_end": pd.Timestamp(train["timestamp"].max()),
        "validation_start": pd.Timestamp(validation["timestamp"].min()),
        "validation_end": pd.Timestamp(validation["timestamp"].max()),
        "test_start": pd.Timestamp(test["timestamp"].min()),
        "test_end": pd.Timestamp(test["timestamp"].max()),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
    }
    return train, validation, test, info


def walk_forward_splits(
    timestamps: Iterable[Any],
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window walk-forward splits grouped by timestamp.

    The training window always contains earlier timestamps than the validation
    window, and every city at a timestamp stays on the same side of the split.
    """
    ts = pd.Series(pd.to_datetime(list(timestamps)))
    if ts.empty:
        return []
    unique_times = np.sort(ts.unique())
    if len(unique_times) < n_splits + 1:
        return []

    blocks = np.array_split(unique_times, n_splits + 1)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(1, n_splits + 1):
        train_times = np.concatenate(blocks[:index])
        validation_times = blocks[index]
        train_mask = ts.isin(train_times).to_numpy()
        validation_mask = ts.isin(validation_times).to_numpy()
        splits.append((np.where(train_mask)[0], np.where(validation_mask)[0]))
    return splits


def model_comparison_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert model result dictionaries into a display-ready comparison table."""
    if not results:
        return pd.DataFrame(columns=["model", "mae", "rmse", "r2", "mape"])
    rows = []
    for result in results:
        row = {"model": result.get("model", "Unknown")}
        for metric in ("mae", "rmse", "r2", "mape"):
            value = result.get(metric)
            row[metric] = round(float(value), 3) if value is not None and np.isfinite(value) else None
        for extra in ("cv_rmse", "train_seconds", "selected"):
            if extra in result:
                row[extra] = result[extra]
        rows.append(row)
    return pd.DataFrame(rows)
