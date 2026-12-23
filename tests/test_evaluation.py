"""Tests for metrics, chronological splits, walk-forward splits and tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    chronological_split,
    model_comparison_table,
    regression_metrics,
    walk_forward_splits,
)


# ---------------------------------------------------------------------------
# regression_metrics
# ---------------------------------------------------------------------------
def test_regression_metrics_on_known_values() -> None:
    metrics = regression_metrics([100.0, 200.0, 300.0], [110.0, 190.0, 300.0])
    assert metrics["n"] == 3
    assert metrics["mae"] == pytest.approx((10 + 10 + 0) / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt((100 + 100 + 0) / 3))
    assert metrics["mape"] == pytest.approx(((10 / 100) + (10 / 200) + 0) / 3 * 100)
    # R² = 1 - SSE / SST; SST around mean 200 = 10000 + 0 + 10000 = 20000, SSE = 200.
    assert metrics["r2"] == pytest.approx(1 - 200 / 20000)


def test_regression_metrics_perfect_predictions() -> None:
    metrics = regression_metrics([50.0, 75.0, 125.0], [50.0, 75.0, 125.0])
    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["r2"] == pytest.approx(1.0)
    assert metrics["mape"] == 0.0


def test_regression_metrics_handles_nan_and_degenerate_cases() -> None:
    metrics = regression_metrics([100.0, np.nan, 200.0], [110.0, 500.0, 200.0])
    assert metrics["n"] == 2
    assert metrics["mae"] == pytest.approx(5.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt((100 + 0) / 2))
    # Two distinct actuals still have variance, so R² is defined:
    # mean = 150, SST = 5000, SSE = 100 -> R² = 0.98.
    assert metrics["r2"] == pytest.approx(0.98)


def test_regression_metrics_mape_only_when_actuals_are_positive() -> None:
    with_zero = regression_metrics([0.0, 100.0, 200.0], [10.0, 110.0, 190.0])
    assert with_zero["mape"] is None
    assert with_zero["mae"] is not None

    with_negative = regression_metrics([-5.0, 100.0], [-4.0, 110.0])
    assert with_negative["mape"] is None

    positive = regression_metrics([80.0, 120.0], [88.0, 120.0])
    assert positive["mape"] == pytest.approx(((8 / 80) + 0) / 2 * 100)


def test_regression_metrics_r2_is_none_for_single_or_constant_actuals() -> None:
    single = regression_metrics([100.0], [90.0])
    assert single["r2"] is None
    assert single["mae"] == pytest.approx(10.0)

    constant = regression_metrics([100.0, 100.0, 100.0], [90.0, 110.0, 100.0])
    assert constant["r2"] is None
    assert constant["rmse"] is not None


def test_regression_metrics_empty_input() -> None:
    metrics = regression_metrics([], [])
    assert metrics == {"mae": None, "rmse": None, "r2": None, "mape": None, "n": 0}
    all_nan = regression_metrics([np.nan], [1.0])
    assert all_nan["n"] == 0


# ---------------------------------------------------------------------------
# chronological_split
# ---------------------------------------------------------------------------
def make_multi_city_frame(n_times: int = 20, cities: tuple[str, ...] = ("Delhi", "Indore")) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=n_times, freq="h")
    rows = []
    for city in cities:
        for ts in timestamps:
            rows.append({"timestamp": ts, "city": city, "aqi_cpcb": 100.0})
    return pd.DataFrame(rows)


def test_chronological_split_is_ordered_grouped_and_order_independent() -> None:
    frame = make_multi_city_frame(n_times=20)
    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)

    train, validation, test, info = chronological_split(frame, 0.70, 0.15)
    s_train, s_validation, s_test, _ = chronological_split(shuffled, 0.70, 0.15)

    # 20 unique timestamps -> 14 train, 3 validation, 3 test; 2 cities each.
    assert len(train) == 28 and len(validation) == 6 and len(test) == 6
    assert info["train_rows"] == 28 and info["validation_rows"] == 6 and info["test_rows"] == 6
    assert sum(info[key] for key in ("train_rows", "validation_rows", "test_rows")) == len(frame)

    # Strictly chronological, no overlap.
    assert train["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < test["timestamp"].min()
    assert info["train_end"] < info["validation_start"]
    assert info["validation_end"] < info["test_start"]

    # Every city at a given timestamp stays in the same split.
    for part in (train, validation, test):
        per_time = part.groupby("timestamp")["city"].nunique()
        assert (per_time == 2).all()

    # Shuffling the input does not change split membership.
    assert set(train["timestamp"]) == set(s_train["timestamp"])
    assert set(validation["timestamp"]) == set(s_validation["timestamp"])
    assert set(test["timestamp"]) == set(s_test["timestamp"])


def test_chronological_split_keeps_duplicate_rows_together() -> None:
    frame = make_multi_city_frame(n_times=6, cities=("Delhi",))
    duplicated = pd.concat([frame.iloc[[0]], frame], ignore_index=True)  # duplicate earliest timestamp
    train, validation, test, info = chronological_split(duplicated, 0.7, 0.15)
    # The duplicated earliest timestamp must not be split across train/test.
    earliest = frame["timestamp"].min()
    assert (train["timestamp"] == earliest).sum() == 2
    assert (validation["timestamp"] == earliest).sum() == 0
    assert (test["timestamp"] == earliest).sum() == 0
    assert len(train) + len(validation) + len(test) == len(duplicated)


def test_chronological_split_validates_inputs() -> None:
    with pytest.raises(ValueError):
        chronological_split(pd.DataFrame())
    # Two timestamps cannot fill train + validation + test.
    too_short = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=2, freq="h"), "aqi": 1.0})
    with pytest.raises(ValueError):
        chronological_split(too_short)
    frame = make_multi_city_frame(n_times=20)
    with pytest.raises(ValueError):
        chronological_split(frame, 0.9, 0.2)
    with pytest.raises(ValueError):
        chronological_split(frame, 0.0, 0.15)
    with pytest.raises(ValueError):
        chronological_split(frame, 0.70, 0.30)


# ---------------------------------------------------------------------------
# walk_forward_splits
# ---------------------------------------------------------------------------
def test_walk_forward_splits_expand_and_respect_time_order() -> None:
    n_times = 12
    cities = ("Delhi", "Indore")
    frame = make_multi_city_frame(n_times=n_times, cities=cities)
    splits = walk_forward_splits(frame["timestamp"], n_splits=3)

    assert len(splits) == 3
    timestamps = frame["timestamp"].to_numpy()
    previous_train_size = 0
    for train_idx, validation_idx in splits:
        assert len(train_idx) > previous_train_size  # expanding window
        previous_train_size = len(train_idx)

        train_times = set(timestamps[train_idx])
        validation_times = set(timestamps[validation_idx])
        # Strictly earlier training timestamps, no overlap.
        assert train_times.isdisjoint(validation_times)
        assert max(train_times) < min(validation_times)

        # Every city at a timestamp stays on the same side of the split.
        for ts in validation_times:
            assert (timestamps[validation_idx] == ts).sum() == len(cities)
        for ts in train_times:
            assert (timestamps[train_idx] == ts).sum() == len(cities)

    # With 12 timestamps split into 4 blocks of 3: train sizes are 6, 12, 18 rows.
    assert [len(train_idx) for train_idx, _ in splits] == [6, 12, 18]
    assert [len(validation_idx) for _, validation_idx in splits] == [6, 6, 6]


def test_walk_forward_splits_handles_short_or_empty_input() -> None:
    assert walk_forward_splits([], n_splits=3) == []
    # 3 unique timestamps cannot make n_splits + 1 = 4 non-empty blocks.
    assert walk_forward_splits(pd.date_range("2026-01-01", periods=3, freq="h"), n_splits=3) == []
    splits = walk_forward_splits(pd.date_range("2026-01-01", periods=4, freq="h"), n_splits=3)
    assert len(splits) == 3


# ---------------------------------------------------------------------------
# model_comparison_table
# ---------------------------------------------------------------------------
def test_model_comparison_table_formats_rows() -> None:
    results = [
        {"model": "Persistence", "mae": 5.38849, "rmse": 8.49894, "r2": 0.99066, "mape": 4.69488, "val_rmse": 9.53},
        {"model": "Random Forest", "mae": 2.2452, "rmse": 4.2209, "r2": 0.99769, "mape": 1.82459, "cv_rmse": 5.7512, "selected": True},
        {"model": "Broken", "mae": None, "rmse": float("nan"), "r2": None, "mape": None},
    ]
    table = model_comparison_table(results)
    assert table["model"].tolist() == ["Persistence", "Random Forest", "Broken"]
    assert table.loc[0, "mae"] == pytest.approx(5.388)
    assert table.loc[1, "rmse"] == pytest.approx(4.221)
    assert bool(table.loc[1, "selected"]) is True
    assert table.loc[2, "mae"] is None or pd.isna(table.loc[2, "mae"])
    assert table.loc[2, "rmse"] is None or pd.isna(table.loc[2, "rmse"])


def test_model_comparison_table_empty() -> None:
    table = model_comparison_table([])
    assert table.empty
    for column in ("model", "mae", "rmse", "r2", "mape"):
        assert column in table.columns
