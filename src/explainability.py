"""Model explainability helpers: feature importance and plain-language drivers."""

from __future__ import annotations

import importlib.util
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.feature_engineering import city_feature_name, city_slug
from src.preprocessing import POLLUTANT_LABELS

CALENDAR_LABELS = {
    "hour": "Hour of day",
    "dayofweek": "Day of week",
    "month": "Month",
    "is_weekend": "Weekend indicator",
    "hour_sin": "Time-of-day cycle (sin)",
    "hour_cos": "Time-of-day cycle (cos)",
    "dow_sin": "Day-of-week cycle (sin)",
    "dow_cos": "Day-of-week cycle (cos)",
    "doy_sin": "Seasonal cycle (sin)",
    "doy_cos": "Seasonal cycle (cos)",
    "temperature_2m": "Temperature",
    "relative_humidity_2m": "Relative humidity",
    "wind_speed_10m": "Wind speed",
}

ROLLING_STAT_LABELS = {
    "mean": "average",
    "std": "variability",
    "min": "minimum",
    "max": "maximum",
}


def display_feature_name(feature: str) -> str:
    """Turn an internal feature name into a readable label."""
    if feature in CALENDAR_LABELS:
        return CALENDAR_LABELS[feature]
    if feature.startswith("city_"):
        slug = feature.removeprefix("city_")
        return "City: " + slug.replace("_", " ").title()
    match = re.fullmatch(r"aqi_lag_(\d+)", feature)
    if match:
        hours = match.group(1)
        return f"AQI {hours}h ago"
    match = re.fullmatch(r"aqi_roll_(\d+)_(mean|std|min|max)", feature)
    if match:
        window, stat = match.groups()
        return f"{window}h AQI {ROLLING_STAT_LABELS[stat]}"
    match = re.fullmatch(r"aqi_diff_(\d+)_(\d+)", feature)
    if match:
        first, second = match.groups()
        return f"AQI change ({first}h vs {second}h)"
    return feature.replace("_", " ").title()


def _native_importance(model: Any, feature_names: list[str]) -> pd.Series | None:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return None
    values = np.asarray(importances, dtype=float)
    if values.shape[0] != len(feature_names):
        return None
    values = np.where(np.isfinite(values) & (values > 0), values, 0.0)
    total = float(values.sum())
    if total <= 0:
        return None
    return pd.Series(values / total, index=feature_names)


def _permutation_importance(
    model: Any,
    X_sample: pd.DataFrame,
    y_sample: pd.Series | np.ndarray,
    random_state: int = 42,
) -> pd.Series | None:
    if X_sample is None or len(X_sample) < 5:
        return None
    try:
        result = permutation_importance(
            model,
            X_sample,
            y_sample,
            scoring="neg_root_mean_squared_error",
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
    except Exception:  # noqa: BLE001
        return None
    values = np.clip(np.asarray(result.importances_mean, dtype=float), 0.0, None)
    total = float(values.sum())
    if total <= 0:
        return None
    return pd.Series(values / total, index=list(X_sample.columns))


def compute_feature_importance(
    model: Any,
    feature_names: list[str],
    X_sample: pd.DataFrame | None = None,
    y_sample: pd.Series | np.ndarray | None = None,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Return normalized feature importances as a JSON-serializable list."""
    importance = _native_importance(model, feature_names)
    if importance is None and X_sample is not None and y_sample is not None:
        importance = _permutation_importance(model, X_sample, y_sample, random_state)
    if importance is None:
        return []

    rows = [
        {
            "feature": feature,
            "label": display_feature_name(feature),
            "importance": float(value),
        }
        for feature, value in importance.sort_values(ascending=False).items()
    ]
    return rows


def feature_importance_frame(
    artifact: dict[str, Any],
    top_n: int | None = None,
) -> pd.DataFrame:
    """Load precomputed importance from an artifact, falling back to the model."""
    records = artifact.get("feature_importance_raw")
    if not records:
        records = compute_feature_importance(
            artifact["model"],
            list(artifact.get("feature_names", [])),
        )
    frame = pd.DataFrame(records or [])
    if frame.empty:
        return pd.DataFrame(columns=["feature", "label", "importance", "importance_pct", "rank"])
    frame = frame.sort_values("importance", ascending=False).reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    frame["importance_pct"] = frame["importance"] * 100.0
    if top_n is not None:
        frame = frame.head(top_n)
    return frame


def shap_is_available() -> bool:
    return importlib.util.find_spec("shap") is not None


def try_shap_summary(
    artifact: dict[str, Any],
    X_sample: pd.DataFrame,
    max_samples: int = 120,
) -> tuple[pd.DataFrame | None, str]:
    """Optionally compute SHAP values when the optional ``shap`` package exists.

    Returns ``(summary_frame, message)``. The app uses the built-in native
    feature importance when SHAP is not installed, so SHAP is never required
    for the core application to run.
    """
    if not shap_is_available():
        return None, "SHAP is not installed in this environment; native model feature importance is shown instead."
    try:
        import shap  # type: ignore

        sample = X_sample.head(max_samples)
        explainer = shap.TreeExplainer(artifact["model"])
        values = explainer.shap_values(sample)
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[0]
        mean_abs = np.abs(values).mean(axis=0)
        frame = pd.DataFrame(
            {
                "feature": list(sample.columns),
                "label": [display_feature_name(c) for c in sample.columns],
                "mean_abs_shap": mean_abs,
            }
        ).sort_values("mean_abs_shap", ascending=False)
        return frame.reset_index(drop=True), "SHAP values computed with TreeExplainer."
    except Exception as exc:  # noqa: BLE001
        return None, f"SHAP could not explain this model ({type(exc).__name__}); native feature importance is shown instead."


def explain_feature_drivers(importance: pd.DataFrame, top_n: int = 4) -> str:
    """Plain-language description of what the model relies on most."""
    if importance is None or importance.empty:
        return "Feature importance is not available for this model."

    top = importance.head(top_n)
    names = [str(label) for label in top["label"].tolist()]
    if len(names) == 1:
        joined = names[0]
    else:
        joined = ", ".join(names[:-1]) + f" and {names[-1]}"

    return (
        f"The model's strongest signals are {joined}. These are recent AQI history, "
        "weather, calendar cycles, and city identity features. They do not include "
        "future pollutant readings, which keeps the forecast honest about what is "
        "known at prediction time."
    )


def explain_current_drivers(observation: dict[str, Any]) -> dict[str, Any]:
    """Explain which pollutant dominates the latest calculated AQI."""
    row = observation or {}
    dominant = row.get("dominant_pollutant")
    if not dominant or dominant not in POLLUTANT_LABELS:
        return {
            "available": False,
            "dominant": None,
            "label": None,
            "text": "The dominant pollutant could not be determined from the latest readings.",
            "contributors": [],
        }

    sub_indices: list[tuple[str, float]] = []
    for pollutant in POLLUTANT_LABELS:
        value = row.get(f"sub_{pollutant}")
        if value is not None and np.isfinite(value):
            sub_indices.append((pollutant, float(value)))
    sub_indices.sort(key=lambda item: item[1], reverse=True)

    label = POLLUTANT_LABELS[dominant]
    dominant_value = row.get(f"sub_{dominant}")
    contributor_text = ""
    if len(sub_indices) > 1:
        second_pollutant, second_value = sub_indices[1]
        contributor_text = (
            f" {POLLUTANT_LABELS[second_pollutant]} is the next-largest contributor "
            f"(sub-index {second_value:.0f})."
        )

    if dominant_value is not None and np.isfinite(dominant_value):
        text = (
            f"{label} is the dominant contributor to the latest calculated AQI, "
            f"with a sub-index of {float(dominant_value):.0f}.{contributor_text}"
        )
    else:
        text = f"{label} is the dominant contributor to the latest calculated AQI.{contributor_text}"

    return {
        "available": True,
        "dominant": dominant,
        "label": label,
        "text": text,
        "contributors": [
            {
                "pollutant": pollutant,
                "label": POLLUTANT_LABELS[pollutant],
                "sub_index": round(value, 1),
            }
            for pollutant, value in sub_indices
        ],
    }
