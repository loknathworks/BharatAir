"""Page 6 — Model Insights: real metrics, baseline, backtests, explainability and limits."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import TRAINING_PROCESSED_PATH
from src.explainability import (
    explain_feature_drivers,
    feature_importance_frame,
    shap_is_available,
    try_shap_summary,
)
from utils.helpers import (
    artifact_version,
    esc,
    fmt_num,
    fmt_time,
    hero,
    load_artifact_cached,
    section,
    show_data_error,
    stat_grid,
)
from utils.theme import configure_page, render_footer, render_sidebar_note
from utils.visualization import (
    feature_importance_chart,
    horizon_rmse_chart,
    model_comparison_chart,
    shap_chart,
    show_chart,
)

configure_page("Model Insights", "🧠")
render_sidebar_note(
    "<strong>Page:</strong> Model Insights<br>"
    "Every number on this page is read from the saved model artifact produced by the training pipeline, "
    "not typed in by hand."
)

# ---------------------------------------------------------------------------
# Load artifact
# ---------------------------------------------------------------------------
artifact: dict | None = None
artifact_error: Exception | None = None
try:
    with st.spinner("Loading the saved model artifact…"):
        artifact = load_artifact_cached(artifact_version())
except Exception as exc:  # noqa: BLE001
    artifact_error = exc

if artifact_error is not None or artifact is None:
    hero(
        "Model insights · Evidence, not claims",
        'How the <span class="ag-accent">forecast model</span> performs',
        "The model artifact could not be loaded, so no metrics can be shown yet. Nothing is filled in with placeholders.",
    )
    if artifact_error is not None:
        show_data_error(artifact_error)
    render_footer()
    st.stop()

test = artifact.get("test_metrics") or {}
validation = artifact.get("validation_metrics") or {}
baseline_test = artifact.get("baseline_test_metrics") or {}
model_results = artifact.get("model_results") or artifact.get("models") or []
n_features = len(artifact.get("feature_names") or [])
trained_at = artifact.get("trained_at_utc")

hero(
    "Model insights · Evidence, not claims",
    'Inside the <span class="ag-accent">forecast model</span>',
    "Real evaluation numbers from the saved training run: chronological holdout test metrics, a persistence baseline, "
    "expanding-window walk-forward validation, multi-step backtest error by lead time, and what the model relies on. "
    "No accuracy is claimed beyond what these results show.",
    chips=[
        ("Model", str(artifact.get("model_name", "—"))),
        ("Test RMSE", f"{fmt_num(test.get('rmse'), 2)} AQI pts"),
        ("Test R²", fmt_num(test.get("r2"), 4)),
        ("Features", str(n_features)),
        ("Training rows", fmt_num(artifact.get("n_samples"), 0)),
        ("Cities", str(artifact.get("n_cities", "—"))),
    ],
)

# ---------------------------------------------------------------------------
# Headline metrics
# ---------------------------------------------------------------------------
test_rmse = test.get("rmse")
baseline_rmse = baseline_test.get("rmse")
skill = None
if test_rmse is not None and baseline_rmse not in (None, 0):
    skill = 1.0 - float(test_rmse) / float(baseline_rmse)

section(
    "One-hour-ahead performance",
    "Metrics on the untouched chronological test split",
    "The model predicts the calculated CPCB-style AQI one hour ahead. Train, validation and test splits are chronological "
    "(70% / 15% / 15%) with no shuffling, and all cities at the same timestamp stay in one split.",
)

stat_grid(
    [
        {
            "label": "Test RMSE",
            "value": fmt_num(test.get("rmse"), 2),
            "unit": "AQI pts",
            "note": f"{fmt_num(test.get('n'), 0)} test rows · validation {fmt_num(validation.get('rmse'), 2)}",
            "color": "#34d8a4",
        },
        {
            "label": "Test MAE",
            "value": fmt_num(test.get("mae"), 2),
            "unit": "AQI pts",
            "note": f"Mean absolute error · validation {fmt_num(validation.get('mae'), 2)}",
            "color": "#67e8f9",
        },
        {
            "label": "Test R²",
            "value": fmt_num(test.get("r2"), 4),
            "note": "Explained variance on the one-step holdout test",
            "color": "#fbbf24",
        },
        {
            "label": "Test MAPE",
            "value": fmt_num(test.get("mape"), 2),
            "unit": "%",
            "note": "Shown because test AQI values are well above zero",
            "color": "#a78bfa",
        },
    ]
)

stat_grid(
    [
        {
            "label": "Persistence baseline test RMSE",
            "value": fmt_num(baseline_test.get("rmse"), 2),
            "unit": "AQI pts",
            "note": f"Baseline MAE {fmt_num(baseline_test.get('mae'), 2)} · predicts the last observed AQI",
            "color": "#94aead",
        },
        {
            "label": "RMSE skill vs baseline (test)",
            "value": ("—" if skill is None else f"{skill * 100:+.1f}"),
            "unit": "%" if skill is not None else "",
            "note": "1 − model RMSE / persistence RMSE · positive is better",
            "color": "#34d8a4" if (skill or 0) > 0 else "#f87171",
        },
        {
            "label": "Walk-forward CV RMSE",
            "value": fmt_num((artifact.get("model_results") or [{}])[0].get("cv_rmse") if model_results else None, 2),
            "unit": "AQI pts",
            "note": "3-fold expanding-window validation on the training split",
            "color": "#67e8f9",
        },
        {
            "label": "Selected on",
            "value": "Validation RMSE",
            "note": str(artifact.get("selection_method", "Lowest validation RMSE among candidates.")),
            "color": "#fbbf24",
        },
    ]
)
st.caption(
    "R² is very high because AQI is strongly persistent from one hour to the next. The multi-step backtest further down is "
    "a more honest guide to how quickly forecast skill decays over 24–168 hours."
)

# ---------------------------------------------------------------------------
# Candidate comparison + baseline
# ---------------------------------------------------------------------------
section(
    "Candidate models and baseline",
    "What was compared, and why this model was selected",
    "Random Forest, Gradient Boosting and XGBoost were trained on the training split, compared with a persistence "
    "baseline, and ranked by validation RMSE. The winner was refit on train + validation and evaluated once on the test split.",
)

comparison_rows = []
for item in model_results:
    cv = item.get("cv") or {}
    val = item.get("val") or {}
    tst = item.get("test") or {}
    comparison_rows.append(
        {
            "Model": item.get("model", "—"),
            "Type": "Baseline" if item.get("type") == "baseline" else "ML model",
            "Walk-forward CV RMSE": cv.get("rmse"),
            "Validation RMSE": val.get("rmse"),
            "Validation MAE": val.get("mae"),
            "Test RMSE": tst.get("rmse"),
            "Test MAE": tst.get("mae"),
            "Test R²": tst.get("r2"),
            "Test MAPE (%)": tst.get("mape"),
            "Selected": "★ Yes" if item.get("selected") else "",
        }
    )
if comparison_rows:
    show_chart(model_comparison_chart(model_results), key="model_comparison")
    st.dataframe(
        pd.DataFrame(comparison_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Walk-forward CV RMSE": st.column_config.NumberColumn(format="%.2f"),
            "Validation RMSE": st.column_config.NumberColumn(format="%.2f"),
            "Validation MAE": st.column_config.NumberColumn(format="%.2f"),
            "Test RMSE": st.column_config.NumberColumn(format="%.2f"),
            "Test MAE": st.column_config.NumberColumn(format="%.2f"),
            "Test R²": st.column_config.NumberColumn(format="%.4f"),
            "Test MAPE (%)": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    selected_items = [row for row in model_results if row.get("selected")]
    if selected_items and baseline_rmse not in (None, 0) and test_rmse is not None:
        chosen = selected_items[0]
        boost = float(baseline_rmse) - float(test_rmse)
        pct = boost / float(baseline_rmse) * 100.0
        st.markdown(
            f"""
            <div class="ag-card">
                <h3>Baseline comparison</h3>
                <p>
                    <strong>{esc(chosen.get('model', 'The selected model'))}</strong> reaches a one-hour-ahead test RMSE of
                    <strong>{fmt_num(test_rmse, 2)}</strong> AQI points, compared with <strong>{fmt_num(baseline_rmse, 2)}</strong>
                    for the persistence baseline (which simply predicts the last observed AQI). That is a reduction of
                    <strong>{fmt_num(boost, 2)} AQI points ({fmt_num(pct, 1)}%)</strong> in RMSE on the same untouched test rows.
                    The baseline is strong here because AQI changes slowly hour to hour, which is exactly why it is the
                    reference the ML model must beat.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption(
        "Walk-forward CV = 3-fold expanding-window validation grouped by timestamp inside the training split. "
        "Validation is used for model selection; test is used only once, after selection and refit."
    )

# ---------------------------------------------------------------------------
# Multi-step backtest
# ---------------------------------------------------------------------------
section(
    "Multi-step forecast skill",
    "Backtest RMSE by lead time (24, 48, 72 and 168 hours)",
    "Each backtest origin is a daily forecast start placed across the validation and test period. From that origin the model "
    "recursively forecasts forward; predictions are scored only against actual calculated AQI that already existed at that time. "
    "The persistence baseline predicts the origin's AQI for every lead hour.",
)

horizon_rmse = artifact.get("horizon_rmse") or []
baseline_horizon_rmse = artifact.get("baseline_horizon_rmse") or []
multi_step = (artifact.get("backtest") or {}).get("multi_step") or {}
backtest_meta = artifact.get("backtest") or {}

show_chart(
    horizon_rmse_chart(horizon_rmse, baseline_horizon_rmse, max_hours=168),
    key="insights_horizon_rmse",
)
st.caption(
    "Error rises with lead time, which is expected for recursive forecasting: after the first hour, each prediction is fed "
    "back as an input lag. The model tracks the daily cycle better than persistence at short and medium leads."
)

if multi_step:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Lead time": f"{item.get('horizon_hours')} hours",
                    "Model RMSE": item.get("model_rmse"),
                    "Model MAE": item.get("model_mae"),
                    "Persistence RMSE": item.get("baseline_rmse"),
                    "Persistence MAE": item.get("baseline_mae"),
                    "RMSE skill vs persistence": (
                        "n/a"
                        if item.get("rmse_skill_vs_persistence") is None
                        else f"{float(item['rmse_skill_vs_persistence']) * 100:+.1f}%"
                    ),
                    "Scored origins": item.get("samples"),
                }
                for _, item in sorted(multi_step.items(), key=lambda kv: int(kv[0]))
            ]
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Model RMSE": st.column_config.NumberColumn(format="%.2f"),
            "Model MAE": st.column_config.NumberColumn(format="%.2f"),
            "Persistence RMSE": st.column_config.NumberColumn(format="%.2f"),
            "Persistence MAE": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(
        f"{esc(backtest_meta.get('method', 'Recursive forecasts from daily origins over the validation+test period.'))} "
        f"Origins used: {fmt_num(backtest_meta.get('origins_used'), 0)}. The 95% forecast bands in the app are "
        "predicted AQI ± 1.96 × this horizon-specific backtest RMSE."
    )
else:
    st.info("No multi-step backtest results are stored in this artifact.")

# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------
section(
    "Explainability",
    "What the model relies on",
    "Feature importance comes from the trained tree ensemble and is stored in the artifact. It shows which inputs drive "
    "predictions; it is not a causal explanation of pollution sources.",
)

importance = feature_importance_frame(artifact)
if importance.empty:
    st.info("Feature importance is not available in this artifact.")
else:
    show_chart(feature_importance_chart(importance, top_n=15), key="insights_importance")
    st.markdown(
        f'<div class="ag-source">{esc(explain_feature_drivers(importance, top_n=4))}</div>',
        unsafe_allow_html=True,
    )
    with st.expander(f"Full feature importance table ({len(importance)} features)"):
        table = importance[["rank", "label", "feature", "importance_pct"]].rename(
            columns={
                "rank": "Rank",
                "label": "Feature",
                "feature": "Internal name",
                "importance_pct": "Importance (%)",
            }
        )
        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            column_config={"Importance (%)": st.column_config.NumberColumn(format="%.3f")},
        )
    st.caption(
        "Inputs include calendar cycles, forecast weather (temperature, humidity, wind), AQI lags (1–168 hours), shifted "
        "rolling statistics (6–168 hours), AQI differences and city indicators. Future pollutant values are never used as features."
    )

    if shap_is_available():
        st.markdown("**Optional SHAP explanation**")
        st.caption(
            "The optional `shap` package is installed. Click below to compute TreeExplainer mean |SHAP| values on a sample "
            "of up to 100 recent rows from the processed dataset. This can take a few seconds."
        )
        if st.button("Compute SHAP feature impact", key="run_shap"):
            sample_path = TRAINING_PROCESSED_PATH
            if not sample_path.exists():
                st.warning(
                    "The processed training dataset is not present in this workspace, so SHAP cannot sample it. "
                    "Run `python -m src.train_model --download` to regenerate it."
                )
            else:
                with st.spinner("Computing SHAP values on recent rows…"):
                    try:
                        processed = pd.read_csv(sample_path)
                        feature_names = list(artifact.get("feature_names") or [])
                        missing = [name for name in feature_names if name not in processed.columns]
                        if missing:
                            st.warning("The processed dataset is missing expected feature columns, so SHAP was skipped.")
                        else:
                            X_sample = processed[feature_names].tail(100).copy()
                            shap_frame, shap_message = try_shap_summary(artifact, X_sample, max_samples=100)
                            if shap_frame is None or shap_frame.empty:
                                st.info(shap_message)
                            else:
                                show_chart(shap_chart(shap_frame, top_n=15), key="insights_shap")
                                st.caption(shap_message + " SHAP values are in AQI points; larger mean |SHAP| means the feature shifts predictions more.")
                    except Exception as exc:  # noqa: BLE001
                        st.warning(f"SHAP could not be computed ({type(exc).__name__}). Native feature importance above is unaffected.")
    else:
        st.info(
            "Optional SHAP explanation: the `shap` package is not installed in this environment, so only the model's native "
            "feature importance is shown. SHAP is strictly optional — install `shap` from requirements-optional if you want "
            "it for the viva demo; the app works fully without it."
        )

# ---------------------------------------------------------------------------
# Target definition and dataset
# ---------------------------------------------------------------------------
section(
    "Target and dataset",
    "What exactly is being predicted",
    "Keeping the target explicit avoids the most common confusion in air-quality projects: pollutant readings, calculated AQI and forecast AQI are different things.",
)
split = artifact.get("split_info") or {}
target_col, info_col = st.columns([1.2, 1.0], gap="large")
with target_col:
    st.markdown(
        f"""
        <div class="ag-card">
            <h3>Target: calculated CPCB-style AQI</h3>
            <p>
                {esc(artifact.get('target_description', 'CPCB-style AQI calculated from trailing pollutant averages.'))}<br><br>
                <strong>Units:</strong> {esc(artifact.get('target_units', 'AQI index (0-500)'))} ·
                <strong>column:</strong> <code>{esc(artifact.get('target', 'aqi_cpcb'))}</code><br>
                <strong>Why trailing averages:</strong> CPCB sub-indices for PM2.5, PM10, NO₂ and SO₂ use 24-hour averages,
                while CO and O₃ use 8-hour averages; CO is converted from µg/m³ to mg/m³ before the CO breakpoints apply.
                At least three pollutants must be available, and the AQI is the maximum sub-index.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with info_col:
    dataset_rows = [
        {"Item": "Model", "Value": artifact.get("model_name", "—")},
        {"Item": "Raw hourly rows (12 cities)", "Value": fmt_num(artifact.get("n_raw_rows"), 0)},
        {"Item": "Feature rows after lag/rolling setup", "Value": fmt_num(artifact.get("n_samples"), 0)},
        {"Item": "Feature columns", "Value": str(n_features)},
        {"Item": "Cities", "Value": f"{artifact.get('n_cities', '—')} preset Indian cities"},
        {"Item": "Data range (IST)", "Value": f"{fmt_time(artifact.get('data_start'), '%d %b %Y, %H:%M')} → {fmt_time(artifact.get('data_end'), '%d %b %Y, %H:%M')}"},
        {"Item": "Train / validation / test rows", "Value": f"{fmt_num(split.get('train_rows'), 0)} / {fmt_num(split.get('validation_rows'), 0)} / {fmt_num(split.get('test_rows'), 0)}"},
        {"Item": "Trained at (UTC)", "Value": str(trained_at or "—")},
        {"Item": "Training time", "Value": f"{fmt_num(artifact.get('training_seconds'), 1)} s"},
    ]
    st.dataframe(pd.DataFrame(dataset_rows), width="stretch", hide_index=True, height=334)

with st.expander("Feature list and data definitions"):
    feature_names = list(artifact.get("feature_names") or [])
    st.markdown(
        "**Feature columns:** " + ", ".join(f"`{name}`" for name in feature_names)
    )
    st.markdown(
        """
        - **API pollutant readings** — hourly concentrations from Open-Meteo Air Quality (CAMS-based). They are inputs to the
          AQI calculation, not the forecast target directly.
        - **Calculated AQI** — Bharat AI's CPCB-style index computed from trailing averages of those readings. This is the
          prediction target. It is not an official CPCB/SPCB bulletin.
        - **Model-predicted AQI** — the Random Forest forecast produced from past AQI lags, shifted rolling statistics,
          forecast weather and calendar features. No future pollutant concentrations are used.
        - **API US AQI** — stored only as a reference field and never displayed as the Indian AQI.
        """
    )

# ---------------------------------------------------------------------------
# Methodology
# ---------------------------------------------------------------------------
section("Methodology", "How the result was kept honest")
st.markdown(
    f"""
    <div class="ag-source">
        <strong>1. Leakage-safe features.</strong> Lags and rolling statistics are shifted so a row at hour t only uses AQI up to t−1.
        Weather for training rows comes from the hourly weather archive joined at the same timestamp; no future AQI is used.<br>
        <strong>2. Chronological splits.</strong> {esc(artifact.get('split_method', '70/15/15 chronological split with no shuffling.'))}<br>
        <strong>3. Walk-forward validation.</strong> {esc((artifact.get('walk_forward') or {}).get('method', '3-fold expanding-window walk-forward validation on the training split.'))}<br>
        <strong>4. Baseline.</strong> Every model is compared with persistence (last observed AQI). Selection uses validation RMSE,
        and the test split is scored once at the end.<br>
        <strong>5. Multi-step backtesting.</strong> Recursive forecasts from daily origins over the validation + test period measure
        how error grows with lead time; those errors define the forecast uncertainty bands.<br>
        <strong>6. No fabrication.</strong> If the live API fails, the app shows an error; if the model file is missing, the
        app shows the training command. No metric on this page is hard-coded.
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Limitations
# ---------------------------------------------------------------------------
section("Limitations", "What this model cannot do")
limitations = artifact.get("limitations") or []
if limitations:
    items_html = "".join(f"<li>{esc(item)}</li>" for item in limitations)
    st.markdown(
        f"""
        <div class="ag-card">
            <h3>Known limitations</h3>
            <ul style="color:#94aead;font-size:13.5px;line-height:1.7;margin:0;padding-left:18px;">{items_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.info("No limitations list is stored in this artifact.")

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
section("Reproducibility", "Rebuild the model and rerun the app yourself")
st.code(
    ".venv\\Scripts\\activate\n"
    "python -m src.train_model --download\n"
    "streamlit run app.py",
    language="powershell",
)
st.caption(
    "`--download` fetches 92 days of hourly air quality and weather for the 12 preset cities from Open-Meteo, rebuilds the "
    "features and chronological splits, trains and compares all candidates, backtests multiple horizons, and overwrites the "
    "saved artifact. Drop `--download` to retrain on the cached CSV files in `data/raw/` without network access."
)

versions = artifact.get("library_versions") or {}
if versions:
    st.markdown(
        '<div class="ag-source"><strong>Library versions used for training:</strong> '
        + esc(", ".join(f"{name} {value}" for name, value in versions.items()))
        + "</div>",
        unsafe_allow_html=True,
    )

render_footer()
