"""Bharat AI — home / overview page.

Run with:  streamlit run app.py
The six feature pages live in the ``pages/`` folder and appear in the sidebar.
"""

from __future__ import annotations

import streamlit as st

from src.explainability import feature_importance_frame
from src.preprocessing import POLLUTANT_LABELS
from utils.helpers import (
    artifact_version,
    city_selector,
    esc,
    fmt_num,
    fmt_time,
    freshness_now,
    hero,
    load_artifact_cached,
    link_to_page,
    load_bundle_cached,
    pill,
    refresh_button,
    section,
    show_data_error,
    steps,
)
from utils.theme import configure_page, render_footer, render_sidebar_note

configure_page("Overview", "🌿")

city = city_selector(key="home_city", label="City for live snapshot")
refresh_button()
render_sidebar_note(
    "<strong>Page:</strong> Overview<br>"
    "Use the sidebar to move between Live Monitoring, AI Forecasting, Historical Analysis, "
    "AI Assistant and Model Insights."
)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
bundle = None
data_error = None
try:
    with st.spinner(f"Loading live air quality for {city}…"):
        bundle = load_bundle_cached(city, 8, 2)
except Exception as exc:  # noqa: BLE001 - shown honestly in the UI
    data_error = exc

artifact = None
try:
    artifact = load_artifact_cached(artifact_version())
except Exception:  # noqa: BLE001 - landing page can still render without a model
    artifact = None

model_name = artifact.get("model_name", "not trained yet") if artifact else "not trained yet"
test_rmse = (artifact.get("test_metrics") or {}).get("rmse") if artifact else None

current = (bundle or {}).get("current") or {}
aqi_value = current.get("aqi_cpcb")
chips = [
    ("Selected city", city),
    ("Calculated AQI", f"{fmt_num(aqi_value, 0)} · {current.get('category', 'No data')}" if current else "unavailable"),
    ("Forecast horizons", "24h · 48h · 7-day"),
    ("Model", model_name),
]

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
hero(
    "BCA AI/ML capstone · Environment & Energy · Time-series forecasting",
    'BHARAT <span class="ag-accent">AI</span><br>Breathe with foresight.',
    "An intelligent air-quality platform for Indian cities: live pollutant readings from Open-Meteo, "
    "a transparent CPCB-style AQI calculation, a trained machine-learning forecast engine, "
    "historical analysis, and a context-aware AI assistant.",
    chips,
)

# ---------------------------------------------------------------------------
# Live snapshot
# ---------------------------------------------------------------------------
section("Live snapshot", f"Air quality right now in {city}", "Latest available observation from the live data bundle used across the app.")

if data_error is not None:
    show_data_error(data_error, city)
else:
    meta = bundle["meta"]
    fresh = freshness_now(current.get("timestamp"))
    fresh_color = {"Fresh": "#22c55e", "Delayed": "#fbbf24", "Stale": "#f87171"}.get(fresh["status"], "#64748b")
    dominant = current.get("dominant_pollutant")
    dominant_label = POLLUTANT_LABELS.get(dominant, "—") if dominant else "—"
    weather = []
    if current.get("temperature_2m") is not None:
        weather.append(f"{fmt_num(current.get('temperature_2m'))} °C")
    if current.get("relative_humidity_2m") is not None:
        weather.append(f"{fmt_num(current.get('relative_humidity_2m'), 0)}% humidity")
    if current.get("wind_speed_10m") is not None:
        weather.append(f"{fmt_num(current.get('wind_speed_10m'))} km/h wind")

    st.markdown(
        f"""
        <div class="ag-grid cols-2" style="align-items:stretch;">
            <div class="ag-card">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
                    <span class="ag-pill soft">Calculated CPCB-style AQI</span>
                    {pill(f"{fresh['status']} · {fresh['age_label']}", fresh_color)}
                </div>
                <div style="display:flex;align-items:baseline;gap:12px;margin:14px 0 6px;flex-wrap:wrap;">
                    <span class="ag-number" style="font-size:clamp(46px,7vw,64px);">{esc(fmt_num(aqi_value, 0))}</span>
                    {pill(current.get('category', 'No data'), {'Good': '#22c55e', 'Satisfactory': '#84cc16', 'Moderate': '#facc15', 'Poor': '#fb923c', 'Very Poor': '#ef4444', 'Severe': '#b91c1c'}.get(current.get('category'), '#64748b'))}
                </div>
                <p>
                    <strong>Dominant pollutant:</strong> {esc(dominant_label)}<br>
                    <strong>Observation hour:</strong> {esc(fmt_time(current.get('timestamp'), '%d %b %Y, %H:%M'))} IST<br>
                    <strong>Latest API reading:</strong> {esc(fmt_time(meta.get('current_time'), '%d %b %Y, %H:%M'))} IST
                </p>
                <p style="margin-top:12px;color:#7f9b99;font-size:12px;">
                    This number is calculated from trailing CPCB averaging windows, not pulled as an official CPCB bulletin.
                </p>
            </div>
            <div class="ag-card">
                <h3 style="margin-bottom:12px;">What the numbers are telling you</h3>
                <p>
                    <strong>PM2.5:</strong> {esc(fmt_num(current.get('pm2_5')))} µg/m³ &nbsp;·&nbsp;
                    <strong>PM10:</strong> {esc(fmt_num(current.get('pm10')))} µg/m³<br>
                    <strong>NO₂:</strong> {esc(fmt_num(current.get('nitrogen_dioxide')))} µg/m³ &nbsp;·&nbsp;
                    <strong>SO₂:</strong> {esc(fmt_num(current.get('sulphur_dioxide')))} µg/m³<br>
                    <strong>CO:</strong> {esc(fmt_num(current.get('carbon_monoxide'), 0))} µg/m³ &nbsp;·&nbsp;
                    <strong>O₃:</strong> {esc(fmt_num(current.get('ozone')))} µg/m³
                </p>
                <p style="margin-top:10px;">
                    {' · '.join(weather) if weather else 'Weather readings are temporarily unavailable.'}
                </p>
                <p style="margin-top:10px;color:#8aa5a2;">
                    The dashboard turns these into trend charts, a 24-hour forecast preview, and plain-language guidance.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    left, right = st.columns(2)
    with left:
        link_to_page("pages/1_Dashboard.py", label="Open the Dashboard — current AQI, pollutants and 24h preview", icon="📊", width="stretch")
    with right:
        link_to_page("pages/3_AI_Forecasting.py", label="Open AI Forecasting — 24h, 48h and 7-day outlook", icon="🔮", width="stretch")

    st.caption(
        f"Live source: Open-Meteo Air Quality API (CAMS-based) for {bundle['location']['country']} · "
        f"{fmt_time(meta.get('fetched_at_utc'), '%d %b %Y, %H:%M')} UTC fetch. "
        f"Selected city: {city}."
    )

# ---------------------------------------------------------------------------
# How it works
# ---------------------------------------------------------------------------
section("How Bharat AI works", "From raw pollutant readings to an honest forecast", "Every step is implemented in code inside this repository and can be inspected in the Model Insights page.")

steps(
    [
        ("Live data", "Open-Meteo Air Quality and Weather APIs are merged, cleaned, and resampled to hourly rows. API failures are shown clearly — no demo data is substituted."),
        ("Calculated AQI", "Trailing 24-hour averages (PM2.5, PM10, NO₂, SO₂) and 8-hour averages (CO, O₃) are converted with CPCB breakpoints; the maximum sub-index becomes the AQI target."),
        ("Leakage-safe features", "Lagged and rolling AQI, forecast weather, calendar cycles, and city identity are built without future pollutant values or target shuffling."),
        ("Model comparison", "Persistence baseline, Random Forest, Gradient Boosting, and XGBoost are trained on chronological splits. The best validation RMSE is saved with Joblib."),
        ("Multi-step forecast", "The selected model recursively predicts 24, 48, and up to 168 hours ahead. Uncertainty bands come from horizon-level backtesting."),
        ("Grounded assistant", "Bharat AI Assistant uses the current city snapshot and forecast as context, with DeepSeek when configured and a deterministic FAQ fallback otherwise."),
    ]
)

# ---------------------------------------------------------------------------
# Explore
# ---------------------------------------------------------------------------
section("Explore the platform", "Six pages, one shared data and model pipeline")
nav_items = [
    ("pages/1_Dashboard.py", "Dashboard", "📊", "Current AQI gauge, pollutant readings, 72h trend, and a 24-hour forecast preview."),
    ("pages/2_Live_Monitoring.py", "Live Monitoring", "🛰️", "Pollutant breakdown, 12-city comparison, data source and freshness status."),
    ("pages/3_AI_Forecasting.py", "AI Forecasting", "🔮", "24h / 48h / 7-day recursive forecasts, uncertainty bands and holdout backtests."),
    ("pages/4_Historical_Analysis.py", "Historical Analysis", "📈", "Date-range trends, seasonal profiles, peak episodes and CSV downloads."),
    ("pages/5_AI_Assistant.py", "AI Assistant", "💬", "Ask city-specific questions grounded in the live context and forecast results."),
    ("pages/6_Model_Insights.py", "Model Insights", "🧠", "Model comparison, baseline, feature importance, SHAP and methodology."),
]
columns = st.columns(3)
for index, (page, title, icon, description) in enumerate(nav_items):
    with columns[index % 3]:
        st.markdown(
            f'<div class="ag-card" style="margin-bottom:12px;"><h3>{icon} {esc(title)}</h3><p>{esc(description)}</p></div>',
            unsafe_allow_html=True,
        )
        link_to_page(page, label=f"Open {title} →", icon=icon, width="stretch")

# ---------------------------------------------------------------------------
# Model + honesty strip
# ---------------------------------------------------------------------------
section("Model at a glance", "Real training results, shown without exaggeration")
if artifact is not None:
    importance = feature_importance_frame(artifact, top_n=3)
    top_features = ", ".join(importance["label"].tolist()) if not importance.empty else "not available"
    multi = (artifact.get("backtest") or {}).get("multi_step") or {}
    lines = [
        f"<strong>Selected model:</strong> {esc(model_name)} (chosen on chronological validation RMSE).",
        f"<strong>One-hour-ahead test RMSE:</strong> {esc(fmt_num(test_rmse, 2))} AQI points on the untouched last 15% of timestamps.",
        f"<strong>Multi-step backtest RMSE:</strong> "
        + ", ".join(f"{key}h {fmt_num(item.get('model_rmse'), 1)}" for key, item in sorted(multi.items(), key=lambda kv: int(kv[0])))
        + ".",
        f"<strong>Strongest signals:</strong> {esc(top_features)}.",
        "<strong>Honest limitation:</strong> one-step scores look very high because AQI changes slowly hour to hour; recursive multi-step errors are much larger and are the numbers used for forecast uncertainty bands.",
    ]
    st.markdown('<div class="ag-source">' + "<br>".join(lines) + "</div>", unsafe_allow_html=True)
else:
    st.info("No trained model artifact was found yet. Train one with `python -m src.train_model --download`, then reload this page.")

st.markdown(
    """
    <div class="ag-source">
        <strong>Data honesty:</strong> Open-Meteo air-quality fields are CAMS-based model/reanalysis data, not official CPCB
        station measurements. Bharat AI calculates its own CPCB-style AQI from those concentrations and labels every
        forecast as a model prediction with uncertainty. Nothing on this platform is a substitute for official CPCB/SPCB
        bulletins or medical advice.
    </div>
    """,
    unsafe_allow_html=True,
)

render_footer()
