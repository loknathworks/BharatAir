"""Page 1 — Dashboard: current AQI, pollutants, status and 24-hour preview."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from config.settings import POLLUTANT_COLUMNS
from src.explainability import explain_current_drivers
from src.preprocessing import POLLUTANT_LABELS, POLLUTANT_UNITS, aqi_category
from utils.helpers import (
    aqi_gauge_card,
    artifact_version,
    city_selector,
    esc,
    fmt_num,
    fmt_time,
    freshness_badge,
    get_forecast_cached,
    health_guidance,
    hero,
    link_to_page,
    load_bundle_cached,
    pollutant_aqi_meta,
    pollutant_frame,
    refresh_button,
    section,
    show_data_error,
    source_banner,
    stat_grid,
)
from utils.theme import configure_page, render_footer, render_sidebar_note
from utils.visualization import aqi_trend_with_forecast, show_chart

configure_page("Dashboard", "📊")

city = city_selector(key="dash_city", label="City")
refresh_button()
render_sidebar_note("<strong>Page:</strong> Dashboard<br><strong>Live data is cached for 10 minutes.</strong> Use Refresh to force a new API call.")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
try:
    with st.spinner(f"Fetching live air quality and history for {city}…"):
        bundle = load_bundle_cached(city, 14, 7)
except Exception as exc:  # noqa: BLE001
    hero(
        "Dashboard · Live monitoring",
        f'Air quality in <span class="ag-accent">{esc(city)}</span>',
        "Current calculated AQI, pollutant readings and a 24-hour forecast preview.",
    )
    show_data_error(exc, city)
    render_footer()
    st.stop()

history: pd.DataFrame = bundle["history"]
current: dict = bundle.get("current") or {}
meta: dict = bundle.get("meta") or {}
location: dict = bundle.get("location") or {}
city_name = bundle.get("city", city)
state = location.get("state", "")

if not current:
    hero(
        "Dashboard · Live monitoring",
        f'Air quality in <span class="ag-accent">{esc(city_name)}</span>',
        "Current calculated AQI, pollutant readings and a 24-hour forecast preview.",
    )
    st.warning("Live pollutant data arrived, but there is not enough history yet to calculate a CPCB-style AQI. Try refreshing in a few minutes.")
    source_banner(meta)
    render_footer()
    st.stop()

actual = history.loc[history["aqi_cpcb"].notna()].sort_values("timestamp")
aqi_value = float(current["aqi_cpcb"])
category = current.get("category", "No data")
dominant = current.get("dominant_pollutant")
dominant_label = POLLUTANT_LABELS.get(dominant, "—") if dominant else "—"

# 24-hour change in calculated AQI
change_24h = None
if len(actual) >= 25:
    change_24h = float(actual["aqi_cpcb"].iloc[-1] - actual["aqi_cpcb"].iloc[-25])

trend_note = "Not enough history for a 24-hour comparison."
trend_color = "#34d8a4"
if change_24h is not None:
    arrow = "▲" if change_24h > 0.05 else ("▼" if change_24h < -0.05 else "■")
    trend_note = f"{arrow} {abs(change_24h):.1f} points vs 24h earlier"
    trend_color = "#f87171" if change_24h > 5 else ("#34d8a4" if change_24h < -5 else "#fbbf24")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
hero(
    "Dashboard · Live monitoring + forecast preview",
    f'Air quality in <span class="ag-accent">{esc(city_name)}</span>',
    f"Latest calculated CPCB-style AQI for {city_name}{', ' + state if state else ''}, built from trailing pollutant averages. "
    "The forecast preview below is a model prediction and is labelled separately from observations.",
    [
        ("Observed", fmt_time(current.get("timestamp"), "%d %b, %H:%M") + " IST"),
        ("Category", category),
        ("Dominant pollutant", dominant_label),
        ("Forecast preview", "next 24 hours"),
    ],
)

# ---------------------------------------------------------------------------
# AQI gauge + status cards
# ---------------------------------------------------------------------------
left, right = st.columns([1.05, 1.35], gap="large")
with left:
    aqi_gauge_card(
        city=city_name,
        state=state,
        aqi=aqi_value,
        category=category,
        meta_html=pollutant_aqi_meta(current),
        timestamp_html=(
            f"Observed {esc(fmt_time(current.get('timestamp'), '%d %b %Y, %H:%M'))} IST "
            f"{freshness_badge(current.get('timestamp'))}"
        ),
    )
with right:
    stat_grid(
        [
            {
                "label": "PM2.5",
                "value": fmt_num(current.get("pm2_5")),
                "unit": "µg/m³",
                "note": f"Sub-index {fmt_num(current.get('sub_pm2_5'), 0)} · 24h average",
                "color": "#fbbf24",
            },
            {
                "label": "PM10",
                "value": fmt_num(current.get("pm10")),
                "unit": "µg/m³",
                "note": f"Sub-index {fmt_num(current.get('sub_pm10'), 0)} · 24h average",
                "color": "#fb923c",
            },
            {
                "label": "Dominant pollutant",
                "value": dominant_label,
                "note": f"Highest CPCB sub-index {fmt_num(current.get(f'sub_{dominant}') if dominant else None, 0)}",
                "color": "#67e8f9",
            },
            {
                "label": "24-hour change",
                "value": ("—" if change_24h is None else f"{change_24h:+.1f}"),
                "unit": "AQI pts" if change_24h is not None else "",
                "note": trend_note,
                "color": trend_color,
            },
        ]
    )
    st.caption(
        f"Latest API reading: {fmt_time(meta.get('current_time'), '%d %b %Y, %H:%M')} IST · "
        f"Observation hour used for AQI: {fmt_time(current.get('timestamp'), '%d %b %Y, %H:%M')} IST · "
        f"Weather: {fmt_num(current.get('temperature_2m'))} °C, {fmt_num(current.get('relative_humidity_2m'), 0)}% RH, {fmt_num(current.get('wind_speed_10m'))} km/h wind."
    )

# ---------------------------------------------------------------------------
# Pollutant cards
# ---------------------------------------------------------------------------
section("Pollutant readings", "What is in the air right now", "Latest API concentrations (µg/m³) next to the CPCB sub-index each one contributes to the calculated AQI.")

pollutant_cards = []
for pollutant in POLLUTANT_COLUMNS:
    value = current.get(pollutant)
    sub_index = current.get(f"sub_{pollutant}")
    window = "8h avg" if pollutant in {"carbon_monoxide", "ozone"} else "24h avg"
    pollutant_cards.append(
        {
            "label": POLLUTANT_LABELS[pollutant],
            "value": fmt_num(value, 2 if pollutant in {"carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide"} else 1),
            "unit": POLLUTANT_UNITS[pollutant],
            "note": f"Sub-index {fmt_num(sub_index, 0, '—')} · {window}",
            "color": "#34d8a4",
        }
    )
stat_grid(pollutant_cards)

# ---------------------------------------------------------------------------
# Trend + 24h preview
# ---------------------------------------------------------------------------
section("AQI trend & 24-hour forecast preview", "Observed history vs model prediction", "The solid green line is the calculated AQI from observed readings. The dotted cyan line and shaded band show the model's next 24 hours with its 95% uncertainty band.")

forecast_24 = None
summary_24 = None
forecast_error = None
try:
    with st.spinner("Generating the 24-hour forecast preview…"):
        forecast_24, summary_24 = get_forecast_cached(city_name, 24, 14, 7, artifact_version())
except Exception as exc:  # noqa: BLE001
    forecast_error = exc

show_chart(
    aqi_trend_with_forecast(history, forecast_24, past_hours=72, title=f"{city_name}: calculated AQI (last 72h) and 24-hour forecast"),
    key="dashboard_trend",
)

if forecast_error is not None:
    show_data_error(forecast_error, city_name)
elif forecast_24 is not None and summary_24:
    next_day = forecast_24.iloc[-1]
    stat_grid(
        [
            {"label": "24h average forecast", "value": fmt_num(summary_24["mean"], 0), "note": f"Category: {aqi_category(summary_24['mean'])}", "color": "#67e8f9"},
            {"label": "Peak in next 24h", "value": fmt_num(summary_24["peak"], 0), "note": f"{summary_24['peak_category']} · {summary_24['peak_time']:%a %d %b, %H:%M}", "color": "#fbbf24"},
            {"label": "At +24 hours", "value": fmt_num(next_day["aqi_predicted"], 0), "note": f"95% band {fmt_num(next_day['lower_95'], 0)}–{fmt_num(next_day['upper_95'], 0)} · {next_day['category']}", "color": "#34d8a4"},
            {"label": "Backtest RMSE", "value": fmt_num(next_day["rmse"], 1), "note": "24h-horizon backtest error (AQI pts)", "color": "#94aead"},
        ]
    )
    st.markdown(
        f"""
        <div class="ag-source" style="margin-top:14px;">
            <strong>Forecast interpretation:</strong> {esc(summary_24['text'])}
        </div>
        """,
        unsafe_allow_html=True,
    )
    link_to_page("pages/3_AI_Forecasting.py", label="See the full forecast, 48-hour and 7-day views", icon="🔮", width="stretch")

# ---------------------------------------------------------------------------
# Interpretation + health guidance
# ---------------------------------------------------------------------------
section("Interpretation", "What is driving the AQI and what it means for you")
drivers = explain_current_drivers(current)
advisor_left, advisor_right = st.columns(2)
with advisor_left:
    st.markdown(
        f"""
        <div class="ag-card">
            <h3>Largest contributor</h3>
            <p>{esc(drivers['text'])}</p>
            <p style="margin-top:10px;">
                CPCB-style sub-indices treat each pollutant on a common 0–500 scale, so the largest
                sub-index becomes the AQI and is reported as the dominant pollutant. Concentrations alone are
                not directly comparable across pollutants.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Sub-index inputs come from trailing averages of Open-Meteo concentrations.")
with advisor_right:
    st.markdown(
        f"""
        <div class="ag-card">
            <h3>General guidance · {esc(category)}</h3>
            <p>{esc(health_guidance(category))}</p>
            <p style="margin-top:10px;color:#7f9b99;font-size:12px;">
                General air-quality information only, not medical advice. Consult a qualified healthcare
                professional if you have breathing difficulty, chest pain, or other serious symptoms.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

source_banner(meta)
with st.expander("Show the full pollutant table and weather readings"):
    st.dataframe(pollutant_frame(current), width="stretch", hide_index=True)
    weather_records = [
        {"Metric": "Temperature", "Value": current.get("temperature_2m"), "Unit": "°C"},
        {"Metric": "Relative humidity", "Value": current.get("relative_humidity_2m"), "Unit": "%"},
        {"Metric": "Wind speed", "Value": current.get("wind_speed_10m"), "Unit": "km/h"},
    ]
    st.dataframe(pd.DataFrame(weather_records), width="stretch", hide_index=True)
    st.caption("Weather is fetched from the Open-Meteo Weather Forecast API and merged by local timestamp (Asia/Kolkata).")

render_footer()
