"""Page 2 — Live Monitoring: pollutant readings, city comparison, source and freshness."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import CITIES, POLLUTANT_COLUMNS
from src.preprocessing import POLLUTANT_LABELS, aqi_category
from utils.helpers import (
    aqi_gauge_card,
    city_selector,
    esc,
    fmt_num,
    fmt_time,
    freshness_now,
    hero,
    load_bundle_cached,
    load_multi_city_cached,
    pollutant_aqi_meta,
    pollutant_frame,
    refresh_button,
    section,
    show_data_error,
    source_banner,
    stat_grid,
)
from utils.theme import configure_page, render_footer, render_sidebar_note
from utils.visualization import (
    city_comparison_chart,
    pollutant_concentration_chart,
    pollutant_subindex_chart,
    show_chart,
)

configure_page("Live Monitoring", "🛰️")

city = city_selector(key="live_city", label="City")
refresh_button()
render_sidebar_note(
    "<strong>Page:</strong> Live Monitoring<br>"
    "City comparison loads 12 preset cities in parallel and is cached for 10 minutes."
)

hero(
    "Live monitoring · Open-Meteo",
    'Every pollutant, <span class="ag-accent">one clear picture</span>',
    "See the latest API pollutant concentrations, the CPCB sub-index each one contributes, how Indian cities compare "
    "right now, and how fresh the underlying data is. API readings, calculated AQI and model forecasts are kept strictly separate.",
)

# ---------------------------------------------------------------------------
# Selected city live readings
# ---------------------------------------------------------------------------
try:
    with st.spinner(f"Fetching live readings for {city}…"):
        bundle = load_bundle_cached(city, 7, 1)
except Exception as exc:  # noqa: BLE001
    show_data_error(exc, city)
    render_footer()
    st.stop()

history: pd.DataFrame = bundle["history"]
current: dict = bundle.get("current") or {}
meta: dict = bundle.get("meta") or {}
location: dict = bundle.get("location") or {}
city_name = bundle.get("city", city)

if not current:
    st.warning("Readings arrived but the calculated AQI is not available yet (not enough hourly history).")
    source_banner(meta)
    render_footer()
    st.stop()

observation_time = current.get("timestamp")
fresh = freshness_now(observation_time)
fresh_color = {"Fresh": "#22c55e", "Delayed": "#fbbf24", "Stale": "#f87171"}.get(fresh["status"], "#64748b")

section("Selected city", f"Live conditions in {city_name}", f"Coordinates {location.get('latitude'):.4f}°N, {location.get('longitude'):.4f}°E · source: Open-Meteo (CAMS-based air quality + weather forecast).")

gauge_col, metrics_col = st.columns([1.0, 1.35], gap="large")
with gauge_col:
    aqi_gauge_card(
        city=city_name,
        state=location.get("state", ""),
        aqi=current.get("aqi_cpcb"),
        category=current.get("category"),
        meta_html=pollutant_aqi_meta(current),
        timestamp_html=f"Observed {esc(fmt_time(observation_time, '%d %b %Y, %H:%M'))} IST",
    )
with metrics_col:
    stat_grid(
        [
            {
                "label": "Data freshness",
                "value": fresh["status"],
                "note": f"Reading is {esc(fresh['age_label'])} · freshness is judged against IST now",
                "color": fresh_color,
            },
            {
                "label": "Observation hour",
                "value": fmt_time(observation_time, "%H:%M"),
                "note": fmt_time(observation_time, "%d %b %Y") + " IST (hour used for AQI)",
                "color": "#67e8f9",
            },
            {
                "label": "Latest API reading",
                "value": fmt_time(meta.get("current_time"), "%H:%M"),
                "note": fmt_time(meta.get("current_time"), "%d %b %Y") + " IST (current endpoint)",
                "color": "#34d8a4",
            },
            {
                "label": "Pollutants in AQI",
                "value": str(int(current.get("aqi_pollutants_used") or 0)),
                "unit": "of 6",
                "note": "At least 3 pollutants are required for a calculated AQI",
                "color": "#fbbf24",
            },
        ]
    )
    st.caption(
        "The API's own US AQI field is stored only as a reference value and is never shown as the Indian AQI. "
        "Bharat AI calculates its own CPCB-style AQI from trailing averages of the pollutant concentrations below."
    )

left, right = st.columns(2, gap="large")
with left:
    show_chart(pollutant_concentration_chart(current, POLLUTANT_COLUMNS[:-1]), key="live_conc")
    st.caption("CO is excluded from this bar chart because its concentration is an order of magnitude larger; its sub-index is shown on the right.")
with right:
    show_chart(pollutant_subindex_chart(current), key="live_sub")

with st.expander("Full live pollutant table, weather and API details"):
    table = pollutant_frame(current)
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Concentration": st.column_config.NumberColumn(format="%.2f"),
            "CPCB sub-index": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption(
        f"Carbon monoxide: {fmt_num(current.get('carbon_monoxide'), 0)} µg/m³ = {fmt_num((current.get('carbon_monoxide') or 0) / 1000, 2)} mg/m³ "
        "(CPCB CO breakpoints are defined in mg/m³)."
    )
    weather_rows = [
        {"Reading": "Temperature", "Value": current.get("temperature_2m"), "Unit": "°C"},
        {"Reading": "Relative humidity", "Value": current.get("relative_humidity_2m"), "Unit": "%"},
        {"Reading": "Wind speed", "Value": current.get("wind_speed_10m"), "Unit": "km/h"},
        {"Reading": "API US AQI (reference only)", "Value": current.get("us_aqi_api"), "Unit": "US AQI"},
    ]
    st.dataframe(pd.DataFrame(weather_rows), width="stretch", hide_index=True)
    if meta.get("weather_error"):
        st.warning(f"Weather API issue: {meta['weather_error']}")

source_banner(meta)

# ---------------------------------------------------------------------------
# City comparison
# ---------------------------------------------------------------------------
section(
    "City-wise comparison",
    "How Indian cities compare right now",
    "Latest calculated CPCB-style AQI for all 12 preset cities. Each city is fetched concurrently from the same Open-Meteo source and processed with the same AQI method.",
)

all_cities = tuple(CITIES.keys())
try:
    with st.spinner("Comparing 12 Indian cities (first load can take a few seconds)…"):
        bundles = load_multi_city_cached(all_cities, 3, 1)
except Exception as exc:  # noqa: BLE001
    show_data_error(exc)
    bundles = {}

rows: list[dict] = []
failed: list[str] = []
for name in all_cities:
    item = bundles.get(name) or {}
    if item.get("error") or not item.get("current"):
        failed.append(name)
        continue
    cur = item["current"]
    rows.append(
        {
            "City": item.get("city", name),
            "Calculated AQI": cur.get("aqi_cpcb"),
            "Category": cur.get("category"),
            "Dominant pollutant": POLLUTANT_LABELS.get(cur.get("dominant_pollutant"), "—"),
            "PM2.5 (µg/m³)": cur.get("pm2_5"),
            "PM10 (µg/m³)": cur.get("pm10"),
            "NO₂ (µg/m³)": cur.get("nitrogen_dioxide"),
            "O₃ (µg/m³)": cur.get("ozone"),
            "Observed (IST)": fmt_time(cur.get("timestamp"), "%d %b, %H:%M"),
        }
    )

if rows:
    comparison = pd.DataFrame(rows).sort_values("Calculated AQI", ascending=False).reset_index(drop=True)
    comparison.insert(0, "Rank", comparison["Calculated AQI"].rank(ascending=False, method="min").astype(int))
    cleanest = comparison.iloc[-1]
    polluted = comparison.iloc[0]
    selected_row = comparison[comparison["City"].str.casefold() == city_name.casefold()]

    summary_bits = [
        f"<strong>Most polluted:</strong> {esc(polluted['City'])} ({fmt_num(polluted['Calculated AQI'], 0)}, {esc(polluted['Category'])})",
        f"<strong>Cleanest:</strong> {esc(cleanest['City'])} ({fmt_num(cleanest['Calculated AQI'], 0)}, {esc(cleanest['Category'])})",
    ]
    if not selected_row.empty:
        row = selected_row.iloc[0]
        summary_bits.append(
            f"<strong>{esc(city_name)}:</strong> rank {int(row['Rank'])} of {len(comparison)} with AQI {fmt_num(row['Calculated AQI'], 0)}"
        )
    st.markdown('<div class="ag-source">' + " &nbsp;·&nbsp; ".join(summary_bits) + "</div>", unsafe_allow_html=True)

    show_chart(city_comparison_chart(comparison.rename(columns={"Calculated AQI": "aqi", "City": "city"})), key="city_compare")

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True,
        height=min(470, 38 * len(comparison) + 42),
        column_config={
            "Calculated AQI": st.column_config.NumberColumn(format="%.1f"),
            "PM2.5 (µg/m³)": st.column_config.NumberColumn(format="%.1f"),
            "PM10 (µg/m³)": st.column_config.NumberColumn(format="%.1f"),
            "NO₂ (µg/m³)": st.column_config.NumberColumn(format="%.1f"),
            "O₃ (µg/m³)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption(
        "All cities come from the same source and method, but observation minutes can differ slightly. "
        "Unseen cities you search from the sidebar are not part of this preset table unless one of the 12."
    )
if failed:
    st.warning(
        "Some cities could not be loaded and are excluded from the comparison: " + ", ".join(failed) + ". "
        "No placeholder values were inserted — use Refresh live data to retry."
    )

# ---------------------------------------------------------------------------
# Source + freshness
# ---------------------------------------------------------------------------
section("Source and freshness", "Where the numbers come from")
freshness_rows = [
    {"Item": "Air quality source", "Value": meta.get("air_quality_source", "Open-Meteo Air Quality API")},
    {"Item": "Weather source", "Value": meta.get("weather_source", "Open-Meteo Weather Forecast API")},
    {"Item": "API endpoint", "Value": meta.get("endpoint", "https://air-quality-api.open-meteo.com/v1/air-quality")},
    {"Item": "Timezone", "Value": f"{meta.get('timezone', 'Asia/Kolkata')} ({meta.get('timezone_abbreviation', 'IST')})"},
    {"Item": "Requested coordinates", "Value": f"{location.get('latitude'):.4f}, {location.get('longitude'):.4f}"},
    {"Item": "Grid elevation", "Value": f"{fmt_num(meta.get('elevation'), 0)} m"},
    {"Item": "Current endpoint timestamp", "Value": fmt_time(meta.get("current_time"), "%d %b %Y, %H:%M") + " IST"},
    {"Item": "Latest observation used", "Value": fmt_time(observation_time, "%d %b %Y, %H:%M") + " IST"},
    {"Item": "Data age at page load", "Value": fresh["age_label"] + f" ({fresh['status']})"},
    {"Item": "Fetched at (UTC)", "Value": meta.get("fetched_at_utc", "—")},
]
st.dataframe(pd.DataFrame(freshness_rows), width="stretch", hide_index=True)
st.caption(
    "Air-quality fields are CAMS-based model/reanalysis data, not measurements from a CPCB monitoring station. "
    "If the API is unreachable the app displays an error and does not substitute demo values."
)

render_footer()
