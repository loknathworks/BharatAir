"""Page 4 — Historical Analysis: trends, profiles, peaks and CSV downloads."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import POLLUTANT_COLUMNS, WEATHER_COLUMNS
from src.preprocessing import POLLUTANT_LABELS, POLLUTANT_UNITS, aqi_category
from utils.helpers import (
    city_selector,
    date_defaults,
    esc,
    fmt_num,
    fmt_time,
    hero,
    load_bundle_cached,
    refresh_button,
    section,
    show_data_error,
    source_banner,
    stat_grid,
)
from utils.theme import configure_page, render_footer, render_sidebar_note
from utils.visualization import (
    history_daily_chart,
    history_pollutant_chart,
    monthly_trend_chart,
    profile_bar_chart,
    show_chart,
)

configure_page("Historical Analysis", "📈")

city = city_selector(key="history_city", label="City")
refresh_button()
render_sidebar_note(
    "<strong>Page:</strong> Historical Analysis<br>"
    "Historical observations come from Open-Meteo's 92-day hourly archive for the selected city."
)

hero(
    "Historical analysis · 92-day hourly archive",
    'Trends, peaks and <span class="ag-accent">pollution patterns</span>',
    "Explore how calculated AQI and pollutant concentrations changed over time, compare pollutants, find peak pollution "
    "periods, and download the filtered hourly data as CSV for further analysis.",
)

try:
    with st.spinner(f"Fetching 92 days of hourly history for {city}…"):
        bundle = load_bundle_cached(city, 92, 1)
except Exception as exc:  # noqa: BLE001
    show_data_error(exc, city)
    render_footer()
    st.stop()

history: pd.DataFrame = bundle["history"]
city_name = bundle.get("city", city)
meta = bundle.get("meta") or {}
location = bundle.get("location") or {}

history = history.copy()
history["timestamp"] = pd.to_datetime(history["timestamp"], errors="coerce")
actual = history.loc[history["aqi_cpcb"].notna()].sort_values("timestamp").reset_index(drop=True)

if actual.empty:
    st.warning("No calculated AQI observations are available for this city yet.")
    render_footer()
    st.stop()

min_date = actual["timestamp"].min().date()
max_date = actual["timestamp"].max().date()
default_start, default_end = date_defaults(actual, days=30)

st.markdown(
    f"""
    <div class="ag-source">
        <strong>City:</strong> {esc(city_name)}{', ' + esc(location.get('state', '')) if location.get('state') else ''} &nbsp;·&nbsp;
        <strong>Archive available:</strong> {esc(fmt_time(actual['timestamp'].min(), '%d %b %Y, %H:%M'))} IST → {esc(fmt_time(actual['timestamp'].max(), '%d %b %Y, %H:%M'))} IST &nbsp;·&nbsp;
        <strong>Valid hourly AQI observations:</strong> {len(actual):,}
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Date range
# ---------------------------------------------------------------------------
section("Select a period", "Filter the historical analysis")
selected_range = st.date_input(
    "Date range (IST)",
    value=(default_start, default_end),
    min_value=min_date,
    max_value=max_date,
    key="history_date_range",
    help="Pick a start and end date inside the available 92-day archive.",
)
if isinstance(selected_range, (tuple, list)):
    if len(selected_range) == 2:
        start_date, end_date = selected_range
    elif len(selected_range) == 1:
        start_date = end_date = selected_range[0]
    else:
        start_date, end_date = default_start, default_end
else:
    start_date = end_date = selected_range

if start_date > end_date:
    st.error("The start date must be on or before the end date.")
    render_footer()
    st.stop()

day = actual["timestamp"].dt.date
filtered = actual[(day >= start_date) & (day <= end_date)].copy().reset_index(drop=True)
if filtered.empty:
    st.warning("No observations fall inside the selected date range. Choose a wider range.")
    render_footer()
    st.stop()

filtered["date"] = filtered["timestamp"].dt.date
daily = (
    filtered.groupby("date", as_index=False)
    .agg(
        aqi=("aqi_cpcb", "mean"),
        aqi_max=("aqi_cpcb", "max"),
        aqi_min=("aqi_cpcb", "min"),
        hours=("aqi_cpcb", "count"),
    )
    .sort_values("date")
)
daily["category"] = daily["aqi"].map(aqi_category)

daily_pollutants = (
    filtered.groupby("date", as_index=False)[[c for c in POLLUTANT_COLUMNS if c in filtered.columns]]
    .mean()
    .sort_values("date")
)

peak_day = daily.loc[daily["aqi"].idxmax()]
clean_day = daily.loc[daily["aqi"].idxmin()]
peak_hour = filtered.loc[filtered["aqi_cpcb"].idxmax()]

stat_grid(
    [
        {"label": "Period mean AQI", "value": fmt_num(filtered["aqi_cpcb"].mean(), 1), "note": f"{aqi_category(filtered['aqi_cpcb'].mean())} · {len(filtered):,} hourly observations", "color": "#34d8a4"},
        {"label": "Worst day (mean)", "value": fmt_num(peak_day["aqi"], 0), "note": f"{pd.Timestamp(peak_day['date']).strftime('%d %b %Y')} · {peak_day['category']}", "color": "#f87171"},
        {"label": "Cleanest day (mean)", "value": fmt_num(clean_day["aqi"], 0), "note": f"{pd.Timestamp(clean_day['date']).strftime('%d %b %Y')} · {clean_day['category']}", "color": "#22c55e"},
        {"label": "Highest hourly AQI", "value": fmt_num(peak_hour["aqi_cpcb"], 0), "note": f"{fmt_time(peak_hour['timestamp'], '%d %b, %H:%M')} IST · {aqi_category(peak_hour['aqi_cpcb'])}", "color": "#fbbf24"},
    ]
)

# ---------------------------------------------------------------------------
# Daily trend
# ---------------------------------------------------------------------------
section("AQI over time", "Daily average calculated AQI with category bands")
show_chart(history_daily_chart(daily), key="history_daily")
st.caption(
    "Each point is the mean of valid hourly calculated AQI values for that calendar day (IST). Shaded horizontal bands mark CPCB categories; "
    "the coloured markers show the highest hourly AQI recorded on each day."
)

# ---------------------------------------------------------------------------
# Pollutant comparison
# ---------------------------------------------------------------------------
section("Pollutant comparison", "How each pollutant changed over the selected period")
available_pollutants = [p for p in POLLUTANT_COLUMNS if p in filtered.columns and filtered[p].notna().any()]
if available_pollutants:
    pollutant = st.selectbox(
        "Pollutant",
        options=available_pollutants,
        format_func=lambda p: f"{POLLUTANT_LABELS.get(p, p)} ({POLLUTANT_UNITS.get(p, 'µg/m³')})",
        index=available_pollutants.index("pm2_5") if "pm2_5" in available_pollutants else 0,
        key="history_pollutant",
    )
    show_chart(history_pollutant_chart(daily_pollutants, pollutant), key=f"history_pollutant_{pollutant}")
    st.caption(
        "Daily means of API pollutant concentrations (µg/m³). Pollutant concentration is not AQI: "
        "Bharat AI converts trailing averages into CPCB sub-indices before combining them into the calculated AQI."
    )
    with st.expander("Daily pollutant averages table"):
        display = daily_pollutants.copy()
        display["date"] = pd.to_datetime(display["date"]).dt.strftime("%d %b %Y")
        display = display.rename(columns={"date": "Date", **{c: POLLUTANT_LABELS.get(c, c) for c in available_pollutants}})
        st.dataframe(display, width="stretch", hide_index=True)
else:
    st.info("No pollutant concentration columns are available in the selected period.")

# ---------------------------------------------------------------------------
# Seasonality / profiles
# ---------------------------------------------------------------------------
section(
    "Monthly and seasonal patterns",
    "What the archive says about timing",
    "With a 92-day archive the monthly view covers only the available months, so treat it as a short-term seasonal snapshot rather than a full-year climatology.",
)

profile_cols = st.columns([1.15, 1, 1], gap="large")
with profile_cols[0]:
    monthly = (
        filtered.assign(month=filtered["timestamp"].dt.to_period("M"))
        .groupby("month", as_index=False)
        .agg(aqi=("aqi_cpcb", "mean"), count=("aqi_cpcb", "count"))
    )
    monthly["month_label"] = monthly["month"].astype(str)
    if len(monthly) <= 1:
        st.info("Only one calendar month is fully covered by the selected date range. Widen the range to compare months.")
        if not monthly.empty:
            st.metric("Monthly mean AQI", fmt_num(monthly["aqi"].iloc[0], 1), help="Only one month available")
    else:
        show_chart(monthly_trend_chart(monthly), key="history_monthly")

with profile_cols[1]:
    hourly_profile = (
        filtered.assign(hour=filtered["timestamp"].dt.hour)
        .groupby("hour", as_index=False)["aqi_cpcb"].mean()
        .rename(columns={"hour": "hour", "aqi_cpcb": "aqi"})
    )
    show_chart(
        profile_bar_chart(hourly_profile, "hour", "Hour of day (IST)", "Average AQI by hour of day"),
        key="history_hour_profile",
    )

with profile_cols[2]:
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekly_profile = (
        filtered.assign(dow=filtered["timestamp"].dt.dayofweek)
        .groupby("dow", as_index=False)["aqi_cpcb"].mean()
        .rename(columns={"dow": "dow", "aqi_cpcb": "aqi"})
    )
    weekly_profile["dow"] = weekly_profile["dow"].map(lambda d: dow_names[int(d)])
    show_chart(
        profile_bar_chart(weekly_profile, "dow", "Day of week", "Average AQI by day of week"),
        key="history_dow_profile",
    )

st.caption(
    "Hour-of-day and day-of-week profiles show recurring patterns in the selected period (for example, morning/evening peaks and weekday traffic effects). "
    "Weather events such as rain or wind can shift these patterns, so they are descriptive, not causal."
)

# ---------------------------------------------------------------------------
# Peak periods
# ---------------------------------------------------------------------------
section("Peak pollution periods", "The most polluted days and hours in the selection")
peak_cols = st.columns(2, gap="large")
with peak_cols[0]:
    st.markdown("**Top 5 days by daily mean AQI**")
    top_days = daily.sort_values("aqi", ascending=False).head(5).copy()
    top_days["date"] = pd.to_datetime(top_days["date"]).dt.strftime("%a, %d %b %Y")
    st.dataframe(
        top_days[["date", "aqi", "aqi_max", "category", "hours"]].rename(
            columns={"date": "Day", "aqi": "Mean AQI", "aqi_max": "Peak hour AQI", "category": "Category", "hours": "Hours with data"}
        ),
        width="stretch",
        hide_index=True,
    )
with peak_cols[1]:
    st.markdown("**Top 5 hours by calculated AQI**")
    top_hours = filtered.sort_values("aqi_cpcb", ascending=False).head(5).copy()
    date_col = pd.to_datetime(top_hours["timestamp"]).dt.strftime("%a, %d %b %H:%M")
    top_hours_frame = pd.DataFrame(
        {
            "Time (IST)": date_col,
            "Calculated AQI": top_hours["aqi_cpcb"].values,
            "Category": top_hours["aqi_cpcb"].map(aqi_category).values,
            "Dominant pollutant": top_hours["dominant_pollutant"].map(lambda p: POLLUTANT_LABELS.get(p, "—")).values,
            "PM2.5 (µg/m³)": top_hours["pm2_5"].values if "pm2_5" in top_hours else None,
        }
    )
    st.dataframe(top_hours_frame, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
section("Download reports", "Take the filtered data with you")
export_columns = ["timestamp", "city" if "city" in filtered.columns else "aqi_cpcb"]
export = filtered.copy()
export["category"] = export["aqi_cpcb"].map(aqi_category)
export["city"] = city_name
export["dominant_pollutant_label"] = export["dominant_pollutant"].map(lambda p: POLLUTANT_LABELS.get(p, "—"))
wanted = [
    "timestamp", "city", "aqi_cpcb", "category", "dominant_pollutant_label",
    *[c for c in POLLUTANT_COLUMNS if c in export.columns],
    *[c for c in WEATHER_COLUMNS if c in export.columns],
]
hourly_export = export[[c for c in wanted if c in export.columns]].rename(
    columns={
        "timestamp": "timestamp_ist",
        "city": "city",
        "aqi_cpcb": "calculated_aqi_cpcb_style",
        "category": "aqi_category",
        "dominant_pollutant_label": "dominant_pollutant",
        "pm2_5": "pm2_5_ug_m3",
        "pm10": "pm10_ug_m3",
        "nitrogen_dioxide": "no2_ug_m3",
        "sulphur_dioxide": "so2_ug_m3",
        "carbon_monoxide": "co_ug_m3",
        "ozone": "o3_ug_m3",
        "temperature_2m": "temperature_c",
        "relative_humidity_2m": "relative_humidity_pct",
        "wind_speed_10m": "wind_speed_kmh",
    }
)
daily_export = daily.copy()
daily_export.insert(1, "city", city_name)
daily_export["date"] = pd.to_datetime(daily_export["date"]).dt.strftime("%Y-%m-%d")

download_cols = st.columns(2)
with download_cols[0]:
    st.download_button(
        f"⬇️ Download hourly CSV ({len(hourly_export):,} rows)",
        data=hourly_export.to_csv(index=False).encode("utf-8"),
        file_name=f"bharat_ai_hourly_{city_name.lower().replace(' ', '_')}_{start_date}_{end_date}.csv",
        mime="text/csv",
        width="stretch",
    )
with download_cols[1]:
    st.download_button(
        f"⬇️ Download daily summary CSV ({len(daily_export):,} rows)",
        data=daily_export.to_csv(index=False).encode("utf-8"),
        file_name=f"bharat_ai_daily_{city_name.lower().replace(' ', '_')}_{start_date}_{end_date}.csv",
        mime="text/csv",
        width="stretch",
    )
st.caption(
    "CSV files include only observed data (no forecasts) with clear units: concentrations in µg/m³, AQI as the calculated CPCB-style index, "
    "weather from Open-Meteo. Timestamps are local IST without UTC offset."
)

source_banner(meta)
render_footer()
