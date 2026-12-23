"""Cached data access and reusable HTML/UI components for Bharat AI pages."""

from __future__ import annotations

import html
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from config.settings import (
    API_ATTRIBUTION,
    API_SOURCE_NAME,
    CACHE_TTL_SECONDS,
    CITIES,
    MODEL_PATH,
    POLLUTANT_COLUMNS,
    ROOT_DIR,
)
from src.data_loader import (
    DataSourceError,
    fetch_multi_city_bundles,
    load_city_bundle,
)
from src.forecasting import (
    ForecastError,
    ModelNotFoundError,
    backtest_recent,
    generate_forecast,
    load_artifact,
    summarize_forecast,
)
from src.preprocessing import (
    AQI_COLORS,
    POLLUTANT_LABELS,
    POLLUTANT_UNITS,
    aqi_category,
    data_freshness,
)

# ---------------------------------------------------------------------------
# Formatting constants
# ---------------------------------------------------------------------------
AQI_GAUGE_SEGMENTS = [
    ("Good", 0, 50, "#22c55e"),
    ("Satisfactory", 51, 100, "#84cc16"),
    ("Moderate", 101, 200, "#facc15"),
    ("Poor", 201, 300, "#fb923c"),
    ("Very Poor", 301, 400, "#ef4444"),
    ("Severe", 401, 500, "#b91c1c"),
]

IS_COLOR = "#34d8a4"


def esc(value: Any) -> str:
    """HTML-escape any value before inserting it into custom markup."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def now_ist() -> pd.Timestamp:
    """Current Indian Standard Time as a naive timestamp (matching API data)."""
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)


def category_color(aqi: Any) -> str:
    return AQI_COLORS.get(aqi_category(aqi), "#64748b")


def fmt_num(value: Any, digits: int = 1, fallback: str = "—") -> str:
    try:
        number = float(value)
        if not np.isfinite(number):
            return fallback
        return f"{number:,.{digits}f}"
    except (TypeError, ValueError):
        return fallback


def fmt_time(value: Any, pattern: str = "%d %b, %H:%M") -> str:
    try:
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return "—"
        return ts.strftime(pattern)
    except Exception:  # noqa: BLE001
        return "—"


def freshness_now(timestamp: Any) -> dict[str, Any]:
    return data_freshness(timestamp, reference_time=now_ist())


def artifact_version() -> str:
    """Cache-busting key: changes whenever the saved model file changes."""
    try:
        return f"{MODEL_PATH.stat().st_mtime_ns}-{MODEL_PATH.stat().st_size}"
    except OSError:
        return "missing"


def page_path(relative: str) -> str:
    """Absolute path to a page file, so ``st.page_link`` does not depend on cwd."""
    return str((ROOT_DIR / relative).resolve())


def link_to_page(relative: str, label: str, icon: str | None = None, **kwargs: Any) -> None:
    """Render ``st.page_link`` to another page in the app.

    Page links need the multipage registry that exists when the app is started
    with ``streamlit run app.py``. If a single page file is launched directly as
    its own entrypoint, Streamlit cannot resolve sibling pages; instead of
    crashing we show a short hint to run the full app.
    """
    from streamlit.errors import StreamlitPageNotFoundError

    try:
        st.page_link(page_path(relative), label=label, icon=icon, **kwargs)
    except StreamlitPageNotFoundError:
        st.caption(f"{label} — start the full app with `streamlit run app.py` to use page links.")


# ---------------------------------------------------------------------------
# Cached data layer
# ---------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_bundle_cached(city: str, past_days: int = 92, forecast_days: int = 7) -> dict[str, Any]:
    """Cached live + historical bundle for one city (raises on API failure)."""
    return load_city_bundle(city, past_days=past_days, forecast_days=forecast_days)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_multi_city_cached(
    city_names: tuple[str, ...],
    past_days: int = 2,
    forecast_days: int = 1,
) -> dict[str, dict[str, Any]]:
    """Cached bundles for several cities; failures are returned per-city."""
    return fetch_multi_city_bundles(
        list(city_names), past_days=past_days, forecast_days=forecast_days
    )


@st.cache_resource(show_spinner=False)
def load_artifact_cached(version: str = "v1") -> dict[str, Any]:
    """Load the trained model artifact once per process (cache keyed by version)."""
    del version  # only used as a cache key
    return load_artifact(MODEL_PATH)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def get_forecast_cached(
    city: str,
    horizon_hours: int,
    past_days: int,
    forecast_days: int,
    version: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch a live bundle and return (forecast frame, deterministic summary)."""
    bundle = load_bundle_cached(city, past_days, forecast_days)
    artifact = load_artifact_cached(version)
    forecast = generate_forecast(bundle, artifact, horizon_hours=horizon_hours)
    current = bundle.get("current") or {}
    summary = summarize_forecast(forecast, current.get("aqi_cpcb"))
    return forecast, summary


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def get_backtest_cached(
    city: str,
    hours: int,
    past_days: int,
    forecast_days: int,
    version: str,
) -> pd.DataFrame:
    """Backtest the model against recent actual observations for one city."""
    bundle = load_bundle_cached(city, past_days, forecast_days)
    artifact = load_artifact_cached(version)
    return backtest_recent(bundle, artifact, hours=hours)


# ---------------------------------------------------------------------------
# Error display
# ---------------------------------------------------------------------------
def show_data_error(exc: Exception, city: str | None = None) -> None:
    """Show a friendly, honest error message in place of fabricated data."""
    if isinstance(exc, DataSourceError):
        st.error(
            "**Live data is unavailable right now.** "
            + str(exc)
            + " No demo values have been substituted. Check your internet connection and use the "
            "sidebar **Refresh live data** button to try again."
        )
    elif isinstance(exc, ModelNotFoundError):
        st.warning("**No trained model is available yet.** " + str(exc))
        st.code(
            ".\\.venv\\Scripts\\activate\n"
            "python -m src.train_model --download\n"
            ".\\run_app.ps1",
            language="powershell",
        )
    elif isinstance(exc, ForecastError):
        st.warning("**Forecast unavailable for this session.** " + str(exc))
    else:
        st.error(f"**Unexpected error:** {type(exc).__name__}: {exc}")
    if city:
        st.caption(f"Requested city: {city}")


def clear_data_caches() -> None:
    load_bundle_cached.clear()
    load_multi_city_cached.clear()
    get_forecast_cached.clear()
    get_backtest_cached.clear()


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
def city_selector(
    key: str = "city",
    label: str = "Select a city",
    default_city: str | None = None,
) -> str:
    """Sidebar selector for preset cities plus optional geocoded Indian cities."""
    options = list(CITIES.keys()) + ["Other Indian city…"]
    other_option = options[-1]
    stored = st.session_state.get("selected_city")
    preferred = default_city or stored
    preset_key = f"{key}_preset"
    custom_key = f"{key}_custom"

    if preset_key not in st.session_state:
        if preferred in CITIES:
            st.session_state[preset_key] = preferred
        elif preferred:
            st.session_state[preset_key] = other_option
            st.session_state.setdefault(custom_key, str(preferred))
        else:
            st.session_state[preset_key] = "Indore"

    choice = st.sidebar.selectbox(label, options, key=preset_key)
    if choice == other_option:
        typed = st.sidebar.text_input(
            "Indian city name", key=custom_key, placeholder="e.g. Surat, Patna, Varanasi"
        ).strip()
        selected = typed if typed else "Indore"
        if not typed:
            st.sidebar.caption("Enter a city name to fetch its live air quality.")
    else:
        selected = choice

    st.session_state["selected_city"] = selected
    return selected


def refresh_button() -> None:
    """Sidebar button to drop cached API responses and refetch live data."""
    if st.sidebar.button("⟳ Refresh live data", use_container_width=True, key="refresh_live_data"):
        clear_data_caches()
        st.rerun()


# ---------------------------------------------------------------------------
# HTML components
# ---------------------------------------------------------------------------
def hero(eyebrow: str, title_html: str, lead: str, chips: list[tuple[str, str]] | None = None) -> None:
    chip_html = ""
    if chips:
        chip_html = '<div class="ag-chip-row">' + "".join(
            f'<span class="ag-chip">{esc(label)} <strong>{esc(value)}</strong></span>'
            for label, value in chips
        ) + "</div>"
    st.markdown(
        f"""
        <div class="ag-hero">
            <span class="ag-eyebrow"><span class="ag-live-dot"></span>{esc(eyebrow)}</span>
            <h1>{title_html}</h1>
            <p class="ag-lead">{esc(lead)}</p>
            {chip_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(kicker: str, title: str, desc: str = "") -> None:
    st.markdown(
        f"""
        <div class="ag-section">
            <div class="ag-kicker">{esc(kicker)}</div>
            <h2>{esc(title)}</h2>
            {f'<p>{esc(desc)}</p>' if desc else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def pill(text: Any, color: str | None = None, soft: bool = False) -> str:
    if soft:
        return f'<span class="ag-pill soft">{esc(text)}</span>'
    return f'<span class="ag-pill" style="--pill-color:{esc(color or IS_COLOR)}">{esc(text)}</span>'


def stat_card(label: str, value: Any, unit: str = "", note: str = "", color: str | None = None) -> str:
    return f"""
    <div class="ag-stat" style="--stat-color:{esc(color or IS_COLOR)}">
        <div class="ag-stat-label">{esc(label)}</div>
        <div class="ag-stat-value">{esc(value)}{f'<span class="ag-stat-unit">{esc(unit)}</span>' if unit else ''}</div>
        {f'<div class="ag-stat-note">{note}</div>' if note else ''}
    </div>
    """


def stat_grid(cards: list[dict[str, Any]]) -> None:
    """Render a responsive grid of stat cards. ``note`` is treated as trusted HTML."""
    html_cards = "".join(
        stat_card(
            card.get("label", ""),
            card.get("value", "—"),
            card.get("unit", ""),
            card.get("note", ""),
            card.get("color"),
        )
        for card in cards
    )
    st.markdown(f'<div class="ag-grid cols-4">{html_cards}</div>', unsafe_allow_html=True)


def card(title: str, body_html: str) -> str:
    return f'<div class="ag-card"><h3>{esc(title)}</h3><p>{body_html}</p></div>'


def card_grid(cards: list[tuple[str, str]], cols: int = 3) -> None:
    html_cards = "".join(card(title, body) for title, body in cards)
    st.markdown(f'<div class="ag-grid cols-{cols}">{html_cards}</div>', unsafe_allow_html=True)


def steps(items: list[tuple[str, str]]) -> None:
    html_steps = "".join(
        f'<div class="ag-step"><div class="ag-step-num">{index:02d}</div><h4>{esc(title)}</h4><p>{esc(body)}</p></div>'
        for index, (title, body) in enumerate(items, start=1)
    )
    st.markdown(f'<div class="ag-steps">{html_steps}</div>', unsafe_allow_html=True)


def aqi_gauge_card(
    city: str,
    state: str,
    aqi: Any,
    category: str | None,
    meta_html: str,
    timestamp_html: str = "",
) -> None:
    """Large current-AQI card with a CPCB category scale marker.

    ``meta_html`` and ``timestamp_html`` are trusted HTML fragments assembled
    from escaped values by the caller.
    """
    if aqi is None or (isinstance(aqi, float) and not np.isfinite(aqi)):
        number = "—"
        category_label = "No data"
        marker_left = 0.0
        marker_color = "#64748b"
    else:
        value = float(np.clip(float(aqi), 0, 500))
        number = f"{value:.0f}"
        category_label = category or aqi_category(value)
        marker_left = value / 500.0 * 100.0
        marker_color = AQI_COLORS.get(category_label, IS_COLOR)

    # Segment widths use AQI band widths (50, 50, 100, 100, 100, 100) out of 500.
    segments = "".join(
        f'<span style="width:{(up - low) / 500.0 * 100:.0f}%;background:{color}"></span>'
        for _, low, up, color in AQI_GAUGE_SEGMENTS
    )
    labels = "".join(f"<span>{esc(name)}</span>" for name, *_ in AQI_GAUGE_SEGMENTS)

    st.markdown(
        f"""
        <div class="ag-aqi-card">
            <div class="ag-aqi-top">
                <div>
                    <div class="ag-aqi-city">Calculated AQI · <strong>{esc(city)}{', ' + esc(state) if state else ''}</strong></div>
                    <div class="ag-aqi-number-row">
                        <div class="ag-aqi-number">{esc(number)}<small>/ 500</small></div>
                        {pill(category_label, marker_color)}
                    </div>
                </div>
                <div style="text-align:right;color:#94aead;font-size:12.5px;line-height:1.9;">
                    {f'<div>{timestamp_html}</div>' if timestamp_html else ''}
                    <div>CPCB-style category</div>
                </div>
            </div>
            <div class="ag-scale">
                <div class="ag-scale-track">{segments}</div>
                <div class="ag-scale-marker" style="--marker-left:{marker_left:.2f}%;--marker-color:{marker_color}"><i></i></div>
                <div class="ag-scale-labels">{labels}</div>
            </div>
            <div class="ag-aqi-meta">{meta_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def source_banner(meta: dict[str, Any], extra_html: str = "") -> None:
    """Consistent source attribution and freshness block."""
    fetched = fmt_time(meta.get("anchor_time"), "%d %b %Y, %H:%M")
    current_time = fmt_time(meta.get("current_time"), "%d %b %Y, %H:%M")
    source = meta.get("air_quality_source") or API_SOURCE_NAME
    st.markdown(
        f"""
        <div class="ag-source">
            <strong>Data source:</strong> {esc(source)} + {esc(meta.get('weather_source', 'Open-Meteo Weather Forecast API'))}.
            <strong>Latest API reading:</strong> {esc(current_time)} IST · <strong>Forecast anchor hour:</strong> {esc(fetched)} IST.<br>
            <strong>Attribution:</strong> {esc(API_ATTRIBUTION)}{(' ' + extra_html) if extra_html else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def pollutant_aqi_meta(current: dict[str, Any], api_current: dict[str, Any] | None = None) -> str:
    """One-line explanation of how the current calculated AQI was produced."""
    dominant = current.get("dominant_pollutant")
    dominant_label = POLLUTANT_LABELS.get(dominant, "—") if dominant else "—"
    used = int(current.get("aqi_pollutants_used") or 0)
    sub_value = current.get(f"sub_{dominant}") if dominant else None
    sub_text = f" (sub-index {fmt_num(sub_value, 0)})" if sub_value is not None else ""
    return (
        f"Dominant pollutant: <strong>{esc(dominant_label)}</strong>{esc(sub_text)} · "
        f"{esc(used)} pollutant sub-indices used. AQI is the maximum CPCB sub-index from trailing "
        "24-hour averages (PM2.5, PM10, NO₂, SO₂) and 8-hour averages (CO, O₃)."
    )


def freshness_badge(timestamp: Any) -> str:
    info = freshness_now(timestamp)
    color = {"Fresh": "#22c55e", "Delayed": "#fbbf24", "Stale": "#f87171"}.get(info["status"], "#64748b")
    return pill(f"{(info['status'])} · {info['age_label']}", color)


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------
def pollutant_frame(row: dict[str, Any]) -> pd.DataFrame:
    """Latest pollutant concentrations and sub-indices as a tidy table."""
    records = []
    for pollutant in POLLUTANT_COLUMNS:
        records.append(
            {
                "Pollutant": POLLUTANT_LABELS[pollutant],
                "Concentration": row.get(pollutant),
                "Unit": POLLUTANT_UNITS[pollutant],
                "CPCB sub-index": row.get(f"sub_{pollutant}"),
                "Averaging window": "8-hour" if pollutant in {"carbon_monoxide", "ozone"} else "24-hour",
            }
        )
    return pd.DataFrame(records)


def category_from_aqi(aqi: Any) -> str:
    return aqi_category(aqi)


HEALTH_GUIDANCE = {
    "Good": "Air quality is good. Normal outdoor activity is fine for most people. Keep checking the forecast if you have respiratory sensitivities.",
    "Satisfactory": "Air quality is acceptable for most people. Very sensitive individuals may notice mild effects during long or intense outdoor activity; consider lighter outdoor exercise if you feel discomfort.",
    "Moderate": "Sensitive groups (children, older adults, people with asthma, heart or lung conditions) should reduce prolonged or heavy outdoor exertion. Others can continue normal activity but watch for symptoms.",
    "Poor": "Sensitive groups should avoid prolonged outdoor exertion and stay indoors where possible. Everyone should reduce heavy outdoor activity, especially near traffic during rush hours.",
    "Very Poor": "Avoid outdoor exertion. Keep windows closed, use a well-fitting N95/FFP2 mask if going outside, and run a HEPA air purifier indoors if available. Sensitive groups should stay indoors.",
    "Severe": "Health emergency for sensitive groups. Avoid all outdoor physical activity, seal gaps or ventilate with filtered air indoors, and seek medical advice if you develop breathing difficulty or chest discomfort.",
    "No data": "Not enough data is available to give category-specific guidance.",
}


def health_guidance(category: str | None) -> str:
    return HEALTH_GUIDANCE.get(category or "No data", HEALTH_GUIDANCE["No data"])


def date_defaults(history: pd.DataFrame, days: int = 30) -> tuple[date, date]:
    """Default date range for the historical page based on actual data."""
    actual = history.dropna(subset=["aqi_cpcb"]) if "aqi_cpcb" in history else history
    if actual.empty:
        today = now_ist().date()
        return today, today
    end = pd.Timestamp(actual["timestamp"].max()).date()
    start = max(pd.Timestamp(actual["timestamp"].min()).date(), (pd.Timestamp(end) - pd.Timedelta(days=days - 1)).date())
    return start, end
