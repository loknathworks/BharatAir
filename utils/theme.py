"""Visual theme and shared page setup for Bharat AI.

The app uses Streamlit's native components and navigation, styled with a
modern environmental-technology theme: dark navy backgrounds, deep green
accents, rounded glass-like cards, and lightweight motion that never hides
content or replays on Streamlit reruns.
"""

from __future__ import annotations

import streamlit as st

from config.settings import APP_NAME, APP_TAGLINE, APP_VERSION, API_SOURCE_NAME

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@500;600;700;800&display=swap');

:root {
    --ag-bg: #07131c;
    --ag-bg-2: #0a1d27;
    --ag-panel: rgba(16, 40, 52, 0.78);
    --ag-panel-solid: #0f2733;
    --ag-panel-soft: rgba(20, 52, 62, 0.55);
    --ag-border: rgba(148, 210, 194, 0.16);
    --ag-border-strong: rgba(52, 216, 164, 0.42);
    --ag-text: #e9f4f0;
    --ag-muted: #94aead;
    --ag-green: #34d8a4;
    --ag-green-deep: #0e9f7a;
    --ag-teal: #67e8f9;
    --ag-amber: #fbbf24;
    --ag-red: #f87171;
    --ag-radius: 18px;
    --ag-shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
}

html, body, [class*="css"] {
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

.stApp {
    background:
        radial-gradient(1100px 600px at 88% -8%, rgba(20, 184, 120, 0.20), transparent 60%),
        radial-gradient(900px 500px at -10% 22%, rgba(30, 90, 130, 0.22), transparent 60%),
        linear-gradient(180deg, #07131c 0%, #081a24 48%, #07151e 100%);
    color: var(--ag-text);
}

[data-testid="stHeader"] {
    background: rgba(7, 19, 28, 0.55);
    backdrop-filter: blur(8px);
}

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 4rem;
    max-width: 1280px;
}

h1, h2, h3, .ag-hero h1, .ag-brand {
    font-family: 'Sora', 'Inter', sans-serif !important;
    letter-spacing: -0.02em;
}

h1 { color: var(--ag-text) !important; font-weight: 700 !important; }
h2, h3 { color: #eef8f5 !important; }
p, li, label, span { color: inherit; }
a { color: var(--ag-green); }

/* ---------------- Sidebar ---------------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081924 0%, #0a202b 100%);
    border-right: 1px solid var(--ag-border);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
[data-testid="stSidebarNav"] { padding-top: 0.4rem; }
[data-testid="stSidebarNav"] a {
    border-radius: 12px;
    margin: 2px 10px;
    padding: 8px 12px;
    transition: background 0.18s ease, transform 0.18s ease;
}
[data-testid="stSidebarNav"] a:hover {
    background: rgba(52, 216, 164, 0.10);
    transform: translateX(2px);
}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: linear-gradient(90deg, rgba(52, 216, 164, 0.20), rgba(52, 216, 164, 0.04));
    border-left: 3px solid var(--ag-green);
}
[data-testid="stSidebar"] hr { border-color: var(--ag-border); }

.ag-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px 6px 14px 6px;
    border-bottom: 1px solid var(--ag-border);
    margin-bottom: 10px;
}
.ag-sidebar-mark {
    width: 38px; height: 38px; flex: 0 0 38px;
    display: grid; place-items: center;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(52, 216, 164, 0.28), rgba(103, 232, 249, 0.12));
    border: 1px solid var(--ag-border-strong);
    color: var(--ag-green);
    font-size: 19px;
    box-shadow: 0 0 22px rgba(52, 216, 164, 0.28);
}
.ag-sidebar-brand .ag-brand { font-size: 18px; font-weight: 700; line-height: 1.1; color: var(--ag-text); }
.ag-sidebar-brand .ag-brand small { display: block; font-family: 'Inter', sans-serif; font-size: 11px; font-weight: 500; letter-spacing: 0.07em; text-transform: uppercase; color: var(--ag-muted); margin-top: 3px; }

.ag-sidebar-note {
    margin: 12px 6px 0;
    padding: 11px 12px;
    border-radius: 14px;
    background: rgba(52, 216, 164, 0.07);
    border: 1px solid var(--ag-border);
    color: var(--ag-muted);
    font-size: 12px;
    line-height: 1.55;
}
.ag-sidebar-note strong { color: #cdeee4; font-weight: 600; }

/* ---------------- Hero ---------------- */
.ag-hero {
    position: relative;
    overflow: hidden;
    border-radius: 26px;
    padding: clamp(22px, 4vw, 44px);
    margin-bottom: 22px;
    background:
        radial-gradient(600px 260px at 92% 8%, rgba(52, 216, 164, 0.26), transparent 65%),
        radial-gradient(460px 260px at 4% 100%, rgba(45, 125, 170, 0.28), transparent 65%),
        linear-gradient(135deg, #0c2431 0%, #0a1c27 55%, #0b2a2b 100%);
    border: 1px solid var(--ag-border);
    box-shadow: var(--ag-shadow);
}
.ag-hero::after {
    content: "";
    position: absolute;
    width: 420px; height: 420px;
    right: -140px; top: -180px;
    border-radius: 50%;
    border: 1px solid rgba(52, 216, 164, 0.22);
    box-shadow: 0 0 0 38px rgba(52, 216, 164, 0.045), 0 0 0 86px rgba(52, 216, 164, 0.03);
    pointer-events: none;
}
.ag-eyebrow {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(52, 216, 164, 0.12);
    border: 1px solid var(--ag-border-strong);
    color: #b8f5e0;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.ag-live-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--ag-green);
    box-shadow: 0 0 0 0 rgba(52, 216, 164, 0.7);
    animation: agPulse 2s infinite;
}
.ag-hero h1 {
    font-size: clamp(30px, 5vw, 54px);
    line-height: 1.04;
    margin: 16px 0 12px;
    color: #f4fbf8 !important;
    font-weight: 800 !important;
}
.ag-hero h1 .ag-accent {
    background: linear-gradient(90deg, #34d8a4, #7ef0c8 55%, #67e8f9);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}
.ag-hero p.ag-lead {
    color: #bfd5d3;
    font-size: clamp(14px, 1.5vw, 17px);
    line-height: 1.65;
    max-width: 720px;
    margin: 0 0 18px;
}
.ag-chip-row { display: flex; flex-wrap: wrap; gap: 8px; position: relative; z-index: 1; }
.ag-chip {
    padding: 7px 12px;
    border-radius: 10px;
    background: rgba(7, 19, 28, 0.55);
    border: 1px solid var(--ag-border);
    color: #cfe6e0;
    font-size: 12.5px;
    font-weight: 500;
}
.ag-chip strong { color: var(--ag-green); font-weight: 600; }

/* ---------------- Section headings ---------------- */
.ag-section { margin: 26px 0 12px; }
.ag-section .ag-kicker {
    font-size: 11.5px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;
    color: var(--ag-green);
}
.ag-section h2 {
    font-size: clamp(20px, 2.4vw, 27px);
    margin: 4px 0 4px;
    font-weight: 700 !important;
}
.ag-section p { color: var(--ag-muted); font-size: 14px; margin: 0; max-width: 820px; line-height: 1.55; }

/* ---------------- Cards ---------------- */
.ag-card {
    background: linear-gradient(160deg, rgba(18, 46, 58, 0.86), rgba(11, 30, 41, 0.88));
    border: 1px solid var(--ag-border);
    border-radius: var(--ag-radius);
    padding: 20px 22px;
    box-shadow: 0 10px 34px rgba(0, 0, 0, 0.22);
    height: 100%;
}
.ag-card h3 { font-size: 16px; margin: 0 0 8px; font-weight: 600; }
.ag-card p { color: var(--ag-muted); font-size: 13.5px; line-height: 1.6; margin: 0; }
.ag-card p strong { color: #d9eee8; }
.ag-card .ag-number { font-family: 'Sora', sans-serif; font-size: 28px; font-weight: 700; color: #f1fbf7; line-height: 1.1; }

.ag-grid { display: grid; gap: 14px; }
.ag-grid.cols-2 { grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
.ag-grid.cols-3 { grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); }
.ag-grid.cols-4 { grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); }

.ag-stat {
    background: linear-gradient(165deg, rgba(18, 46, 58, 0.86), rgba(10, 28, 39, 0.9));
    border: 1px solid var(--ag-border);
    border-radius: 16px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
}
.ag-stat::before {
    content: "";
    position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
    background: var(--stat-color, var(--ag-green));
    opacity: 0.9;
}
.ag-stat .ag-stat-label {
    color: var(--ag-muted);
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.ag-stat .ag-stat-value {
    font-family: 'Sora', sans-serif;
    font-size: clamp(22px, 2.6vw, 30px);
    font-weight: 700;
    color: #f4fbf8;
    margin-top: 6px;
    line-height: 1.1;
}
.ag-stat .ag-stat-unit { font-size: 13px; color: var(--ag-muted); font-weight: 500; margin-left: 4px; }
.ag-stat .ag-stat-note { font-size: 12px; color: var(--ag-muted); margin-top: 6px; line-height: 1.45; }

.ag-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: #07131c;
    background: var(--pill-color, var(--ag-green));
    white-space: nowrap;
}
.ag-pill.soft {
    background: rgba(52, 216, 164, 0.12);
    color: #a7f3d8;
    border: 1px solid var(--ag-border-strong);
    font-weight: 600;
}

/* ---------------- AQI gauge card ---------------- */
.ag-aqi-card {
    background:
        radial-gradient(420px 220px at 92% 4%, rgba(52, 216, 164, 0.16), transparent 65%),
        linear-gradient(160deg, rgba(18, 46, 58, 0.9), rgba(9, 27, 38, 0.94));
    border: 1px solid var(--ag-border);
    border-radius: 22px;
    padding: 24px 26px;
    box-shadow: var(--ag-shadow);
}
.ag-aqi-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 14px; }
.ag-aqi-city { font-size: 13px; color: var(--ag-muted); font-weight: 600; letter-spacing: 0.07em; text-transform: uppercase; }
.ag-aqi-city strong { color: #eaf7f3; }
.ag-aqi-number-row { display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; margin-top: 8px; }
.ag-aqi-number {
    font-family: 'Sora', sans-serif;
    font-size: clamp(50px, 8vw, 78px);
    font-weight: 800;
    line-height: 1;
    color: #f6fcfa;
    letter-spacing: -0.03em;
}
.ag-aqi-number small { font-size: 14px; color: var(--ag-muted); font-weight: 500; letter-spacing: 0; margin-left: 4px; }
.ag-aqi-meta { color: var(--ag-muted); font-size: 13px; margin-top: 10px; line-height: 1.55; }
.ag-aqi-meta strong { color: #d5ede6; font-weight: 600; }
.ag-scale { margin-top: 20px; position: relative; padding-top: 20px; }
.ag-scale-track {
    display: flex; height: 10px; border-radius: 999px; overflow: hidden;
    box-shadow: inset 0 0 0 1px rgba(255,255,255,0.06);
}
.ag-scale-track span { height: 100%; }
.ag-scale-marker {
    position: absolute;
    top: 12px;
    left: var(--marker-left, 0%);
    transform: translateX(-50%);
    display: flex; flex-direction: column; align-items: center;
    /* One-shot sweep from 0 to the current AQI position. No `to` keyframe, so
       the animation ends on the real `left` value even after re-renders. */
    animation: agMarkerSweep 0.85s cubic-bezier(0.22, 1, 0.36, 1) both;
    will-change: left;
}
.ag-scale-marker i {
    width: 14px; height: 14px; border-radius: 50%;
    background: #ffffff;
    border: 3px solid var(--marker-color, var(--ag-green));
    box-shadow: 0 0 16px var(--marker-color, var(--ag-green));
    display: block;
    animation: agMarkerPulse 2.6s ease-in-out infinite;
}
.ag-scale-labels { display: flex; justify-content: space-between; margin-top: 10px; color: var(--ag-muted); font-size: 11px; }

/* ---------------- Source / footer ---------------- */
.ag-source {
    margin-top: 18px;
    padding: 14px 16px;
    border-radius: 14px;
    background: rgba(10, 28, 39, 0.7);
    border: 1px dashed var(--ag-border);
    color: var(--ag-muted);
    font-size: 12.5px;
    line-height: 1.65;
}
.ag-source strong { color: #cfe9e2; }
.ag-source a { color: var(--ag-green); }
.ag-footer {
    margin-top: 36px;
    padding-top: 16px;
    border-top: 1px solid var(--ag-border);
    color: #708b8a;
    font-size: 12px;
    line-height: 1.6;
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
}

.ag-steps { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); }
.ag-step {
    background: rgba(13, 36, 47, 0.72);
    border: 1px solid var(--ag-border);
    border-radius: 16px;
    padding: 16px;
}
.ag-step .ag-step-num {
    width: 30px; height: 30px; border-radius: 10px;
    display: grid; place-items: center;
    background: rgba(52, 216, 164, 0.14);
    border: 1px solid var(--ag-border-strong);
    color: var(--ag-green);
    font-weight: 700; font-size: 13px;
    margin-bottom: 10px;
}
.ag-step h4 { margin: 0 0 5px; font-size: 14.5px; color: #edf8f5; font-family: 'Sora', sans-serif; font-weight: 600; }
.ag-step p { margin: 0; color: var(--ag-muted); font-size: 12.5px; line-height: 1.55; }

/* ---------------- Streamlit widgets ---------------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: 12px;
    border: 1px solid var(--ag-border-strong);
    background: rgba(52, 216, 164, 0.10);
    color: #d8f7ee;
    font-weight: 600;
    transition: transform 0.16s ease, background 0.16s ease, box-shadow 0.16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
    background: rgba(52, 216, 164, 0.20);
    border-color: var(--ag-green);
    color: #f2fffb;
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(52, 216, 164, 0.16);
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(135deg, #34d8a4, #10a37c);
    color: #04130f;
    border: none;
}
.stButton > button[kind="primary"]:hover { color: #04130f; background: linear-gradient(135deg, #4be5b4, #16b58b); }

[data-baseweb="select"] > div,
.stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea {
    background: rgba(10, 28, 39, 0.75) !important;
    border-color: var(--ag-border) !important;
    color: var(--ag-text) !important;
    border-radius: 12px !important;
}
[data-baseweb="select"] > div { border-radius: 12px !important; }
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label { color: #d5e8e3 !important; }

.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--ag-border); }
.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    color: var(--ag-muted);
    font-weight: 600;
    padding: 8px 14px;
}
.stTabs [aria-selected="true"] { color: var(--ag-green) !important; background: rgba(52, 216, 164, 0.08); }

[data-testid="stExpander"] {
    border: 1px solid var(--ag-border);
    border-radius: 14px;
    background: rgba(10, 28, 39, 0.55);
    overflow: hidden;
}
[data-testid="stExpander"] summary { color: #d9ede8; font-weight: 600; }

[data-testid="stMetric"] {
    background: linear-gradient(165deg, rgba(18, 46, 58, 0.86), rgba(10, 28, 39, 0.9));
    border: 1px solid var(--ag-border);
    border-radius: 16px;
    padding: 14px 16px;
}
[data-testid="stMetricLabel"] { color: var(--ag-muted) !important; }
[data-testid="stMetricValue"] { color: #f2fbf8 !important; font-family: 'Sora', sans-serif; }

[data-testid="stDataFrame"] { border: 1px solid var(--ag-border); border-radius: 14px; overflow: hidden; }

[data-testid="stAlert"] { border-radius: 14px; }
[data-testid="stChatMessage"] {
    background: rgba(12, 33, 44, 0.68);
    border: 1px solid var(--ag-border);
    border-radius: 16px;
    padding: 11px 15px;
    margin-bottom: 8px;
}
[data-testid="stChatInput"] textarea { color: var(--ag-text) !important; }
[data-testid="stChatInput"] {
    background: rgba(10, 28, 39, 0.9) !important;
    border: 1px solid var(--ag-border-strong) !important;
    border-radius: 16px !important;
}
[data-testid="stSpinner"] { color: var(--ag-green); }

hr { border-color: var(--ag-border) !important; }

/* AQI marker: sweep from the left edge to its real position. Only `from` is
   defined, so the end state is the element's own `left: var(--marker-left)`. */
@keyframes agMarkerSweep {
    from { left: 0%; opacity: 0.35; }
}
@keyframes agMarkerPulse {
    0%, 100% { box-shadow: 0 0 12px var(--marker-color, var(--ag-green)); }
    50% { box-shadow: 0 0 22px var(--marker-color, var(--ag-green)); }
}
@keyframes agPulse {
    0% { box-shadow: 0 0 0 0 rgba(52, 216, 164, 0.55); }
    70% { box-shadow: 0 0 0 9px rgba(52, 216, 164, 0); }
    100% { box-shadow: 0 0 0 0 rgba(52, 216, 164, 0); }
}

@media (max-width: 760px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; }
    .ag-hero { border-radius: 20px; }
    .ag-aqi-card, .ag-card { padding: 18px; }
    .ag-footer { flex-direction: column; }
}
@media (prefers-reduced-motion: reduce) {
    /* No sweep/pulse/hover motion; the marker still sits at its real value
       because `left: var(--marker-left)` is the element's base position. */
    *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
"""


def configure_page(title: str, icon: str = "🌿") -> None:
    """Set page config (must run first), inject the theme, and draw the sidebar."""
    st.set_page_config(
        page_title=f"{title} | {APP_NAME}",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    render_sidebar_brand()


def render_sidebar_brand() -> None:
    """Small brand block shown at the top of every page's sidebar."""
    st.sidebar.markdown(
        """
        <div class="ag-sidebar-brand">
            <div class="ag-sidebar-mark">✦</div>
            <div class="ag-brand">BHARAT AI<small>Air Intelligence</small></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_note(extra_html: str = "") -> None:
    """Source attribution / status note at the bottom of the sidebar."""
    st.sidebar.markdown(
        f"""
        <div class="ag-sidebar-note">
            <strong>Live data:</strong> Open-Meteo Air Quality (CAMS-based) and Weather APIs.
            AQI is calculated by Bharat AI with CPCB-style breakpoints, not an official CPCB bulletin.<br><br>
            {extra_html}
            <strong>{APP_NAME}</strong> v{APP_VERSION} · {APP_TAGLINE}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        f"""
        <div class="ag-footer">
            <span><strong>{APP_NAME}</strong> — {APP_TAGLINE}. BCA AI/ML capstone project.</span>
            <span>Data: {API_SOURCE_NAME}. Calculations, forecasts and assistant answers are for learning and decision support only.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
