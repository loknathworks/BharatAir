"""Plotly chart builders with a consistent dark environmental theme."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import AQI_COLORS, POLLUTANT_LABELS, aqi_category

FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
TEXT = "#d7e9e4"
MUTED = "#90aaa8"
GRID = "rgba(148, 210, 194, 0.10)"
GREEN = "#34d8a4"
CYAN = "#67e8f9"
AMBER = "#fbbf24"
GRAY = "#8aa3a6"
PANEL = "#0f2733"

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

AQI_BANDS = [
    (0, 50, "Good", "rgba(34, 197, 94, 0.10)"),
    (50, 100, "Satisfactory", "rgba(132, 204, 22, 0.09)"),
    (100, 200, "Moderate", "rgba(250, 204, 21, 0.09)"),
    (200, 300, "Poor", "rgba(251, 146, 60, 0.10)"),
    (300, 400, "Very Poor", "rgba(239, 68, 68, 0.10)"),
    (400, 500, "Severe", "rgba(185, 28, 28, 0.14)"),
]


def _style(fig: go.Figure, title: str | None = None, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title or "",
            font=dict(family=FONT, size=15, color="#eef8f5"),
            x=0,
            xanchor="left",
        )
        if title
        else None,
        height=height,
        margin=dict(l=8, r=8, t=52 if title else 18, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=TEXT),
        hoverlabel=dict(bgcolor="#0c2230", bordercolor="rgba(148,210,194,0.3)", font=dict(color=TEXT, family=FONT, size=12)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)", font=dict(size=11.5, color=MUTED)),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(148,210,194,0.15)", tickfont=dict(color=MUTED, size=11))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(148,210,194,0)", tickfont=dict(color=MUTED, size=11))
    return fig


def show_chart(fig: go.Figure, key: str | None = None) -> None:
    """Render a Plotly chart full-width with a consistent config."""
    try:
        st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG, key=key)
    except TypeError:  # older Streamlit without the width argument
        st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOTLY_CONFIG, key=key)


def _add_aqi_bands(fig: go.Figure, upper: float = 300) -> None:
    for low, high, name, color in AQI_BANDS:
        if low >= upper:
            break
        fig.add_hrect(
            y0=low,
            y1=min(high, upper),
            fillcolor=color,
            line_width=0,
            layer="below",
            annotation_text=name,
            annotation_position="top left",
            annotation_font=dict(size=10, color="rgba(215,233,228,0.55)"),
        )


def _category_marker_colors(values: pd.Series) -> list[str]:
    return [AQI_COLORS.get(aqi_category(value), GRAY) if pd.notna(value) else GRAY for value in values]


# ---------------------------------------------------------------------------
# Live / dashboard charts
# ---------------------------------------------------------------------------
def aqi_trend_with_forecast(
    history: pd.DataFrame,
    forecast: pd.DataFrame | None = None,
    past_hours: int = 72,
    title: str = "AQI trend and forecast",
) -> go.Figure:
    """Observed calculated AQI (recent hours) plus optional model forecast with band."""
    fig = go.Figure()
    actual = (
        history.loc[history["aqi_cpcb"].notna(), ["timestamp", "aqi_cpcb"]]
        .sort_values("timestamp")
        .tail(past_hours)
    )
    if not actual.empty:
        fig.add_trace(
            go.Scatter(
                x=actual["timestamp"],
                y=actual["aqi_cpcb"],
                mode="lines",
                name="Observed · calculated AQI",
                line=dict(color=GREEN, width=2.6, shape="spline", smoothing=0.6),
                fill="tozeroy",
                fillcolor="rgba(52, 216, 164, 0.08)",
                hovertemplate="%{x|%d %b, %H:%M}<br>Observed AQI %{y:.0f}<extra></extra>",
            )
        )

    if forecast is not None and not forecast.empty:
        origin = pd.Timestamp(forecast["origin_time"].iloc[0]) if "origin_time" in forecast else None
        if not actual.empty and origin is not None:
            last = actual.iloc[-1]
            bridge = pd.DataFrame(
                {
                    "timestamp": [last["timestamp"], origin],
                    "aqi_predicted": [last["aqi_cpcb"], last["aqi_cpcb"]],
                    "lower_95": [last["aqi_cpcb"], last["aqi_cpcb"]],
                    "upper_95": [last["aqi_cpcb"], last["aqi_cpcb"]],
                    "category": [aqi_category(last["aqi_cpcb"]), aqi_category(last["aqi_cpcb"])],
                }
            )
            plot_frame = pd.concat([bridge, forecast], ignore_index=True)
        else:
            plot_frame = forecast.copy()

        fig.add_trace(
            go.Scatter(
                x=pd.concat([plot_frame["timestamp"], plot_frame["timestamp"][::-1]]),
                y=pd.concat([plot_frame["upper_95"], plot_frame["lower_95"][::-1]]),
                fill="toself",
                fillcolor="rgba(103, 232, 249, 0.13)",
                line=dict(color="rgba(0,0,0,0)"),
                name="95% uncertainty band",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=plot_frame["timestamp"],
                y=plot_frame["aqi_predicted"],
                mode="lines+markers",
                name="Model forecast",
                line=dict(color=CYAN, width=2.4, dash="dot"),
                marker=dict(size=6, color=_category_marker_colors(plot_frame["aqi_predicted"]), line=dict(width=1, color="#0b1e29")),
                hovertemplate="%{x|%d %b, %H:%M}<br>Forecast AQI %{y:.0f}<extra></extra>",
            )
        )
        if origin is not None:
            fig.add_vline(x=origin, line_width=1, line_dash="dash", line_color="rgba(215,233,228,0.35)")
            fig.add_annotation(
                x=origin, y=1.0, yref="paper", text="forecast origin", showarrow=False,
                font=dict(size=10.5, color=MUTED), yanchor="bottom",
            )

    fig.update_yaxes(title="AQI", rangemode="tozero", fixedrange=False)
    return _style(fig, title, height=380)


def forecast_chart(
    forecast: pd.DataFrame,
    history_actual: pd.DataFrame | None = None,
    past_hours: int = 48,
) -> go.Figure:
    """Forecast line with 95% uncertainty band and preceding observed AQI."""
    fig = go.Figure()
    if history_actual is not None and not history_actual.empty:
        tail = history_actual.sort_values("timestamp").tail(past_hours)
        fig.add_trace(
            go.Scatter(
                x=tail["timestamp"],
                y=tail["aqi_cpcb"],
                mode="lines",
                name="Observed · calculated AQI",
                line=dict(color=GREEN, width=2.4),
                hovertemplate="%{x|%d %b, %H:%M}<br>Observed AQI %{y:.0f}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast["timestamp"], forecast["timestamp"][::-1]]),
            y=pd.concat([forecast["upper_95"], forecast["lower_95"][::-1]]),
            fill="toself",
            fillcolor="rgba(103, 232, 249, 0.14)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% uncertainty band",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["timestamp"],
            y=forecast["aqi_predicted"],
            mode="lines",
            name="Model-forecast AQI",
            line=dict(color=CYAN, width=2.8),
            customdata=np.stack([forecast["lower_95"], forecast["upper_95"], forecast["category"]], axis=-1),
            hovertemplate="%{x|%d %b, %H:%M}<br>Forecast AQI %{y:.0f} (%{customdata[2]})<br>95% band %{customdata[0]:.0f}–%{customdata[1]:.0f}<extra></extra>",
        )
    )
    origin = pd.Timestamp(forecast["origin_time"].iloc[0]) if "origin_time" in forecast else None
    if origin is not None:
        fig.add_vline(x=origin, line_width=1, line_dash="dash", line_color="rgba(215,233,228,0.35)")

    # Mark 24h / 48h checkpoints when present.
    for hour, label in ((24, "24h"), (48, "48h"), (168, "7 days")):
        match = forecast[forecast["horizon_hours"] == hour]
        if not match.empty:
            row = match.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[row["timestamp"]],
                    y=[row["aqi_predicted"]],
                    mode="markers+text",
                    marker=dict(size=10, color=AQI_COLORS.get(row["category"], CYAN), line=dict(width=2, color="#0b1e29")),
                    text=[f"{label}: {row['aqi_predicted']:.0f}"],
                    textposition="top center",
                    textfont=dict(size=11, color="#e8f3ef"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    fig.update_yaxes(title="AQI", rangemode="tozero")
    return _style(fig, "AQI forecast with 95% uncertainty band", height=410)


def horizon_rmse_chart(
    horizon_rmse: list[float],
    baseline_rmse: list[float] | None = None,
    max_hours: int = 168,
) -> go.Figure:
    """Backtest RMSE by lead time: selected model vs persistence baseline."""
    fig = go.Figure()
    hours = list(range(1, min(len(horizon_rmse), max_hours) + 1))
    y = list(horizon_rmse[: len(hours)])
    if baseline_rmse:
        base = list(baseline_rmse[: len(hours)])
        fig.add_trace(
            go.Scatter(
                x=hours, y=base, mode="lines", name="Persistence baseline",
                line=dict(color=GRAY, width=2, dash="dash"),
                hovertemplate="Lead %{x}h<br>Persistence RMSE %{y:.1f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=hours, y=y, mode="lines", name="Selected model (recursive)",
            line=dict(color=GREEN, width=2.6),
            fill="tozeroy", fillcolor="rgba(52,216,164,0.08)",
            hovertemplate="Lead %{x}h<br>Model RMSE %{y:.1f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Lead time (hours)")
    fig.update_yaxes(title="Backtest RMSE (AQI points)", rangemode="tozero")
    return _style(fig, "Forecast error by lead time", height=340)


def backtest_chart(merged: pd.DataFrame) -> go.Figure:
    """Actual vs predicted AQI for a city-specific holdout backtest."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=merged["timestamp"], y=merged["aqi_actual"], mode="lines", name="Actual calculated AQI",
            line=dict(color=GREEN, width=2.4),
            hovertemplate="%{x|%d %b, %H:%M}<br>Actual %{y:.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=merged["timestamp"], y=merged["aqi_predicted"], mode="lines", name="Forecast made at origin",
            line=dict(color=CYAN, width=2.4, dash="dot"),
            hovertemplate="%{x|%d %b, %H:%M}<br>Predicted %{y:.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=merged["timestamp"],
            y=merged["abs_error"],
            name="Absolute error",
            marker=dict(color="rgba(251, 191, 36, 0.35)"),
            yaxis="y2",
            hovertemplate="%{x|%d %b, %H:%M}<br>|error| %{y:.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis2=dict(overlaying="y", side="right", showgrid=False, title="|error|", tickfont=dict(color=MUTED, size=11), range=[0, max(10.0, float(merged["abs_error"].max()) * 3)]),
        barmode="overlay",
    )
    fig.update_yaxes(title="AQI", rangemode="tozero")
    return _style(fig, "Recent holdout backtest: actual vs predicted", height=360)


# ---------------------------------------------------------------------------
# Monitoring charts
# ---------------------------------------------------------------------------
def city_comparison_chart(frame: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of current calculated AQI by city, sorted ascending."""
    data = frame.dropna(subset=["aqi"]).sort_values("aqi")
    fig = go.Figure(
        go.Bar(
            x=data["aqi"],
            y=data["city"],
            orientation="h",
            marker=dict(color=[AQI_COLORS.get(aqi_category(v), GRAY) for v in data["aqi"]], cornerradius=6),
            text=[f"{v:.0f} · {aqi_category(v)}" for v in data["aqi"]],
            textposition="outside",
            textfont=dict(size=11.5, color=TEXT),
            hovertemplate="%{y}<br>Calculated AQI %{x:.0f}<extra></extra>",
        )
    )
    max_aqi = float(data["aqi"].max()) if not data.empty else 100
    fig.update_xaxes(title="Calculated CPCB-style AQI", range=[0, max(120, max_aqi * 1.25)])
    fig.update_yaxes(showgrid=False)
    return _style(fig, "Current calculated AQI by city", height=max(340, 34 * len(data) + 90), legend=False)


def pollutant_subindex_chart(observation: dict[str, Any]) -> go.Figure:
    """CPCB sub-index for each available pollutant (comparable scale 0-500)."""
    rows = []
    for pollutant, label in POLLUTANT_LABELS.items():
        value = observation.get(f"sub_{pollutant}")
        if value is not None and np.isfinite(value):
            rows.append({"Pollutant": label, "Sub-index": float(value)})
    frame = pd.DataFrame(rows).sort_values("Sub-index")
    fig = go.Figure(
        go.Bar(
            x=frame["Sub-index"],
            y=frame["Pollutant"],
            orientation="h",
            marker=dict(color=[AQI_COLORS.get(aqi_category(v), GRAY) for v in frame["Sub-index"]], cornerradius=6),
            text=[f"{v:.0f} ({aqi_category(v)})" for v in frame["Sub-index"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=11.5),
            hovertemplate="%{y}<br>Sub-index %{x:.1f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="CPCB sub-index (0–500)", range=[0, max(120, float(frame["Sub-index"].max()) * 1.35 if not frame.empty else 150)])
    fig.update_yaxes(showgrid=False)
    return _style(fig, "Pollutant sub-indices (latest calculated AQI inputs)", height=330, legend=False)


def pollutant_concentration_chart(observation: dict[str, Any], pollutants: list[str]) -> go.Figure:
    """Bar chart of latest pollutant concentrations (CO excluded due to unit scale)."""
    names, values, units = [], [], []
    for pollutant in pollutants:
        value = observation.get(pollutant)
        if value is None or not np.isfinite(value):
            continue
        names.append(POLLUTANT_LABELS[pollutant])
        values.append(float(value))
        units.append("µg/m³")
    if not names:
        return _style(go.Figure(), "Latest pollutant concentrations", height=300, legend=False)
    colors = [GREEN if n != "PM2.5" else AMBER for n in names]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=values,
            marker=dict(color=colors, cornerradius=6, opacity=0.9),
            text=[f"{v:.1f}" for v in values],
            textposition="outside",
            textfont=dict(color=TEXT, size=11.5),
            hovertemplate="%{x}<br>%{y:.2f} µg/m³<extra></extra>",
        )
    )
    fig.update_yaxes(title="Concentration (µg/m³)")
    return _style(fig, "Latest API pollutant concentrations (µg/m³; CO shown separately)", height=330, legend=False)


# ---------------------------------------------------------------------------
# Historical charts
# ---------------------------------------------------------------------------
def history_daily_chart(daily: pd.DataFrame, title: str = "Daily average calculated AQI") -> go.Figure:
    fig = go.Figure()
    if daily.empty:
        return _style(fig, title, height=360, legend=False)
    upper = max(150.0, float(daily["aqi"].max()) * 1.12)
    _add_aqi_bands(fig, upper=upper)
    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["aqi"],
            mode="lines",
            name="Daily mean AQI",
            line=dict(color=GREEN, width=2.6, shape="spline", smoothing=0.5),
            fill="tozeroy",
            fillcolor="rgba(52,216,164,0.07)",
            hovertemplate="%{x|%d %b %Y}<br>Mean AQI %{y:.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["aqi_max"],
            mode="markers",
            name="Daily peak hour",
            marker=dict(size=5, color=[AQI_COLORS.get(aqi_category(v), GRAY) for v in daily["aqi_max"]], line=dict(width=0)),
            hovertemplate="%{x|%d %b %Y}<br>Peak hour AQI %{y:.0f}<extra></extra>",
        )
    )
    fig.update_yaxes(title="AQI", rangemode="tozero", range=[0, upper])
    return _style(fig, title, height=380)


def history_pollutant_chart(daily_pollutants: pd.DataFrame, pollutant: str) -> go.Figure:
    label = POLLUTANT_LABELS.get(pollutant, pollutant)
    fig = go.Figure(
        go.Scatter(
            x=daily_pollutants["date"],
            y=daily_pollutants[pollutant],
            mode="lines",
            name=f"{label} daily mean",
            line=dict(color=CYAN, width=2.4, shape="spline", smoothing=0.5),
            fill="tozeroy",
            fillcolor="rgba(103,232,249,0.08)",
            hovertemplate="%{x|%d %b %Y}<br>" + label + " %{y:.1f} µg/m³<extra></extra>",
        )
    )
    fig.update_yaxes(title="µg/m³", rangemode="tozero")
    return _style(fig, f"{label} daily average concentration (µg/m³)", height=340, legend=False)


def profile_bar_chart(profile: pd.DataFrame, x_column: str, x_title: str, title: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=profile[x_column].astype(str),
            y=profile["aqi"],
            marker=dict(color=[AQI_COLORS.get(aqi_category(v), GRAY) for v in profile["aqi"]], cornerradius=5),
            text=[f"{v:.0f}" for v in profile["aqi"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=10.5),
            hovertemplate=x_title + " %{x}<br>Mean AQI %{y:.1f}<extra></extra>",
        )
    )
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title="Mean calculated AQI", rangemode="tozero", range=[0, max(120, float(profile["aqi"].max()) * 1.2 if not profile.empty else 120)])
    return _style(fig, title, height=330, legend=False)


def monthly_trend_chart(monthly: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=monthly["month_label"],
            y=monthly["aqi"],
            marker=dict(color=[AQI_COLORS.get(aqi_category(v), GRAY) for v in monthly["aqi"]], cornerradius=6),
            text=[f"{v:.0f}" for v in monthly["aqi"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=11.5),
            hovertemplate="%{x}<br>Mean AQI %{y:.1f}<br>%{customdata} hourly readings<extra></extra>",
            customdata=monthly["count"],
        )
    )
    fig.update_yaxes(title="Monthly mean AQI", rangemode="tozero", range=[0, max(120, float(monthly["aqi"].max()) * 1.22 if not monthly.empty else 120)])
    return _style(fig, "Available monthly trend (92-day window)", height=330, legend=False)


# ---------------------------------------------------------------------------
# Model insight charts
# ---------------------------------------------------------------------------
def model_comparison_chart(results: list[dict[str, Any]]) -> go.Figure:
    names = [row["model"] + (" ★" if row.get("selected") else "") for row in results]
    val = [row.get("val", {}).get("rmse") if row.get("val") else None for row in results]
    test = [row.get("test", {}).get("rmse") if row.get("test") else None for row in results]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=val, name="Validation RMSE", marker=dict(color="rgba(52,216,164,0.55)", cornerradius=5), hovertemplate="%{x}<br>Validation RMSE %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Bar(x=names, y=test, name="Test RMSE", marker=dict(color="rgba(103,232,249,0.85)", cornerradius=5), hovertemplate="%{x}<br>Test RMSE %{y:.2f}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="RMSE (AQI points, one-step ahead)", rangemode="tozero")
    return _style(fig, "Model comparison — lower RMSE is better (★ selected)", height=350)


def feature_importance_chart(frame: pd.DataFrame, top_n: int = 15, title: str = "Top feature signals") -> go.Figure:
    data = frame.head(top_n).sort_values("importance_pct")
    fig = go.Figure(
        go.Bar(
            x=data["importance_pct"],
            y=data["label"],
            orientation="h",
            marker=dict(color="rgba(52,216,164,0.80)", cornerradius=5),
            text=[f"{v:.1f}%" for v in data["importance_pct"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=11),
            hovertemplate="%{y}<br>Importance %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_xaxes(title="Relative importance (%)", range=[0, max(10.0, float(data["importance_pct"].max()) * 1.22 if not data.empty else 10)])
    fig.update_yaxes(showgrid=False)
    return _style(fig, title, height=max(330, 30 * len(data) + 90), legend=False)


def shap_chart(frame: pd.DataFrame, top_n: int = 15) -> go.Figure:
    data = frame.head(top_n).sort_values("mean_abs_shap")
    fig = go.Figure(
        go.Bar(
            x=data["mean_abs_shap"],
            y=data["label"],
            orientation="h",
            marker=dict(color="rgba(103,232,249,0.80)", cornerradius=5),
            hovertemplate="%{y}<br>Mean |SHAP| %{x:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Mean |SHAP value| (AQI points)")
    fig.update_yaxes(showgrid=False)
    return _style(fig, "SHAP feature impact (mean absolute)", height=max(330, 30 * len(data) + 90), legend=False)
