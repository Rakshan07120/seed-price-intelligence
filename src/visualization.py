"""Plotly figure builders. No Streamlit calls here, so figures are testable in isolation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import PALETTE as C

FONT = "Segoe UI, system-ui, -apple-system, Helvetica, Arial, sans-serif"
TYPE_COLORS = {"Flood": "#2F6F9F", "Drought": "#C58B1E", "Heatwave": "#A8403A", "Cyclone": "#5B5F8A"}


def _style(fig: go.Figure, title: str | None = None, height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Georgia, serif", size=17, color=C["forest"])) if title else None,
        height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=60 if legend else 10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,253,246,0.9)",
        font=dict(family=FONT, color=C["ink"], size=13), hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor="#D9D1B8")
    fig.update_yaxes(gridcolor="#E8E1CA", zeroline=False)
    return fig


def forecast_chart(full: pd.DataFrame, win_start, win_end, fc, title: str, unit: str = "Price") -> go.Figure:
    fig = go.Figure()
    older = full.loc[full.index < win_start, "price"]
    inwin = full.loc[(full.index >= win_start) & (full.index <= win_end), "price"]
    if len(older):
        fig.add_scatter(x=older.index, y=older, name="Earlier history (not used for training)", mode="lines",
                        line=dict(color=C["sage"], width=2))
    fig.add_vrect(x0=win_start, x1=win_end, fillcolor=C["sage"], opacity=0.16, line_width=0, layer="below")
    fig.add_scatter(x=inwin.index, y=inwin, name="Training window (latest 36 months)", mode="lines",
                    line=dict(color=C["forest"], width=2.6))
    if fc.lower is not None and fc.upper is not None:
        fig.add_scatter(x=list(fc.dates) + list(fc.dates[::-1]), y=list(fc.upper) + list(fc.lower[::-1]), fill="toself",
                        fillcolor="rgba(210,169,75,0.25)", line=dict(width=0), name="95% interval", hoverinfo="skip")
    xs = [win_end] + list(fc.dates)
    ys = [float(inwin.iloc[-1])] + list(fc.mean)
    fig.add_scatter(x=xs, y=ys, name=f"{fc.model} forecast", mode="lines+markers",
                    line=dict(color=C["wheat"], width=3, dash="dash"), marker=dict(size=7, color=C["wheat"]),
                    hovertemplate="%{x|%b %Y}: %{y:.2f}<extra>forecast</extra>")
    fig.update_yaxes(title=unit)
    return _style(fig, title, 440)


def weather_chart(g: pd.DataFrame, state: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Monthly rainfall (mm)", "Mean temperature (°C)"))
    if "rainfall" in g and g["rainfall"].notna().any():
        fig.add_bar(x=g.index, y=g["rainfall"], marker_color=C["moss"], name="Rainfall", row=1, col=1)
    if "temperature" in g and g["temperature"].notna().any():
        fig.add_scatter(x=g.index, y=g["temperature"], mode="lines", line=dict(color=C["wheat"], width=2), name="Temperature", row=2, col=1)
    if "disaster_occurred" in g:
        ev = g[g["disaster_occurred"] == 1]
        for r, col in ((1, "rainfall"), (2, "temperature")):
            if col in g and len(ev) and g[col].notna().any():
                fig.add_scatter(x=ev.index, y=ev[col], mode="markers", name="Disaster month", showlegend=(r == 1),
                                marker=dict(color=C["alert"], size=9, symbol="diamond"), row=r, col=1)
    return _style(fig, f"Weather and disasters: {state}", 480)


def disaster_timeline(events: pd.DataFrame) -> go.Figure:
    """events: index date, columns state, disaster_type, disaster_severity."""
    fig = go.Figure()
    for typ, g in events.groupby("disaster_type"):
        fig.add_scatter(x=g.index, y=g["state"], mode="markers", name=str(typ),
                        marker=dict(size=8 + 5 * g["disaster_severity"].fillna(1).clip(1, 5), color=TYPE_COLORS.get(typ, C["muted"]),
                                    opacity=0.8, line=dict(color="white", width=1)),
                        hovertemplate="%{x|%b %Y}<br>%{y}<br>" + str(typ) + "<extra></extra>")
    fig.update_layout(hovermode="closest")
    return _style(fig, "Historical disaster timeline (marker size = severity)", 130 + 55 * max(events["state"].nunique(), 1))


def change_chart(filled: pd.DataFrame, threshold: float, spikes: pd.DataFrame, anomalies: pd.DataFrame) -> go.Figure:
    chg = filled["price"].pct_change(fill_method=None) * 100
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.07)
    fig.add_scatter(x=filled.index, y=filled["price"], mode="lines", line=dict(color=C["forest"], width=2), name="Price", row=1, col=1)
    if len(spikes):
        fig.add_scatter(x=spikes.index, y=filled.loc[spikes.index, "price"], mode="markers", name=f"Rise >= {threshold:.0%} (observed)",
                        marker=dict(color=C["alert"], size=10, symbol="triangle-up"), row=1, col=1)
    colors = [C["alert"] if (np.isfinite(v) and v >= threshold * 100) else C["sage"] for v in chg]
    fig.add_bar(x=chg.index, y=chg, marker_color=colors, name="Monthly change (%)", row=2, col=1)
    fig.add_hline(y=threshold * 100, line=dict(color=C["alert"], dash="dot"), annotation_text=f"threshold {threshold:.0%}", row=2, col=1)
    if len(anomalies):
        fig.add_scatter(x=anomalies.index, y=anomalies["change"] * 100, mode="markers", name="Statistical anomaly",
                        marker=dict(color=C["watch"], size=9, symbol="circle-open", line=dict(width=2)), row=2, col=1)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Change (%)", row=2, col=1)
    return _style(fig, "Price level and monthly change", 520)


def actual_vs_predicted(pred: pd.DataFrame, model: str, step: int = 1) -> go.Figure:
    g = pred[(pred["model"] == model) & (pred["step"] == step)].sort_values("target_date")
    fig = go.Figure()
    fig.add_scatter(x=g["target_date"], y=g["actual"], mode="lines+markers", name="Actual", line=dict(color=C["forest"], width=2.6))
    fig.add_scatter(x=g["target_date"], y=g["predicted"], mode="lines+markers", name=f"{model} predicted",
                    line=dict(color=C["wheat"], width=2.6, dash="dash"))
    fig.update_yaxes(title="Price")
    return _style(fig, f"Actual vs predicted: {model}, {step}-month-ahead", 380)


def importance_bar(df: pd.DataFrame, label_col: str = "label", value_col: str = "importance", title: str = "What the model relies on") -> go.Figure:
    d = df.sort_values(value_col).tail(10)
    fig = go.Figure(go.Bar(x=d[value_col], y=d[label_col], orientation="h",
                           marker_color=[C["forest"] if v > 0 else C["sage"] for v in d[value_col]]))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Permutation importance (drop in PR-AUC when the feature is shuffled)")
    return _style(fig, title, 360, legend=False)


def risk_bars(df: pd.DataFrame, label: str, value: str, threshold: float, title: str, height: int | None = None) -> go.Figure:
    d = df.sort_values(value)
    colors = [C["alert"] if v >= threshold else C["watch"] if v >= threshold / 2 else C["moss"] for v in d[value]]
    fig = go.Figure(go.Bar(x=d[value] * 100, y=d[label], orientation="h", marker_color=colors,
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.add_vline(x=threshold * 100, line=dict(color=C["alert"], dash="dot"), annotation_text="alert threshold")
    fig.update_xaxes(title="Estimated probability (%)", range=[0, max(100 * d[value].max() * 1.15, threshold * 130)])
    fig.update_layout(hovermode="closest")
    return _style(fig, title, height or max(260, 38 * len(d) + 90), legend=False)


def confusion_heatmap(cm: list, title: str) -> go.Figure:
    z = np.array(cm)
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted: no", "Predicted: yes"], y=["Actual: no", "Actual: yes"], text=z,
                               texttemplate="%{text}", colorscale=[[0, "#F7F3E8"], [1, C["forest"]]], showscale=False))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, title, 300, legend=False)


def seasonal_profile(g: pd.DataFrame, col: str, title: str) -> go.Figure:
    prof = g[col].groupby(g.index.month).mean()
    fig = go.Figure(go.Bar(x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], y=prof.reindex(range(1, 13)).values,
                           marker_color=C["moss"]))
    fig.update_layout(hovermode="closest")
    return _style(fig, title, 300, legend=False)
