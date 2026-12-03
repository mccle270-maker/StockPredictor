"""Backtest tab UI helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_equity_chart(
    equity_curve: pd.Series,
    spy_curve: pd.Series,
    capital: float = 10_000.0,
) -> go.Figure:
    """Dual-line chart: model portfolio vs SPY, both normalized to 100."""
    if equity_curve.empty:
        return go.Figure()

    norm_port = (equity_curve / capital) * 100
    norm_spy = (spy_curve / capital) * 100 if not spy_curve.empty else pd.Series(dtype=float)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=norm_port.index,
            y=norm_port.values,
            name="Model Portfolio",
            line=dict(color="#6495ed", width=2.5),
            hovertemplate="Portfolio: %{y:.1f}<br>%{x}<extra></extra>",
        )
    )

    if not norm_spy.empty:
        fig.add_trace(
            go.Scatter(
                x=norm_spy.index,
                y=norm_spy.values,
                name="SPY (buy & hold)",
                line=dict(color="#888888", width=1.8, dash="dot"),
                hovertemplate="SPY: %{y:.1f}<br>%{x}<extra></extra>",
            )
        )

    # Shade outperformance / underperformance
    common = norm_port.index.intersection(norm_spy.index) if not norm_spy.empty else pd.DatetimeIndex([])
    if not common.empty:
        p = norm_port.reindex(common)
        s = norm_spy.reindex(common)
        over = p.where(p >= s)
        under = p.where(p < s)
        fig.add_trace(
            go.Scatter(
                x=list(common) + list(common[::-1]),
                y=list(over.fillna(s)) + list(s[::-1]),
                fill="toself",
                fillcolor="rgba(100,149,237,0.10)",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(common) + list(common[::-1]),
                y=list(under.fillna(s)) + list(s[::-1]),
                fill="toself",
                fillcolor="rgba(255,68,68,0.08)",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_hline(y=100, line_dash="dash", line_color="rgba(128,128,128,0.4)", line_width=1)
    fig.update_layout(
        height=380,
        margin=dict(l=0, r=0, t=30, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(128,128,128,0.15)", showgrid=True, zeroline=False),
        yaxis=dict(
            gridcolor="rgba(128,128,128,0.15)",
            showgrid=True,
            zeroline=False,
            ticksuffix="",
            title="Normalized (100 = start)",
        ),
        legend=dict(orientation="h", y=-0.12, x=0),
        title=dict(text="Portfolio vs SPY (rebased to 100)", font_size=13),
    )
    return fig


def build_drawdown_chart(equity_curve: pd.Series, spy_curve: pd.Series) -> go.Figure:
    """Rolling drawdown chart for both series."""
    if equity_curve.empty:
        return go.Figure()

    def _dd(s):
        roll_max = s.cummax()
        return ((s - roll_max) / roll_max) * 100

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity_curve.index,
            y=_dd(equity_curve).values,
            name="Portfolio Drawdown",
            fill="tozeroy",
            fillcolor="rgba(100,149,237,0.12)",
            line=dict(color="#6495ed", width=1.5),
        )
    )
    if not spy_curve.empty:
        fig.add_trace(
            go.Scatter(
                x=spy_curve.index,
                y=_dd(spy_curve).values,
                name="SPY Drawdown",
                line=dict(color="#888888", width=1.5, dash="dot"),
            )
        )
    fig.update_layout(
        height=220,
        margin=dict(l=0, r=0, t=30, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(128,128,128,0.15)"),
        yaxis=dict(gridcolor="rgba(128,128,128,0.15)", ticksuffix="%", title="Drawdown %"),
        legend=dict(orientation="h", y=-0.25, x=0),
        title=dict(text="Rolling Drawdown", font_size=13),
    )
    return fig


def build_ticker_accuracy_chart(ticker_stats: dict[str, dict]) -> go.Figure:
    """Horizontal bar: direction accuracy per ticker, colored by performance."""
    if not ticker_stats:
        return go.Figure()

    rows = sorted(
        [(t, s) for t, s in ticker_stats.items() if s.get("direction_accuracy") is not None],
        key=lambda x: x[1]["direction_accuracy"],
    )
    if not rows:
        return go.Figure()

    tickers = [r[0] for r in rows]
    accs = [r[1]["direction_accuracy"] * 100 for r in rows]
    ns = [r[1]["n_trades"] for r in rows]
    colors = ["#00cc66" if a >= 55 else "#ffbb33" if a >= 48 else "#ff4444" for a in accs]

    fig = go.Figure(
        go.Bar(
            x=accs,
            y=tickers,
            orientation="h",
            marker_color=colors,
            text=[f"{a:.0f}% ({n})" for a, n in zip(accs, ns)],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Direction accuracy: %{x:.1f}%<extra></extra>",
        )
    )
    fig.add_vline(x=50, line_dash="dash", line_color="rgba(128,128,128,0.5)", line_width=1.5)
    fig.add_vline(x=55, line_dash="dot", line_color="rgba(0,204,102,0.5)", line_width=1.2)
    fig.update_layout(
        height=max(220, 35 * len(rows) + 60),
        margin=dict(l=0, r=60, t=30, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, 110],
            ticksuffix="%",
            gridcolor="rgba(128,128,128,0.15)",
            title="Direction Accuracy",
        ),
        yaxis=dict(gridcolor="rgba(128,128,128,0.15)"),
        title=dict(text="Direction Accuracy by Ticker (dashed=50%, dotted=55% edge threshold)", font_size=12),
    )
    return fig


def build_rolling_returns_chart(rebalance_log: list[dict]) -> go.Figure:
    """Bar chart of per-period portfolio vs SPY returns."""
    if not rebalance_log:
        return go.Figure()

    dates = [r["date"] for r in rebalance_log]
    port = [r["port_ret"] for r in rebalance_log]
    spy = [r["spy_ret"] for r in rebalance_log]

    fig = go.Figure()
    bar_colors = ["#00cc66" if p >= s else "#ff4444" for p, s in zip(port, spy)]
    fig.add_trace(
        go.Bar(
            x=dates,
            y=port,
            name="Portfolio",
            marker_color=bar_colors,
            opacity=0.85,
            hovertemplate="Portfolio: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=spy,
            name="SPY",
            line=dict(color="#888", width=1.5, dash="dot"),
            mode="lines",
            hovertemplate="SPY: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=0, r=0, t=30, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(128,128,128,0.15)"),
        yaxis=dict(gridcolor="rgba(128,128,128,0.15)", ticksuffix="%", title="Period Return %"),
        legend=dict(orientation="h", y=-0.25, x=0),
        barmode="overlay",
        title=dict(text="Per-Rebalance Returns: Portfolio vs SPY", font_size=13),
    )
    return fig


def metric_card_html(label: str, value: str, color: str = "", note: str = "") -> str:
    note_html = f'<div style="font-size:0.72em;color:#888;margin-top:3px">{note}</div>' if note else ""
    style_color = f"color:{color};" if color else ""
    return (
        f'<div style="text-align:center;padding:14px 10px;'
        f'border:1px solid rgba(128,128,128,0.25);border-radius:8px">'
        f'<div style="font-size:0.75em;color:#888;margin-bottom:4px">{label}</div>'
        f'<div style="font-size:1.35em;font-weight:700;{style_color}">{value}</div>'
        f'{note_html}'
        f'</div>'
    )


def format_metrics_row(metrics: dict[str, Any]) -> str:
    """Build a row of metric cards from the backtest metrics dict."""
    sharpe = metrics.get("sharpe", 0)
    tot = metrics.get("total_return", 0)
    spy_tot = metrics.get("spy_total_return", 0)
    ann = metrics.get("annualized_return", 0)
    dd = metrics.get("max_drawdown", 0)
    beat = metrics.get("beat_spy_rate", 0)
    win = metrics.get("win_rate", 0)

    sharpe_color = "#00cc66" if sharpe >= 1.0 else "#ffbb33" if sharpe >= 0.5 else "#ff4444"
    ret_color = "#00cc66" if tot > spy_tot else "#ff4444"
    dd_color = "#00cc66" if dd > -0.10 else "#ffbb33" if dd > -0.20 else "#ff4444"
    beat_color = "#00cc66" if beat >= 0.55 else "#ffbb33" if beat >= 0.45 else "#ff4444"

    cards = [
        metric_card_html("Sharpe Ratio", f"{sharpe:.2f}", sharpe_color, "≥1.0 = good, ≥2.0 = excellent"),
        metric_card_html("Total Return", f"{tot:+.1%}", ret_color, f"SPY: {spy_tot:+.1%}"),
        metric_card_html("Ann. Return", f"{ann:+.1%}", ret_color, f"SPY: {metrics.get('spy_annualized_return', 0):+.1%}"),
        metric_card_html("Max Drawdown", f"{dd:.1%}", dd_color, f"SPY: {metrics.get('spy_max_drawdown', 0):.1%}"),
        metric_card_html("Beat SPY Rate", f"{beat:.0%}", beat_color, "periods outperforming"),
        metric_card_html("Win Rate", f"{win:.0%}", "", "periods with +return"),
    ]
    return (
        f'<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:16px">'
        + "".join(cards)
        + "</div>"
    )
