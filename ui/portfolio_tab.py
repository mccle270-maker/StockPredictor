"""Read-only portfolio UI data helpers."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go

from data.db import connect, initialize_schema
from portfolio.engine import load_latest_portfolio_recommendations
from trader.log import get_trade_history


def load_portfolio_view(mode: str = "Conservative", limit: int = 50) -> dict:
    initialize_schema()
    recommendations = load_latest_portfolio_recommendations(limit=limit)
    if not recommendations.empty:
        recommendations["payload"] = recommendations["payload_json"].apply(json.loads)
        # Filter to the selected portfolio mode
        if "portfolio_mode" in recommendations.columns and mode:
            recommendations = recommendations[recommendations["portfolio_mode"] == mode].copy()
        # Extract strategy columns from payload for display
        for col in ["equity_strategy", "options_strategy", "hedge_strategy", "pair_trade", "strategy_bucket"]:
            if col not in recommendations.columns:
                recommendations[col] = recommendations["payload"].apply(
                    lambda p, c=col: p.get(c, "") if isinstance(p, dict) else ""
                )
    return {
        "recommendations": recommendations,
        "trade_log": get_trade_history(limit=limit),
    }


def build_allocation_chart(recommendations: pd.DataFrame) -> go.Figure:
    """Donut chart of portfolio weights, colored by action (Buy=green, Short=red, Hold=gray)."""
    if recommendations.empty:
        return go.Figure()

    color_map = {"Buy": "#00cc66", "Short": "#ff4444", "Hold": "#888888"}
    colors = [color_map.get(str(a), "#888888") for a in recommendations.get("action", [])]

    hover = []
    for _, row in recommendations.iterrows():
        options = str(row.get("options_strategy") or row.get("equity_strategy") or "")
        conf = float(row.get("confidence_score") or 0.0)
        hover.append(f"Action: {row.get('action', '')}<br>Confidence: {conf:.0%}<br>{options}")

    fig = go.Figure(
        go.Pie(
            labels=recommendations["ticker"],
            values=recommendations["target_weight"],
            hole=0.48,
            marker=dict(colors=colors, line=dict(color="#111", width=1.5)),
            textinfo="label+percent",
            hovertext=hover,
            hovertemplate="<b>%{label}</b><br>Weight: %{value:.1%}<br>%{hovertext}<extra></extra>",
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
