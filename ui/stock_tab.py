"""Read-only single-stock UI data helpers."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from data.cache import (
    load_latest_data_quality_snapshot,
    load_latest_feature_snapshot,
    load_latest_fundamentals,
    load_latest_strategy_scorecard,
    load_macro_history,
    load_price_history,
    load_scored_headlines,
)
from data.db import connect, initialize_schema
from models.infer import load_multi_horizon_results
from models.score import get_prediction_scorecard, score_past_predictions
from portfolio.engine import build_single_stock_strategy


def load_stock_view(ticker: str) -> dict:
    initialize_schema()
    prices = load_price_history(ticker)
    headlines = load_scored_headlines(ticker, limit=25)
    with connect() as conn:
        row = conn.execute(
            """
            SELECT as_of_timestamp, predicted_direction, predicted_price_target,
                   confidence_score, accuracy_score, last_close, payload_json
            FROM inference_results
            WHERE ticker = ?
            ORDER BY as_of_timestamp DESC
            LIMIT 1
            """,
            (ticker.upper(),),
        ).fetchone()
    payload = json.loads(row["payload_json"]) if row else {}

    # The payload_json stores the raw prediction dict (pred_next_ret, confidence_score, etc.)
    # but NOT predicted_direction — that field only exists on the inference_results row itself.
    # Merge it in so build_single_stock_strategy can read the direction correctly.
    strategy_input = dict(payload)
    if row:
        strategy_input.setdefault("predicted_direction", row["predicted_direction"])
        strategy_input.setdefault("confidence_score", float(row["confidence_score"] or 0.0))
        strategy_input.setdefault("last_close", float(row["last_close"] or 0.0))
    strategy = build_single_stock_strategy(strategy_input, mode="Model-Driven") if strategy_input else {}
    strategy_scorecard = load_latest_strategy_scorecard(ticker, portfolio_mode="Model-Driven")
    horizon_predictions = load_multi_horizon_results(ticker)
    feature_values = load_latest_feature_snapshot(ticker)
    fundamentals = load_latest_fundamentals(ticker)

    # Latest macro row as a flat dict
    macro_df = load_macro_history()
    macro_latest: dict = {}
    if not macro_df.empty:
        macro_latest = {k: v for k, v in macro_df.iloc[-1].items() if v is not None and str(v) != "nan"}

    # Auto-score any predictions old enough to have outcomes
    try:
        score_past_predictions(tickers=[ticker])
    except Exception:
        pass
    prediction_scorecard = get_prediction_scorecard(ticker, days_back=365)

    return {
        "ticker": ticker.upper(),
        "prices": prices,
        "headlines": headlines,
        "latest_inference": dict(row) if row else {},
        "data_quality": {
            "layer1": load_latest_data_quality_snapshot(ticker, stage="layer1"),
            "layer2_features": load_latest_data_quality_snapshot(ticker, stage="layer2_features"),
        },
        "tips": build_tips_panel(row, headlines),
        "raw_prediction": payload,
        "strategy": strategy,
        "strategy_scorecard": strategy_scorecard,
        "horizon_predictions": horizon_predictions,
        "feature_values": feature_values,
        "fundamentals": fundamentals,
        "macro_latest": macro_latest,
        "prediction_scorecard": prediction_scorecard,
    }


def list_available_tickers() -> list[str]:
    initialize_schema()
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT ticker
            FROM inference_results
            ORDER BY ticker
            """
        ).fetchall()
    return [row["ticker"] for row in rows]


def build_price_chart(
    prices: pd.DataFrame,
    last_close: float,
    price_target: float,
    pred_return: float,
    confidence: float,
    horizon: int = 5,
) -> go.Figure:
    """Candlestick chart of recent prices with a forward-projected price target overlay.

    The shaded band is an approximation of uncertainty reconstructed from the stored
    confidence_score: uncertainty_width ≈ (1 - confidence) × |pred_return|.
    """
    recent = prices.tail(90) if len(prices) > 90 else prices
    fig = go.Figure()

    if not recent.empty and all(c in recent.columns for c in ["Open", "High", "Low", "Close"]):
        fig.add_trace(
            go.Candlestick(
                x=recent.index,
                open=recent["Open"],
                high=recent["High"],
                low=recent["Low"],
                close=recent["Close"],
                name="Price",
                increasing_line_color="#00cc66",
                decreasing_line_color="#ff4444",
                showlegend=False,
            )
        )

    if not recent.empty and last_close > 0 and price_target > 0:
        last_date = recent.index[-1]
        target_date = last_date + pd.offsets.BDay(horizon)

        uncertainty_width = (1.0 - confidence) * max(abs(pred_return), 0.01)
        lower_price = last_close * (1.0 + pred_return - uncertainty_width / 2.0)
        upper_price = last_close * (1.0 + pred_return + uncertainty_width / 2.0)

        # Shaded uncertainty band
        fig.add_trace(
            go.Scatter(
                x=[last_date, target_date, target_date, last_date],
                y=[last_close, upper_price, lower_price, last_close],
                fill="toself",
                fillcolor="rgba(100,149,237,0.12)",
                line=dict(color="rgba(0,0,0,0)"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

        pct_change = (price_target - last_close) / last_close

        # Dotted projection line
        fig.add_trace(
            go.Scatter(
                x=[last_date, target_date],
                y=[last_close, price_target],
                mode="lines+markers",
                line=dict(color="#6495ed", width=2, dash="dot"),
                marker=dict(size=[0, 8], color="#6495ed"),
                name=f"Target ${price_target:.2f}",
                hovertemplate=f"Target: ${price_target:.2f} ({pct_change:+.1%})<extra></extra>",
            )
        )

        fig.add_annotation(
            x=target_date,
            y=price_target,
            text=f"  ${price_target:.2f} ({pct_change:+.1%})",
            showarrow=False,
            font=dict(size=11, color="#6495ed"),
            xanchor="left",
        )

    fig.update_layout(
        height=380,
        margin=dict(l=0, r=80, t=10, b=0),
        xaxis_rangeslider_visible=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#2a2a2a", showgrid=True, zeroline=False),
        yaxis=dict(gridcolor="#2a2a2a", showgrid=True, zeroline=False, tickprefix="$"),
        legend=dict(orientation="h", y=-0.12, x=0),
    )
    return fig


def build_tips_panel(inference_row: Any, headlines: pd.DataFrame) -> str:
    if not inference_row:
        return "No recent model output is cached yet. Run the pipeline to populate this view."

    confidence = float(inference_row["confidence_score"] or 0.0)
    direction = inference_row["predicted_direction"]
    risk_mean = float(headlines["risk_score"].mean()) if not headlines.empty else 0.0

    if confidence >= 0.70 and direction == "up" and risk_mean < 6:
        return "High confidence upside with manageable headline risk."
    if confidence < 0.55 or risk_mean >= 7:
        return "Mixed model and macro signals. Waiting for confirmation is reasonable."
    if direction == "down":
        return "Model bias is lower. Treat long exposure carefully or consider a hedge."
    return "Signals are balanced. Position sizing matters more than conviction here."
