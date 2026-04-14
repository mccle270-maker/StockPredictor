"""Read-only single-stock UI data helpers."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from data.cache import load_latest_data_quality_snapshot, load_latest_strategy_scorecard, load_price_history, load_scored_headlines
from data.db import connect, initialize_schema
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
    strategy = build_single_stock_strategy(payload, mode="Model-Driven") if payload else {}
    strategy_scorecard = load_latest_strategy_scorecard(ticker, portfolio_mode="Model-Driven")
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


def build_tips_panel(inference_row, headlines: pd.DataFrame) -> str:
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
