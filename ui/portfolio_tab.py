"""Read-only portfolio UI data helpers."""

from __future__ import annotations

import json

import pandas as pd

from data.db import connect, initialize_schema
from portfolio.engine import load_latest_portfolio_recommendations
from trader.log import get_trade_history


def load_portfolio_view(limit: int = 50) -> dict:
    initialize_schema()
    recommendations = load_latest_portfolio_recommendations(limit=limit)
    if not recommendations.empty:
        recommendations["payload"] = recommendations["payload_json"].apply(json.loads)
    return {
        "recommendations": recommendations,
        "trade_log": get_trade_history(limit=limit),
    }
