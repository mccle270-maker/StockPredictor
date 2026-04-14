"""Broker adapter around the existing Alpaca integration."""

from __future__ import annotations

from typing import Any

try:
    from auto_paper_trade import get_alpaca_credentials
except Exception:  # pragma: no cover - graceful fallback
    get_alpaca_credentials = None


def get_broker_client(paper: bool = True):
    if get_alpaca_credentials is None:
        return None

    api_key, secret_key = get_alpaca_credentials()
    try:
        from alpaca.trading.client import TradingClient
    except Exception:
        return None
    return TradingClient(api_key, secret_key, paper=paper)


def submit_recommendation(client: Any, recommendation: dict[str, Any], dry_run: bool = True) -> dict[str, Any]:
    ticker = recommendation["ticker"]
    action = recommendation["action"]
    allocation = float(recommendation.get("capital_allocation") or 0.0)

    if dry_run or client is None or action == "Hold":
        return {
            "ticker": ticker,
            "action": action,
            "status": "dry_run",
            "broker_order_id": None,
            "notional": allocation,
        }

    return {
        "ticker": ticker,
        "action": action,
        "status": "not_implemented",
        "broker_order_id": None,
        "notional": allocation,
    }
