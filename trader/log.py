"""Trade logging helpers backed by the shared project database."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Any

import pandas as pd

from data.db import connect, initialize_schema

_log = logging.getLogger(__name__)


def log_trade(
    ticker: str,
    action: str,
    *,
    quantity: float,
    price: float,
    confidence_score: float | None = None,
    portfolio_mode: str | None = None,
    broker_order_id: str | None = None,
    notes: str | None = None,
    payload: dict[str, Any] | None = None,
    # Scorecard fields
    side: str | None = None,
    sector: str | None = None,
    regime: str | None = None,
    target_type: str | None = None,
    model_type: str | None = None,
    model_signal: str | None = None,
    slippage_cost: float = 0.0,
    exit_reason: str | None = None,
) -> str:
    """Log a trade to trade_log and update trade_scorecard.

    action="Buy" or action="Short" → opens a scorecard entry (side inferred if not given).
    action="Close" or action="Sell" → closes the most recent matching scorecard entry.
    """
    initialize_schema()
    trade_id = str(uuid.uuid4())
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO trade_log
            (trade_id, logged_at, ticker, action, quantity, price, confidence_score,
             portfolio_mode, broker_order_id, notes, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade_id,
                datetime.utcnow().isoformat(),
                ticker.upper(),
                action,
                quantity,
                price,
                confidence_score,
                portfolio_mode,
                broker_order_id,
                notes,
                json.dumps(payload or {}, default=str),
            ),
        )

    # ── Scorecard side-effect ────────────────────────────────────────────────
    try:
        from models.scorecard import open_trade, close_trade

        action_upper = action.strip().upper()
        inferred_side = side
        if inferred_side is None:
            if action_upper in ("BUY", "LONG"):
                inferred_side = "long"
            elif action_upper in ("SHORT",):
                inferred_side = "short"

        if action_upper in ("BUY", "LONG", "SHORT") and inferred_side:
            open_trade(
                trade_id_open      = trade_id,
                ticker             = ticker,
                side               = inferred_side,
                entry_price        = price,
                quantity           = quantity,
                sector             = sector,
                model_signal_at_entry = model_signal,
                confidence_at_entry   = confidence_score,
                regime_at_entry    = regime,
                target_type        = target_type,
                model_type         = model_type,
                portfolio_mode     = portfolio_mode,
                payload            = payload,
            )
        elif action_upper in ("CLOSE", "SELL", "COVER"):
            close_side = inferred_side or ("short" if action_upper == "COVER" else "long")
            close_trade(
                ticker             = ticker,
                side               = close_side,
                exit_price         = price,
                exit_reason        = exit_reason or action,
                trade_id_close     = trade_id,
                model_signal_at_exit = model_signal,
                confidence_at_exit   = confidence_score,
                slippage_cost      = slippage_cost,
                payload            = payload,
            )
    except Exception as exc:
        _log.debug("[log_trade] scorecard update failed for %s %s: %s", action, ticker, exc)

    return trade_id


def get_trade_history(limit: int = 250) -> pd.DataFrame:
    initialize_schema()
    with connect() as conn:
        return pd.read_sql_query(
            """
            SELECT logged_at, ticker, action, quantity, price, confidence_score, portfolio_mode, notes
            FROM trade_log
            ORDER BY logged_at DESC
            LIMIT ?
            """,
            conn,
            params=[limit],
        )
