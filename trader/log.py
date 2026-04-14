"""Trade logging helpers backed by the shared project database."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

import pandas as pd

from data.db import connect, initialize_schema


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
) -> str:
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
