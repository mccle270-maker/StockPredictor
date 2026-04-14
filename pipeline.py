"""Master pipeline invoked by the Run action in the refactored architecture."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

from data.db import connect, initialize_schema
from data.fetch import refresh_universe
from models.infer import run_batch_inference
from portfolio.engine import generate_portfolio_plan


def run_pipeline(
    tickers: list[str],
    *,
    capital: float,
    mode: str = "Conservative",
    period: str = "1y",
    model_type: str = "xgb",
    horizon: int = 5,
) -> dict[str, Any]:
    initialize_schema()
    run_id = str(uuid.uuid4())
    started_at = datetime.utcnow().isoformat()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO pipeline_runs
            (run_id, started_at, tickers_json, capital, portfolio_mode, status, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, started_at, json.dumps(tickers), capital, mode, "running", json.dumps({})),
        )

    try:
        refresh_universe(tickers, period=period)
        inference_df = run_batch_inference(tickers, period=period, model_type=model_type, horizon=horizon)
        portfolio_df = generate_portfolio_plan(inference_df, capital=capital, mode=mode)
        payload = {
            "run_id": run_id,
            "tickers": tickers,
            "inference_count": int(len(inference_df)),
            "portfolio_count": int(len(portfolio_df)),
        }
        with connect() as conn:
            conn.execute(
                """
                UPDATE pipeline_runs
                SET completed_at = ?, status = ?, payload_json = ?
                WHERE run_id = ?
                """,
                (datetime.utcnow().isoformat(), "completed", json.dumps(payload), run_id),
            )
        return {
            "run_id": run_id,
            "tickers": tickers,
            "inference": inference_df,
            "portfolio": portfolio_df,
        }
    except Exception as exc:
        with connect() as conn:
            conn.execute(
                """
                UPDATE pipeline_runs
                SET completed_at = ?, status = ?, payload_json = ?
                WHERE run_id = ?
                """,
                (datetime.utcnow().isoformat(), "failed", json.dumps({"error": str(exc)}), run_id),
            )
        raise
