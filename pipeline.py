"""Master pipeline invoked by the Run action in the refactored architecture."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

from config import MODEL_DIR
from data.db import connect, initialize_schema
from data.fetch import refresh_universe
from models.infer import run_batch_inference, run_multi_horizon_batch
from portfolio.engine import generate_portfolio_plan

_ALL_HORIZONS = [1, 5, 10]
_PRIMARY_HORIZON = 5  # used for portfolio optimization


def run_pipeline(
    tickers: list[str],
    *,
    capital: float,
    mode: str = "Conservative",
    period: str = "1y",
    model_type: str = "xgb",
    horizon: int = _PRIMARY_HORIZON,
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
        # Stage 1 — refresh cached data
        refresh_universe(tickers, period=period)

        # Stage 2 — auto-train any tickers that have no saved models yet.
        # All three horizons (1, 5, 10) are trained so predictions are independent
        # and show the correct scaling (smaller 1D move, larger 10D move).
        auto_trained = _auto_train_missing(
            tickers, period=period, model_type=model_type, horizons=_ALL_HORIZONS
        )

        # Stage 3 — run inference for ALL supported horizons so the UI can compare them.
        all_horizon_dfs = run_multi_horizon_batch(tickers, period=period, model_type=model_type)
        primary_inference_df = all_horizon_dfs.get(
            _PRIMARY_HORIZON,
            run_batch_inference(tickers, period=period, model_type=model_type, horizon=horizon),
        )

        # Stage 4 — portfolio plan from the primary (5-day) predictions,
        # with multi-horizon agreement data passed for the gate.
        portfolio_df = generate_portfolio_plan(
            primary_inference_df,
            capital=capital,
            mode=mode,
            all_horizon_dfs=all_horizon_dfs,
        )

        payload = {
            "run_id": run_id,
            "tickers": tickers,
            "auto_trained": auto_trained,
            "horizons_run": _ALL_HORIZONS,
            "primary_horizon": _PRIMARY_HORIZON,
            "inference_count": int(len(primary_inference_df)),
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
            "auto_trained": auto_trained,
            "inference": primary_inference_df,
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


def _auto_train_missing(
    tickers: list[str],
    *,
    period: str,
    model_type: str,
    horizons: list[int],
) -> list[str]:
    """Train missing horizons for every ticker, one horizon at a time.

    Iterates every ticker × every horizon so a ticker that already has h=5 but
    is missing h=1 and h=10 will still get those trained without touching h=5.
    Training failures are swallowed per-horizon so one bad ticker doesn't block the rest.
    """
    from models.train import train_ticker_model

    trained: list[str] = []
    for ticker in tickers:
        success = False
        for h in horizons:
            if (MODEL_DIR / f"{ticker.upper()}_h{h}.pkl").exists():
                continue
            try:
                train_ticker_model(ticker, period=period, model_type=model_type, horizon=h)
                success = True
            except Exception:
                pass
        if success:
            trained.append(ticker)

    return trained


def run_predictions_only(
    tickers: list[str],
    *,
    period: str = "1y",
    model_type: str = "xgb",
) -> dict[str, Any]:
    """Fresh data + model predictions for tickers, without building a portfolio.

    Used by the Cheaper peers tab: it trains models for tickers that don't have
    one yet and stores 1/5/10-day predictions (so they show in the Stock tab and
    are included in "Refresh all"), but never writes a portfolio run, so the
    Portfolio tab and the paper trader keep using your real portfolio.

    Returns {"predictions": {TICKER: {...}}, "auto_trained": [...], "errors": {...}}.
    """
    tickers = sorted({t.strip().upper() for t in tickers if t and t.strip()})
    if not tickers:
        return {"predictions": {}, "auto_trained": [], "errors": {}}
    refresh_universe(tickers, period=period)
    auto_trained = _auto_train_missing(tickers, period=period, model_type=model_type, horizons=_ALL_HORIZONS)
    frames = run_multi_horizon_batch(tickers, period=period, model_type=model_type)

    predictions: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    primary = frames.get(_PRIMARY_HORIZON)
    for _, row in (primary.iterrows() if primary is not None else []):
        tk = str(row.get("ticker", "")).upper()
        err = row.get("error")
        if isinstance(err, str) and err:
            errors[tk] = err
            continue
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        out = {
            "direction": row.get("predicted_direction"),
            "pred_return_5d": payload.get("pred_next_ret"),
            "confidence": row.get("confidence_score"),
            "price_target_5d": row.get("predicted_price_target"),
            "out_of_range": bool(payload.get("prediction_out_of_range")),
        }
        for h, df in frames.items():
            if h == _PRIMARY_HORIZON or df is None or df.empty or "ticker" not in df:
                continue
            match = df[df["ticker"].astype(str).str.upper() == tk]
            if not match.empty and isinstance(match.iloc[0].get("payload"), dict):
                out[f"pred_return_{h}d"] = match.iloc[0]["payload"].get("pred_next_ret")
        predictions[tk] = out
    return {"predictions": predictions, "auto_trained": auto_trained, "errors": errors}
