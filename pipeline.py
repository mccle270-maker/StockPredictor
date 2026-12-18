"""Master pipeline invoked by the Run action in the refactored architecture."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

from config import DEFAULT_TRAIN_PERIOD, MODEL_DIR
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


TRAIN_WORKERS = 6  # parallel training processes (this Mac has 10 cores)


def _train_job(ticker: str, horizon: int, period: str, model_type: str) -> tuple[str, int, str | None]:
    """One (ticker, horizon) training job. Runs in a worker process."""
    try:
        from models.train import train_ticker_model

        train_ticker_model(ticker, period=period, model_type=model_type, horizon=horizon, refresh=False)
        return ticker, horizon, None
    except Exception as exc:  # reported, not raised: one bad ticker can't stop the rest
        return ticker, horizon, f"{type(exc).__name__}: {exc}"


def train_models(
    jobs: list[tuple[str, int]],
    *,
    period: str = DEFAULT_TRAIN_PERIOD,
    model_type: str = "xgb",
    workers: int = TRAIN_WORKERS,
) -> dict[tuple[str, int], str | None]:
    """Train (ticker, horizon) models, refreshing each ticker's data once, then
    training in parallel worker processes. Returns {(ticker, h): error or None}.

    Falls back to training one at a time if worker processes can't start.
    """
    jobs = [(t.upper(), int(h)) for t, h in jobs]
    if not jobs:
        return {}
    refresh_universe(sorted({t for t, _ in jobs}), period=period)

    results: dict[tuple[str, int], str | None] = {}
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        try:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(_train_job, t, h, period, model_type) for t, h in jobs]
                for f in futures:
                    t, h, err = f.result()
                    results[(t, h)] = err
            return results
        except Exception as exc:  # e.g. BrokenProcessPool: finish whatever is left serially
            import logging

            logging.getLogger(__name__).warning("Parallel training failed (%s); continuing serially", exc)
    for t, h in jobs:
        if (t, h) not in results:
            results[(t, h)] = _train_job(t, h, period, model_type)[2]
    return results


def _auto_train_missing(
    tickers: list[str],
    *,
    period: str,
    model_type: str,
    horizons: list[int],
) -> list[str]:
    """Train missing horizons for every ticker (in parallel).

    Always trains on DEFAULT_TRAIN_PERIOD (5y), the same history the existing models
    were trained on, regardless of the 1y display period passed in. Training on 1y
    gave ~250 rows and wild extrapolations (a $3 stock predicted at +208% in 5 days).
    """
    jobs = [
        (t.upper(), h) for t in tickers for h in horizons
        if not (MODEL_DIR / f"{t.upper()}_h{h}.pkl").exists()
    ]
    results = train_models(jobs, period=DEFAULT_TRAIN_PERIOD, model_type=model_type)
    return sorted({t for (t, _h), err in results.items() if err is None})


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
