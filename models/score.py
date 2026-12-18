"""Score past predictions against actual price outcomes.

Run this (or call score_past_predictions()) after horizon days have elapsed
to fill in actual_ret and was_correct in prediction_history, and build
per-ticker summary stats.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from data.cache import load_price_history
from features.targets import prediction_was_correct
from src.data.database import get_db_connection, init_database


# ── Public entry point ────────────────────────────────────────────────────────

def score_past_predictions(tickers: list[str] | None = None) -> dict[str, Any]:
    """Score all unscored predictions where enough time has passed.

    For each row in prediction_history where actual_ret IS NULL and the
    prediction was made at least `horizon` trading days ago, fetch the
    actual closing price on the target date and compute:
        actual_ret  = (close_on_target_date - last_close) / last_close
        was_correct = 1 if sign(actual_ret) == sign(pred_next_ret) else 0

    Returns a summary dict with counts and per-ticker accuracy.
    """
    init_database()

    with get_db_connection() as conn:
        query = """
            SELECT id, ticker, horizon, pred_next_ret, last_close, timestamp
            FROM prediction_history
            WHERE actual_ret IS NULL
              AND last_close IS NOT NULL
              AND last_close > 0
              AND pred_next_ret IS NOT NULL
        """
        if tickers:
            placeholders = ",".join("?" for _ in tickers)
            query += f" AND ticker IN ({placeholders})"
            rows = conn.execute(query, [t.upper() for t in tickers]).fetchall()
        else:
            rows = conn.execute(query).fetchall()

    if not rows:
        return {"scored": 0, "skipped": 0, "by_ticker": {}}

    # Group unscored rows by ticker so we only fetch price history once per ticker
    by_ticker: dict[str, list[dict]] = {}
    for row in rows:
        t = str(row["ticker"]).upper()
        by_ticker.setdefault(t, []).append(dict(row))

    updates: list[tuple] = []
    skipped = 0

    for ticker, preds in by_ticker.items():
        try:
            prices = load_price_history(ticker)
        except Exception:
            skipped += len(preds)
            continue

        if prices.empty or "Close" not in prices.columns:
            skipped += len(preds)
            continue

        close_series = pd.to_numeric(prices["Close"], errors="coerce").dropna()
        close_series.index = pd.to_datetime(close_series.index)

        for pred in preds:
            try:
                pred_ts = _parse_ts(pred["timestamp"])
                horizon_days = int(pred["horizon"] or 5)
                target_date = _advance_business_days(pred_ts, horizon_days)

                # Find the first available close on or after target_date
                future = close_series[close_series.index >= target_date]
                if future.empty:
                    # Not enough time has elapsed yet — skip
                    skipped += 1
                    continue

                actual_close = float(future.iloc[0])
                last_close = float(pred["last_close"])
                actual_ret = (actual_close - last_close) / last_close
                pred_ret = float(pred["pred_next_ret"] or 0.0)
                ttype = pred.get("target_type") or "raw_forward_return"
                correct = prediction_was_correct(pred_ret, actual_ret, ttype)
                was_correct = 1 if correct else 0

                updates.append((actual_ret, was_correct, pred["id"]))
            except Exception:
                skipped += 1

    if updates:
        with get_db_connection() as conn:
            conn.executemany(
                "UPDATE prediction_history SET actual_ret = ?, was_correct = ? WHERE id = ?",
                updates,
            )
            conn.commit()

    # Rebuild summary stats from all scored rows
    summary = _compute_accuracy_summary(tickers)
    summary["scored"] = len(updates)
    summary["skipped"] = skipped
    return summary


def get_prediction_scorecard(
    ticker: str,
    horizon: int | None = None,
    days_back: int = 365,
) -> dict[str, Any]:
    """Return direction accuracy and error stats for one ticker from scored predictions.

    Returns keys:
        total_scored, correct, direction_accuracy,
        mae (mean absolute prediction error),
        avg_actual_ret, avg_pred_ret,
        by_horizon: {1: {...}, 5: {...}, 10: {...}}
    """
    init_database()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).isoformat()

    with get_db_connection() as conn:
        query = """
            SELECT horizon, pred_next_ret, actual_ret, was_correct
            FROM prediction_history
            WHERE ticker = ?
              AND was_correct IS NOT NULL
              AND actual_ret IS NOT NULL
              AND timestamp >= ?
        """
        params: list[Any] = [ticker.upper(), cutoff]
        if horizon is not None:
            query += " AND horizon = ?"
            params.append(horizon)

        rows = conn.execute(query, params).fetchall()

    if not rows:
        return _empty_scorecard()

    df = pd.DataFrame([dict(r) for r in rows])
    df["pred_next_ret"] = pd.to_numeric(df["pred_next_ret"], errors="coerce")
    df["actual_ret"] = pd.to_numeric(df["actual_ret"], errors="coerce")
    df["was_correct"] = pd.to_numeric(df["was_correct"], errors="coerce")
    df = df.dropna(subset=["pred_next_ret", "actual_ret", "was_correct"])

    if df.empty:
        return _empty_scorecard()

    result = _scorecard_from_df(df)

    # Per-horizon breakdown
    by_horizon: dict[int, dict] = {}
    for h in [1, 5, 10]:
        sub = df[df["horizon"] == h]
        by_horizon[h] = _scorecard_from_df(sub) if not sub.empty else _empty_scorecard()
    result["by_horizon"] = by_horizon
    return result


# ── Helpers ───────────────────────────────────────────────────────────────────

def _scorecard_from_df(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return _empty_scorecard()
    total = len(df)
    correct = int(df["was_correct"].sum())
    mae = float(np.mean(np.abs(df["pred_next_ret"] - df["actual_ret"])))
    return {
        "total_scored": total,
        "correct": correct,
        "direction_accuracy": correct / total,
        "mae": mae,
        "avg_actual_ret": float(df["actual_ret"].mean()),
        "avg_pred_ret": float(df["pred_next_ret"].mean()),
    }


def _empty_scorecard() -> dict[str, Any]:
    return {
        "total_scored": 0,
        "correct": 0,
        "direction_accuracy": None,
        "mae": None,
        "avg_actual_ret": None,
        "avg_pred_ret": None,
        "by_horizon": {1: {}, 5: {}, 10: {}},
    }


def _compute_accuracy_summary(tickers: list[str] | None) -> dict[str, Any]:
    with get_db_connection() as conn:
        query = """
            SELECT ticker,
                   COUNT(*) as total,
                   SUM(was_correct) as correct,
                   AVG(CAST(was_correct AS FLOAT)) as accuracy,
                   AVG(ABS(pred_next_ret - actual_ret)) as mae
            FROM prediction_history
            WHERE was_correct IS NOT NULL
        """
        params: list[Any] = []
        if tickers:
            placeholders = ",".join("?" for _ in tickers)
            query += f" AND ticker IN ({placeholders})"
            params = [t.upper() for t in tickers]
        query += " GROUP BY ticker ORDER BY accuracy DESC"
        rows = conn.execute(query, params).fetchall()

    return {
        "by_ticker": {
            row["ticker"]: {
                "total": row["total"],
                "correct": row["correct"],
                "direction_accuracy": round(float(row["accuracy"] or 0), 3),
                "mae": round(float(row["mae"] or 0), 5),
            }
            for row in rows
        }
    }


def _parse_ts(ts_str: str) -> datetime:
    """Parse an ISO timestamp string to an aware UTC datetime."""
    ts = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts


def _advance_business_days(dt: datetime, n: int) -> datetime:
    """Advance dt by n business days (Mon–Fri)."""
    d = dt.date()
    added = 0
    while added < n:
        d += timedelta(days=1)
        if d.weekday() < 5:  # Mon=0 … Fri=4
            added += 1
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
