"""Prediction and trade scorecard — logging, scoring, and aggregate reporting.

Prediction scorecard:
    log_prediction()      — write a new prediction row with enriched fields
    score_predictions()   — fill realized columns for matured predictions
    get_prediction_df()   — load scored predictions as a DataFrame
    prediction_report()   — aggregate metrics (Sharpe, Sortino, hit_rate, …)

Trade scorecard:
    open_trade()          — record a new trade entry in trade_scorecard
    close_trade()         — close a trade, compute MFE/MDD from OHLCV
    get_trade_df()        — load trade_scorecard rows as a DataFrame
    trade_report()        — aggregate trade metrics

All migrations are applied at import time (idempotent).
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from data.db import connect
from data.migrations import run_migrations

_log = logging.getLogger(__name__)

# Run migrations once at import time
try:
    run_migrations()
except Exception as _exc:
    _log.warning("[scorecard] migrations failed: %s", _exc)


# ── Bucket classification ──────────────────────────────────────────────────────

def _classify_bucket(z: float) -> str:
    if z >= 1.5:
        return "strong_long"
    if z >= 0.5:
        return "long"
    if z > -0.5:
        return "neutral"
    if z > -1.5:
        return "short"
    return "strong_short"


# ── Rolling z-score ────────────────────────────────────────────────────────────

def _rolling_z(
    conn,
    ticker: str,
    model_type: str,
    horizon: int,
    pred_next_ret: float,
    lookback: int = 50,
) -> float | None:
    """Compute rolling z-score of pred_next_ret against the last `lookback` rows."""
    rows = conn.execute(
        """
        SELECT pred_next_ret FROM prediction_history
        WHERE ticker = ? AND model_type = ? AND horizon = ?
          AND pred_next_ret IS NOT NULL
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        (ticker.upper(), model_type, horizon, lookback),
    ).fetchall()
    vals = [float(r[0]) for r in rows] + [pred_next_ret]
    if len(vals) < 5:
        return None
    arr = np.array(vals, dtype=float)
    mu, sigma = arr.mean(), arr.std()
    if sigma < 1e-9:
        return None
    return float((pred_next_ret - mu) / sigma)


# ── SPY helpers ────────────────────────────────────────────────────────────────

def _load_spy_prices() -> pd.Series:
    try:
        from data.cache import load_price_history
        df = load_price_history("SPY")
        if df.empty or "Close" not in df.columns:
            return pd.Series(dtype=float)
        s = pd.to_numeric(df["Close"], errors="coerce").dropna()
        s.index = pd.to_datetime(s.index)
        return s.sort_index()
    except Exception:
        return pd.Series(dtype=float)


def _spy_return(spy: pd.Series, from_dt: datetime, horizon_days: int) -> float | None:
    """Return SPY % return over `horizon_days` business days starting from `from_dt`."""
    if spy.empty:
        return None
    from_d = pd.Timestamp(from_dt.date())
    future = spy[spy.index >= from_d]
    if len(future) < horizon_days + 1:
        return None
    start_price = float(future.iloc[0])
    end_price   = float(future.iloc[horizon_days])
    if start_price <= 0:
        return None
    return (end_price - start_price) / start_price


# ── MFE / MDD from OHLCV ─────────────────────────────────────────────────────

def _compute_mfe_mdd(
    ticker: str,
    side: str,
    entry_price: float,
    entry_date: str,
    exit_date: str,
) -> tuple[float | None, float | None]:
    """Return (max_favorable_excursion, max_drawdown_during_trade) from OHLCV."""
    try:
        from data.cache import load_price_history
        df = load_price_history(ticker)
        if df.empty:
            return None, None
        df.index = pd.to_datetime(df.index)
        start = pd.Timestamp(entry_date)
        end   = pd.Timestamp(exit_date)
        mask  = (df.index >= start) & (df.index <= end)
        sub   = df.loc[mask]
        if sub.empty:
            return None, None

        highs = pd.to_numeric(sub["High"], errors="coerce").dropna()
        lows  = pd.to_numeric(sub["Low"],  errors="coerce").dropna()
        if highs.empty or lows.empty:
            return None, None

        ep = entry_price
        if side == "long":
            mfe = (float(highs.max()) - ep) / ep
            mdd = (ep - float(lows.min()))  / ep
        else:
            mfe = (ep - float(lows.min()))  / ep
            mdd = (float(highs.max()) - ep) / ep

        return max(0.0, mfe), max(0.0, mdd)
    except Exception:
        return None, None


# ── Prediction logging ─────────────────────────────────────────────────────────

def log_prediction(
    ticker: str,
    horizon: int,
    model_type: str,
    target_type: str,
    pred_next_ret: float,
    *,
    pred_z: float | None = None,
    pred_next_price: float | None = None,
    last_close: float | None = None,
    confidence: float | None = None,
    calibration_stats: dict | None = None,
    period: str = "1y",
    payload: dict | None = None,
) -> int | None:
    """Persist a new prediction with enriched scorecard fields.

    Returns the row id on success, None on failure.
    """
    ticker = ticker.upper()
    now    = datetime.now(timezone.utc).isoformat()
    try:
        with connect() as conn:
            # Compute rolling z-score if not provided
            z = pred_z
            if z is None:
                z = _rolling_z(conn, ticker, model_type, horizon, pred_next_ret)

            bucket = _classify_bucket(z) if z is not None else "neutral"
            pred_dir = 1 if pred_next_ret >= 0 else -1

            calib_json = json.dumps(calibration_stats, default=str) if calibration_stats else None
            # Store in prediction_json (the actual column name in the schema)
            payload_json = json.dumps(payload or {}, default=str)

            cur = conn.execute(
                """
                INSERT INTO prediction_history
                    (ticker, timestamp, period, horizon, pred_next_ret, pred_next_price,
                     last_close, confidence_score, model_type, prediction_json,
                     target_type, prediction_z, predicted_direction,
                     prediction_bucket, calibration_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker, now, period, horizon, pred_next_ret, pred_next_price,
                    last_close, confidence, model_type, payload_json,
                    target_type, z, pred_dir,
                    bucket, calib_json,
                ),
            )
            return cur.lastrowid
    except Exception as exc:
        _log.warning("[scorecard] log_prediction failed for %s: %s", ticker, exc)
        return None


# ── Prediction scoring ────────────────────────────────────────────────────────

def score_predictions(tickers: list[str] | None = None) -> dict[str, Any]:
    """Fill realized columns for predictions whose horizon has elapsed.

    Extends models/score.py: after the base scorer fills actual_ret and
    was_correct, this function enriches realized_direction,
    realized_excess_return, prediction_z, and prediction_bucket for any rows
    where those fields are still NULL.

    Returns counts dict {enriched, skipped}.
    """
    # First run the base scorer
    try:
        from models.score import score_past_predictions
        base = score_past_predictions(tickers)
    except Exception as exc:
        _log.warning("[scorecard] base scorer failed: %s", exc)
        base = {}

    spy = _load_spy_prices()

    try:
        with connect() as conn:
            q = """
                SELECT id, ticker, horizon, model_type, pred_next_ret,
                       actual_ret, prediction_z, prediction_bucket, timestamp
                FROM prediction_history
                WHERE actual_ret IS NOT NULL
                  AND (realized_direction IS NULL OR realized_excess_return IS NULL
                       OR prediction_z IS NULL)
            """
            params: list[Any] = []
            if tickers:
                placeholders = ",".join("?" for _ in tickers)
                q += f" AND ticker IN ({placeholders})"
                params = [t.upper() for t in tickers]
            rows = conn.execute(q, params).fetchall()
    except Exception as exc:
        _log.warning("[scorecard] score_predictions query failed: %s", exc)
        return {**base, "enriched": 0, "skipped": 0}

    updates: list[tuple] = []
    skipped = 0

    for row in rows:
        try:
            actual_ret = float(row["actual_ret"] or 0.0)
            pred_ret   = float(row["pred_next_ret"] or 0.0)
            horizon    = int(row["horizon"] or 5)
            realized_dir = 1 if actual_ret >= 0 else -1

            ts_str = str(row["timestamp"])
            pred_dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            if pred_dt.tzinfo is None:
                pred_dt = pred_dt.replace(tzinfo=timezone.utc)

            spy_ret = _spy_return(spy, pred_dt, horizon)
            excess  = (actual_ret - spy_ret) if spy_ret is not None else None

            z = row["prediction_z"]
            if z is None:
                # Recompute from stored pred_next_ret only if missing
                with connect() as c2:
                    z = _rolling_z(c2, row["ticker"], row["model_type"] or "xgb", horizon, pred_ret)

            bucket = _classify_bucket(float(z)) if z is not None else row["prediction_bucket"]

            updates.append((realized_dir, excess, z, bucket, int(row["id"])))
        except Exception:
            skipped += 1

    if updates:
        try:
            with connect() as conn:
                conn.executemany(
                    """
                    UPDATE prediction_history
                    SET realized_direction = ?,
                        realized_excess_return = ?,
                        prediction_z = ?,
                        prediction_bucket = ?
                    WHERE id = ?
                    """,
                    updates,
                )
        except Exception as exc:
            _log.warning("[scorecard] score_predictions update failed: %s", exc)

    return {**base, "enriched": len(updates), "skipped": skipped}


# ── Prediction queries ─────────────────────────────────────────────────────────

def get_prediction_df(
    tickers: list[str] | None = None,
    days_back: int = 365,
    horizon: int | None = None,
    model_type: str | None = None,
    target_type: str | None = None,
    scored_only: bool = True,
) -> pd.DataFrame:
    """Load prediction_history rows as a DataFrame."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).isoformat()
    q = "SELECT * FROM prediction_history WHERE timestamp >= ?"
    params: list[Any] = [cutoff]

    if scored_only:
        q += " AND actual_ret IS NOT NULL AND was_correct IS NOT NULL"
    if tickers:
        placeholders = ",".join("?" for _ in tickers)
        q += f" AND ticker IN ({placeholders})"
        params += [t.upper() for t in tickers]
    if horizon is not None:
        q += " AND horizon = ?"
        params.append(horizon)
    if model_type:
        q += " AND model_type = ?"
        params.append(model_type)
    if target_type:
        q += " AND target_type = ?"
        params.append(target_type)

    q += " ORDER BY timestamp DESC"

    try:
        with connect() as conn:
            df = pd.read_sql_query(q, conn, params=params)
        for col in ("pred_next_ret", "actual_ret", "prediction_z",
                    "realized_excess_return", "confidence_score"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    except Exception as exc:
        _log.warning("[scorecard] get_prediction_df failed: %s", exc)
        return pd.DataFrame()


# ── Metric helpers ─────────────────────────────────────────────────────────────

def _compute_metrics(rets: pd.Series, horizon: int) -> dict[str, Any]:
    """Return Sharpe, Sortino, max_drawdown, Calmar, annualized_return."""
    rets = rets.dropna()
    if len(rets) < 5:
        return {"sharpe": None, "sortino": None, "max_drawdown": None,
                "calmar": None, "annualized_return": None, "n": len(rets)}

    ann_factor = math.sqrt(252.0 / max(horizon, 1))
    mu    = float(rets.mean())
    sigma = float(rets.std())
    downside = float(rets[rets < 0].std()) if (rets < 0).any() else 0.0

    sharpe  = (mu / sigma * ann_factor) if sigma > 1e-9 else None
    sortino = (mu / downside * ann_factor) if downside > 1e-9 else None

    cumret  = (1 + rets).cumprod()
    running_max = cumret.cummax()
    dd = (cumret - running_max) / running_max
    max_dd = float(dd.min()) if not dd.empty else None

    ann_ret = float((1 + mu) ** (252 / max(horizon, 1)) - 1)
    calmar  = (ann_ret / abs(max_dd)) if (max_dd is not None and max_dd < -1e-9) else None

    return {
        "sharpe": round(sharpe, 3) if sharpe is not None else None,
        "sortino": round(sortino, 3) if sortino is not None else None,
        "max_drawdown": round(max_dd, 4) if max_dd is not None else None,
        "calmar": round(calmar, 3) if calmar is not None else None,
        "annualized_return": round(ann_ret, 4),
        "n": len(rets),
    }


def _profit_factor(rets: pd.Series) -> float | None:
    wins  = float(rets[rets > 0].sum())
    losses = float(abs(rets[rets < 0].sum()))
    if losses < 1e-9:
        return None
    return round(wins / losses, 3)


def _breakdown(df: pd.DataFrame, col: str, horizon: int) -> dict[str, Any]:
    """Return per-group metrics keyed by unique values of `col`."""
    if col not in df.columns or df.empty:
        return {}
    result = {}
    for val, grp in df.groupby(col):
        rets = grp["actual_ret"].dropna() if "actual_ret" in grp else pd.Series(dtype=float)
        direction_acc = float(grp["was_correct"].mean()) if "was_correct" in grp and not grp["was_correct"].isna().all() else None
        m = _compute_metrics(rets, horizon)
        m["hit_rate"] = direction_acc
        m["count"]    = len(grp)
        result[str(val)] = m
    return result


def _precision_at_decile(df: pd.DataFrame, top: bool = True) -> float | None:
    """Among top (or bottom) 10% by prediction_z, direction accuracy."""
    if "prediction_z" not in df.columns or "was_correct" not in df.columns:
        return None
    sub = df.dropna(subset=["prediction_z", "was_correct"])
    if len(sub) < 20:
        return None
    n = max(1, len(sub) // 10)
    if top:
        decile = sub.nlargest(n, "prediction_z")
    else:
        decile = sub.nsmallest(n, "prediction_z")
    return round(float(decile["was_correct"].mean()), 4)


# ── Prediction report ─────────────────────────────────────────────────────────

def prediction_report(
    df: pd.DataFrame | None = None,
    *,
    tickers: list[str] | None = None,
    days_back: int = 365,
    horizon: int | None = None,
    model_type: str | None = None,
    target_type: str | None = None,
) -> dict[str, Any]:
    """Compute aggregate prediction scorecard metrics.

    Pass a pre-loaded DataFrame or keyword filters to load from DB.
    """
    if df is None:
        df = get_prediction_df(
            tickers=tickers,
            days_back=days_back,
            horizon=horizon,
            model_type=model_type,
            target_type=target_type,
            scored_only=True,
        )

    if df.empty:
        return {"error": "no_scored_predictions"}

    hor = int(df["horizon"].mode().iloc[0]) if "horizon" in df.columns else 5
    rets = pd.to_numeric(df.get("actual_ret", pd.Series(dtype=float)), errors="coerce")
    was_correct = pd.to_numeric(df.get("was_correct", pd.Series(dtype=float)), errors="coerce")

    # Signal returns: sign(pred) × actual
    pred_ret = pd.to_numeric(df.get("pred_next_ret", pd.Series(dtype=float)), errors="coerce")
    signal_rets = np.sign(pred_ret) * rets
    signal_rets = pd.Series(signal_rets).dropna()

    metrics = _compute_metrics(signal_rets, hor)
    metrics["hit_rate"] = round(float(was_correct.mean()), 4) if not was_correct.isna().all() else None
    metrics["avg_win"]  = round(float(rets[rets > 0].mean()), 5) if (rets > 0).any() else None
    metrics["avg_loss"] = round(float(rets[rets < 0].mean()), 5) if (rets < 0).any() else None
    metrics["profit_factor"] = _profit_factor(signal_rets)
    metrics["precision_top_decile"]    = _precision_at_decile(df, top=True)
    metrics["precision_bottom_decile"] = _precision_at_decile(df, top=False)
    metrics["total_predictions"] = len(df)

    # Breakdowns
    metrics["by_confidence_bucket"] = _breakdown(
        df.assign(conf_bucket=pd.cut(
            pd.to_numeric(df.get("confidence_score", pd.Series(dtype=float)), errors="coerce"),
            bins=[0, 0.5, 0.6, 0.7, 0.8, 1.0],
            labels=["<0.50", "0.50-0.60", "0.60-0.70", "0.70-0.80", ">0.80"],
        )),
        "conf_bucket", hor,
    )
    for grp_col in ("prediction_bucket", "model_type", "target_type"):
        metrics[f"by_{grp_col}"] = _breakdown(df, grp_col, hor)

    return metrics


# ── Trade open / close ─────────────────────────────────────────────────────────

def open_trade(
    trade_id_open: str,
    ticker: str,
    side: str,
    entry_price: float,
    quantity: float,
    *,
    sector: str | None = None,
    model_signal_at_entry: str | None = None,
    confidence_at_entry: float | None = None,
    regime_at_entry: str | None = None,
    target_type: str | None = None,
    model_type: str | None = None,
    portfolio_mode: str | None = None,
    payload: dict | None = None,
) -> int | None:
    """Record a new open trade in trade_scorecard.  Returns row id or None."""
    now = datetime.now(timezone.utc).isoformat()
    try:
        with connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trade_scorecard
                    (trade_id_open, ticker, sector, side,
                     entry_date, entry_price, quantity,
                     model_signal_at_entry, confidence_at_entry,
                     regime_at_entry, target_type, model_type,
                     portfolio_mode, status, created_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?)
                """,
                (
                    trade_id_open,
                    ticker.upper(),
                    sector,
                    side,
                    now,
                    entry_price,
                    quantity,
                    model_signal_at_entry,
                    confidence_at_entry,
                    regime_at_entry,
                    target_type,
                    model_type,
                    portfolio_mode,
                    now,
                    now,
                    json.dumps(payload or {}, default=str),
                ),
            )
            return cur.lastrowid
    except Exception as exc:
        _log.warning("[scorecard] open_trade failed for %s: %s", ticker, exc)
        return None


def close_trade(
    ticker: str,
    side: str,
    exit_price: float,
    exit_reason: str,
    *,
    trade_id_open: str | None = None,
    trade_id_close: str | None = None,
    model_signal_at_exit: str | None = None,
    confidence_at_exit: float | None = None,
    slippage_cost: float = 0.0,
    payload: dict | None = None,
) -> dict[str, Any]:
    """Close the most recent open trade for (ticker, side).

    Computes gross_return, net_return_after_slippage, MFE, MDD.
    Returns a summary dict.
    """
    now = datetime.now(timezone.utc).isoformat()
    ticker = ticker.upper()

    try:
        with connect() as conn:
            # Find the most recent open trade row
            q_args: list[Any] = [ticker, side]
            q = "SELECT * FROM trade_scorecard WHERE ticker=? AND side=? AND status='open'"
            if trade_id_open:
                q += " AND trade_id_open=?"
                q_args.append(trade_id_open)
            q += " ORDER BY entry_date DESC LIMIT 1"
            row = conn.execute(q, q_args).fetchone()

            if row is None:
                return {"error": "no_open_trade", "ticker": ticker, "side": side}

            row = dict(row)
            entry_price = float(row["entry_price"])
            quantity    = float(row["quantity"])
            entry_date  = str(row["entry_date"])

            # Gross return
            if side == "long":
                gross_ret = (exit_price - entry_price) / entry_price
            else:
                gross_ret = (entry_price - exit_price) / entry_price

            net_ret = gross_ret - (slippage_cost / (entry_price * quantity)) if entry_price * quantity > 0 else gross_ret

            # MFE / MDD
            mfe, mdd = _compute_mfe_mdd(ticker, side, entry_price, entry_date[:10], now[:10])

            conn.execute(
                """
                UPDATE trade_scorecard
                SET trade_id_close             = ?,
                    exit_date                  = ?,
                    exit_price                 = ?,
                    gross_return               = ?,
                    net_return_after_slippage  = ?,
                    slippage_cost              = ?,
                    max_favorable_excursion    = ?,
                    max_drawdown_during_trade  = ?,
                    exit_reason                = ?,
                    model_signal_at_exit       = ?,
                    confidence_at_exit         = ?,
                    status                     = 'closed',
                    updated_at                 = ?
                WHERE id = ?
                """,
                (
                    trade_id_close,
                    now,
                    exit_price,
                    gross_ret,
                    net_ret,
                    slippage_cost,
                    mfe,
                    mdd,
                    exit_reason,
                    model_signal_at_exit,
                    confidence_at_exit,
                    now,
                    int(row["id"]),
                ),
            )

            return {
                "ticker":                   ticker,
                "side":                     side,
                "entry_price":              entry_price,
                "exit_price":               exit_price,
                "quantity":                 quantity,
                "gross_return":             round(gross_ret, 5),
                "net_return_after_slippage": round(net_ret, 5),
                "max_favorable_excursion":  mfe,
                "max_drawdown_during_trade": mdd,
                "exit_reason":              exit_reason,
                "status":                   "closed",
            }

    except Exception as exc:
        _log.warning("[scorecard] close_trade failed for %s: %s", ticker, exc)
        return {"error": str(exc), "ticker": ticker}


# ── Trade queries ──────────────────────────────────────────────────────────────

def get_trade_df(
    tickers: list[str] | None = None,
    days_back: int = 365,
    status: str | None = None,
) -> pd.DataFrame:
    """Load trade_scorecard rows as a DataFrame."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).isoformat()
    q = "SELECT * FROM trade_scorecard WHERE entry_date >= ?"
    params: list[Any] = [cutoff]

    if tickers:
        placeholders = ",".join("?" for _ in tickers)
        q += f" AND ticker IN ({placeholders})"
        params += [t.upper() for t in tickers]
    if status:
        q += " AND status = ?"
        params.append(status)

    q += " ORDER BY entry_date DESC"

    try:
        with connect() as conn:
            df = pd.read_sql_query(q, conn, params=params)
        for col in ("gross_return", "net_return_after_slippage", "max_drawdown_during_trade",
                    "max_favorable_excursion", "confidence_at_entry", "entry_price", "exit_price"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    except Exception as exc:
        _log.warning("[scorecard] get_trade_df failed: %s", exc)
        return pd.DataFrame()


# ── Trade report ───────────────────────────────────────────────────────────────

def trade_report(
    df: pd.DataFrame | None = None,
    *,
    tickers: list[str] | None = None,
    days_back: int = 365,
    status: str = "closed",
) -> dict[str, Any]:
    """Compute aggregate trade scorecard metrics."""
    if df is None:
        df = get_trade_df(tickers=tickers, days_back=days_back, status=status)

    closed = df[df["status"] == "closed"] if "status" in df.columns else df
    if closed.empty:
        return {"error": "no_closed_trades"}

    rets = pd.to_numeric(closed.get("net_return_after_slippage", closed.get("gross_return", pd.Series(dtype=float))), errors="coerce").dropna()

    hor = 5
    metrics = _compute_metrics(rets, hor)
    metrics["hit_rate"]      = round(float((rets > 0).mean()), 4) if len(rets) else None
    metrics["avg_win"]       = round(float(rets[rets > 0].mean()), 5) if (rets > 0).any() else None
    metrics["avg_loss"]      = round(float(rets[rets < 0].mean()), 5) if (rets < 0).any() else None
    metrics["profit_factor"] = _profit_factor(rets)
    metrics["total_trades"]  = len(closed)
    metrics["open_trades"]   = int((df["status"] == "open").sum()) if "status" in df.columns else 0

    avg_mfe = closed["max_favorable_excursion"].mean() if "max_favorable_excursion" in closed else None
    avg_mdd = closed["max_drawdown_during_trade"].mean() if "max_drawdown_during_trade" in closed else None
    metrics["avg_mfe"] = round(float(avg_mfe), 5) if avg_mfe is not None and not math.isnan(avg_mfe) else None
    metrics["avg_mdd"] = round(float(avg_mdd), 5) if avg_mdd is not None and not math.isnan(avg_mdd) else None

    for col in ("sector", "side", "exit_reason", "regime_at_entry", "model_type", "target_type"):
        metrics[f"by_{col}"] = _breakdown(closed, col, hor) if col in closed.columns else {}

    return metrics
