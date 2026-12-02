"""Portfolio backtest engine.

Runs a historical simulation of the model-driven portfolio strategy vs
SPY buy-and-hold.  Uses the trained models applied to historical feature
data at each rebalance date.

IMPORTANT — in-sample caveat:
    The saved models were trained on the full available history, so applying
    them to the same historical dates is IN-SAMPLE.  Results will be
    optimistically biased compared to true out-of-sample performance.
    Treat them as an upper bound / signal quality check, not a live forecast.
    A walk-forward retrain is offered as the `walk_forward=True` option (slower).
"""

from __future__ import annotations

import math
import warnings
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ── Public entry point ────────────────────────────────────────────────────────

def run_portfolio_backtest(
    tickers: list[str],
    *,
    period: str = "5y",
    horizon: int = 5,
    rebalance_every: int = 21,  # trading days (~monthly)
    confidence_threshold: float = 0.35,
    capital: float = 10_000.0,
    model_type: str = "xgb",
    allow_shorts: bool = False,
    progress_callback=None,   # optional callable(pct_done: float, message: str)
) -> dict[str, Any]:
    """Run historical portfolio simulation.

    Returns a dict with:
        equity_curve      pd.Series  — portfolio $ value over time
        spy_curve         pd.Series  — SPY $ value over same period (buy-and-hold)
        metrics           dict       — Sharpe, return, drawdown, win-rate, etc.
        ticker_stats      dict       — per-ticker direction accuracy & contribution
        rebalance_log     list[dict] — every rebalance event
        recommendations   list[str]  — improvement suggestions
    """
    from config import MODEL_DIR
    from data.cache import load_price_history
    from features.engineer import build_feature_frame
    from src.core.models import predict_with_uncertainty

    import pickle

    def _log(pct, msg):
        if progress_callback:
            progress_callback(pct, msg)

    # ── 1. Build per-ticker prediction time series ────────────────────────────
    _log(0.02, "Fetching price data…")
    ticker_series: dict[str, pd.DataFrame] = {}

    valid_tickers = []
    skipped: dict[str, str] = {}
    for i, ticker in enumerate(tickers):
        _log(0.02 + 0.30 * i / len(tickers), f"Building features for {ticker}…")
        try:
            model_path = MODEL_DIR / f"{ticker.upper()}_h{horizon}.pkl"
            if not model_path.exists():
                skipped[ticker.upper()] = f"no model file {model_path.name}"
                continue
            with open(model_path, "rb") as fh:
                bundle = pickle.load(fh)

            feature_cols = bundle.get("approved_feature_columns") or bundle.get("feature_columns", [])
            model = bundle.get("model")
            if model is None or not feature_cols:
                skipped[ticker.upper()] = "model bundle missing model or feature columns"
                continue

            prices = _trim_to_period(load_price_history(ticker), period)
            if prices.empty or "Close" not in prices.columns:
                skipped[ticker.upper()] = "no cached price history"
                continue

            feat_frame = build_feature_frame(ticker, period=period)
            feat_frame.index = pd.to_datetime(feat_frame.index)

            close_series = pd.to_numeric(prices["Close"], errors="coerce")
            close_series.index = pd.to_datetime(close_series.index)

            # Align on common dates
            common = feat_frame.index.intersection(close_series.index)
            if len(common) < horizon + 20:
                skipped[ticker.upper()] = f"only {len(common)} overlapping feature/price rows"
                continue
            feat_frame = feat_frame.loc[common]
            close_series = close_series.loc[common]

            # Forward return for each row (actual outcome, horizon bars ahead)
            fwd_return = close_series.pct_change(horizon).shift(-horizon)

            # Generate predictions for every row using the trained model
            X = feat_frame[[c for c in feature_cols if c in feat_frame.columns]].ffill().bfill().values
            missing = [c for c in feature_cols if c not in feat_frame.columns]
            if missing:
                # Pad missing columns with 0
                X_full = np.zeros((len(feat_frame), len(feature_cols)))
                present_idx = [j for j, c in enumerate(feature_cols) if c in feat_frame.columns]
                for k, j in enumerate(present_idx):
                    X_full[:, j] = X[:, k] if k < X.shape[1] else 0.0
                X = X_full

            X = np.nan_to_num(X.astype(float), nan=0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                point_pred, lb, ub = predict_with_uncertainty(model, X)

            # Build per-date series
            pred_ret = pd.Series(point_pred, index=feat_frame.index)
            # Same calibrated confidence as live inference (models/calibration.py);
            # the old band-width ratio was a constant 0.463 for XGBoost models.
            from models.calibration import calibrated_confidence

            conf = pred_ret.apply(lambda z, t=ticker: calibrated_confidence(z, ticker=t))

            direction = pred_ret.apply(lambda v: "up" if v > 0 else "down")

            ticker_series[ticker.upper()] = pd.DataFrame({
                "pred_ret": pred_ret,
                "confidence": conf,
                "direction": direction,
                "actual_ret": fwd_return,
                "close": close_series,
            })
            valid_tickers.append(ticker.upper())
        except Exception as exc:
            skipped[ticker.upper()] = f"{type(exc).__name__}: {exc}"
            continue

    if not valid_tickers:
        detail = "; ".join(f"{t}: {why}" for t, why in skipped.items())
        return _empty_result(
            "No valid tickers with trained models found." + (f" ({detail})" if detail else "")
        )

    # ── 2. Fetch SPY benchmark ────────────────────────────────────────────────
    _log(0.35, "Fetching SPY benchmark…")
    spy_prices = _fetch_spy(period=period)

    # ── 3. Find common date range and rebalance dates ─────────────────────────
    all_dates = sorted(set.intersection(*[set(df.index) for df in ticker_series.values()]))
    if len(all_dates) < rebalance_every + horizon:
        return _empty_result("Not enough overlapping dates across tickers.")

    all_dates = pd.DatetimeIndex(all_dates)
    # Build rebalance schedule: every `rebalance_every` trading days
    rebalance_dates = all_dates[::rebalance_every]

    # ── 4. Simulate portfolio ─────────────────────────────────────────────────
    _log(0.40, "Simulating portfolio…")
    portfolio_value = capital
    spy_value = capital

    equity_curve: list[tuple] = [(rebalance_dates[0], portfolio_value)]
    spy_curve: list[tuple] = [(rebalance_dates[0], spy_value)]
    rebalance_log: list[dict] = []
    period_returns: list[float] = []
    spy_period_returns: list[float] = []
    ticker_direction_hits: dict[str, list[int]] = {t: [] for t in valid_tickers}

    for i, rdate in enumerate(rebalance_dates[:-1]):
        _log(0.40 + 0.45 * i / len(rebalance_dates), f"Rebalancing {rdate.date()}…")
        next_date = rebalance_dates[i + 1]

        # Collect predictions available on rdate for each ticker
        positions: list[dict] = []
        for ticker in valid_tickers:
            df = ticker_series[ticker]
            if rdate not in df.index:
                continue
            row = df.loc[rdate]
            conf = float(row["confidence"])
            pred = float(row["pred_ret"])
            actual = float(row["actual_ret"]) if not pd.isna(row["actual_ret"]) else None
            direction = str(row["direction"])

            if conf < confidence_threshold:
                continue
            if direction == "down" and not allow_shorts:
                continue

            weight_sign = 1.0 if direction == "up" else -1.0
            positions.append({
                "ticker": ticker,
                "direction": direction,
                "pred_ret": pred,
                "confidence": conf,
                "conviction": conf,
                "actual_ret": actual,
                "weight_sign": weight_sign,
            })

        # Normalize convictions to weights
        if positions:
            total_conv = sum(p["conviction"] for p in positions)
            for p in positions:
                p["weight"] = p["conviction"] / total_conv * p["weight_sign"]

            # Portfolio period return = weighted actual returns
            port_ret = sum(
                p["weight"] * p["actual_ret"]
                for p in positions
                if p["actual_ret"] is not None
            )
            # Track directional accuracy per ticker
            for p in positions:
                if p["actual_ret"] is not None:
                    hit = 1 if (p["actual_ret"] * p["pred_ret"] > 0) else 0
                    ticker_direction_hits[p["ticker"]].append(hit)
        else:
            # No qualifying signals → hold cash (0% return)
            port_ret = 0.0

        # SPY return for the same period
        spy_ret = _compute_spy_return(spy_prices, rdate, next_date)

        portfolio_value *= (1 + port_ret)
        if spy_ret is not None:
            spy_value *= (1 + spy_ret)
        period_returns.append(port_ret)
        spy_period_returns.append(spy_ret if spy_ret is not None else 0.0)

        equity_curve.append((next_date, portfolio_value))
        spy_curve.append((next_date, spy_value))
        rebalance_log.append({
            "date": str(rdate.date()),
            "positions": len(positions),
            "port_ret": round(port_ret * 100, 3),
            "spy_ret": round((spy_ret or 0) * 100, 3),
            "holdings": [
                {"ticker": p["ticker"], "direction": p["direction"],
                 "weight": round(p["weight"], 3), "actual_ret": round((p["actual_ret"] or 0) * 100, 2)}
                for p in positions
            ],
        })

    # ── 5. Compute metrics ────────────────────────────────────────────────────
    _log(0.88, "Computing metrics…")
    eq_series = pd.Series(
        [v for _, v in equity_curve],
        index=pd.DatetimeIndex([d for d, _ in equity_curve]),
    )
    spy_series = pd.Series(
        [v for _, v in spy_curve],
        index=pd.DatetimeIndex([d for d, _ in spy_curve]),
    )

    periods_per_year = 252 / rebalance_every
    port_arr = np.array(period_returns)
    spy_arr = np.array(spy_period_returns)

    metrics = {
        "total_return": float((portfolio_value - capital) / capital),
        "spy_total_return": float((spy_value - capital) / capital),
        "annualized_return": float(_annualized(port_arr, periods_per_year)),
        "spy_annualized_return": float(_annualized(spy_arr, periods_per_year)),
        "sharpe": float(_sharpe(port_arr, periods_per_year)),
        "spy_sharpe": float(_sharpe(spy_arr, periods_per_year)),
        "max_drawdown": float(_max_drawdown(eq_series)),
        "spy_max_drawdown": float(_max_drawdown(spy_series)),
        "win_rate": float(np.mean(port_arr > 0)) if len(port_arr) else 0.0,
        "beat_spy_rate": float(np.mean(port_arr > spy_arr)) if len(port_arr) else 0.0,
        "calmar": float(_calmar(_annualized(port_arr, periods_per_year), _max_drawdown(eq_series))),
        "rebalances": len(period_returns),
        "tickers_traded": valid_tickers,
        "confidence_threshold": confidence_threshold,
        "horizon": horizon,
        "in_sample_warning": True,
    }

    # Per-ticker stats
    ticker_stats: dict[str, dict] = {}
    for ticker in valid_tickers:
        hits = ticker_direction_hits[ticker]
        n = len(hits)
        ticker_stats[ticker] = {
            "n_trades": n,
            "direction_accuracy": round(sum(hits) / n, 3) if n else None,
        }

    # ── 6. Recommendations ───────────────────────────────────────────────────
    _log(0.95, "Generating recommendations…")
    recommendations = _generate_recommendations(metrics, ticker_stats, port_arr, spy_arr)

    _log(1.0, "Done.")
    return {
        "equity_curve": eq_series,
        "spy_curve": spy_series,
        "metrics": metrics,
        "ticker_stats": ticker_stats,
        "rebalance_log": rebalance_log,
        "recommendations": recommendations,
        "valid_tickers": valid_tickers,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _trim_to_period(frame: pd.DataFrame, period: str) -> pd.DataFrame:
    """Keep only rows inside a yfinance-style lookback window ("6mo", "1y", "5y").

    load_price_history() returns the full cached history, so the backtest's
    "History" setting is applied here.
    """
    if frame is None or frame.empty or not period:
        return frame
    period = period.strip().lower()
    try:
        if period.endswith("mo"):
            offset = pd.DateOffset(months=int(period[:-2]))
        elif period.endswith("y"):
            offset = pd.DateOffset(years=int(period[:-1]))
        elif period.endswith("d"):
            offset = pd.DateOffset(days=int(period[:-1]))
        else:
            return frame
    except ValueError:
        return frame
    index = pd.to_datetime(frame.index)
    cutoff = index.max() - offset
    return frame.loc[index >= cutoff]


def _fetch_spy(period: str = "5y") -> pd.Series | None:
    """Return SPY close prices as a Series.  Downloads if not cached."""
    try:
        from data.cache import load_price_history
        prices = _trim_to_period(load_price_history("SPY"), period)
        if prices.empty:
            raise ValueError("empty")
        close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
        close.index = pd.to_datetime(close.index)
        return close
    except Exception:
        pass

    # Fallback: yfinance direct
    try:
        import yfinance as yf
        spy = yf.download("SPY", period=period, auto_adjust=True, progress=False)
        if spy.empty:
            return None
        # yfinance ≥0.2 returns MultiIndex columns; flatten if needed
        close_col = spy["Close"]
        if isinstance(close_col, pd.DataFrame):
            close_col = close_col.iloc[:, 0]
        close = pd.to_numeric(close_col, errors="coerce").dropna()
        close.index = pd.to_datetime(close.index)
        return close
    except Exception:
        return None


def _compute_spy_return(
    spy_prices: pd.Series | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> float | None:
    if spy_prices is None or spy_prices.empty:
        return None
    try:
        after_start = spy_prices[spy_prices.index >= start]
        after_end = spy_prices[spy_prices.index >= end]
        if after_start.empty or after_end.empty:
            return None
        p0 = float(after_start.iloc[0])
        p1 = float(after_end.iloc[0])
        return (p1 - p0) / p0 if p0 > 0 else None
    except Exception:
        return None


def _annualized(returns: np.ndarray, periods_per_year: float) -> float:
    if len(returns) == 0:
        return 0.0
    cum = np.prod(1 + returns)
    n_years = len(returns) / periods_per_year
    return float(cum ** (1 / n_years) - 1) if n_years > 0 else 0.0


def _sharpe(returns: np.ndarray, periods_per_year: float, rf: float = 0.045) -> float:
    if len(returns) < 2:
        return 0.0
    rf_per_period = rf / periods_per_year
    excess = returns - rf_per_period
    std = float(np.std(excess, ddof=1))
    if std < 1e-9:
        return 0.0
    return float(np.mean(excess) / std * math.sqrt(periods_per_year))


def _max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max
    return float(drawdown.min())


def _calmar(ann_return: float, max_dd: float) -> float:
    if max_dd >= 0 or max_dd < -1:
        return 0.0
    return ann_return / abs(max_dd)


def _generate_recommendations(
    metrics: dict,
    ticker_stats: dict,
    port_arr: np.ndarray,
    spy_arr: np.ndarray,
) -> list[str]:
    recs: list[str] = []

    sharpe = metrics.get("sharpe", 0)
    total_ret = metrics.get("total_return", 0)
    spy_ret = metrics.get("spy_total_return", 0)
    max_dd = metrics.get("max_drawdown", 0)
    beat_spy = metrics.get("beat_spy_rate", 0)
    win_rate = metrics.get("win_rate", 0)

    # Sharpe
    if sharpe >= 1.5:
        recs.append("Sharpe > 1.5 is strong — consider increasing position sizes or reducing the confidence threshold slightly to capture more trades.")
    elif sharpe >= 0.8:
        recs.append("Sharpe is decent (0.8–1.5). To improve: tighten the confidence threshold to 0.50+ to cut low-quality trades.")
    elif sharpe >= 0.3:
        recs.append("Sharpe is weak (0.3–0.8). The model has some edge but noise is dominating. Try: (1) raising confidence threshold to 0.60, (2) switching to 1D rebalancing for tickers with high 1D accuracy, (3) adding sector-neutral constraints.")
    else:
        recs.append("Sharpe is near zero or negative. The directional signals are not strong enough to overcome transaction costs. Priority: retrain models with longer history (5y), add regime filters (avoid trading when VIX > 30), and prune tickers with < 55% direction accuracy.")

    # vs SPY
    if total_ret > spy_ret:
        alpha = total_ret - spy_ret
        recs.append(f"Model outperformed SPY by {alpha:.1%}. To lock in alpha: add a market-neutral leg by sizing longs relative to a SPY short hedge.")
    else:
        lag = spy_ret - total_ret
        recs.append(f"Model lagged SPY by {lag:.1%}. The biggest lever is avoiding flat/wrong-direction periods — add a regime filter: skip trading when SPX is below its 50-day MA.")

    # Drawdown
    if max_dd < -0.15:
        recs.append(f"Max drawdown {max_dd:.1%} is large. Add a stop-loss rule: if portfolio drops 8% from peak in a month, cut all positions to cash for one rebalance period.")
    elif max_dd < -0.08:
        recs.append(f"Max drawdown {max_dd:.1%} is moderate. Consider a 5% trailing stop per position.")
    else:
        recs.append(f"Max drawdown {max_dd:.1%} is well-controlled.")

    # Beat rate
    if beat_spy < 0.45:
        recs.append("Losing to SPY more than 55% of rebalance periods. Focus on tickers where 5D direction accuracy > 60% — those are your actual signal sources.")

    # Ticker-level
    best = sorted(
        [(t, s["direction_accuracy"]) for t, s in ticker_stats.items() if s.get("direction_accuracy") is not None],
        key=lambda x: x[1], reverse=True,
    )
    worst = [t for t, acc in best if acc < 0.50]
    best_tickers = [f"{t} ({acc:.0%})" for t, acc in best[:3]]
    if best_tickers:
        recs.append(f"Best signal tickers: {', '.join(best_tickers)}. Increase their weight or reduce confidence threshold for these specifically.")
    if worst:
        recs.append(f"Tickers below 50% accuracy: {', '.join(worst)}. Retrain with longer period ('5y'), add earnings calendar awareness, or drop them from the universe.")

    # Win rate vs beat rate consistency
    if win_rate > 0.55 and beat_spy < 0.45:
        recs.append("Win rate (positive return periods) is high but you still lag SPY. This suggests returns are positive but small — the model is right but the moves it captures are smaller than the market. Try longer horizon (10D) to capture more of each move.")

    recs.append(
        "Architecture suggestion: ensemble the XGBoost model with a simple momentum signal "
        "(5D momentum direction). When both agree, confidence is often higher and accuracy improves."
    )

    return recs


def _empty_result(reason: str) -> dict[str, Any]:
    return {
        "equity_curve": pd.Series(dtype=float),
        "spy_curve": pd.Series(dtype=float),
        "metrics": {},
        "ticker_stats": {},
        "rebalance_log": [],
        "recommendations": [reason],
        "valid_tickers": [],
        "error": reason,
    }
