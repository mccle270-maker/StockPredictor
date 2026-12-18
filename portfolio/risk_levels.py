"""Per-stock stop-loss and take-profit levels scaled to each stock's own volatility.

A flat 8% stop means very different things for KO (a 2–3 week move) and NVDA
(an ordinary day). Here each level is a multiple of the stock's *typical move*
over the model's holding horizon:

    typical_move = stdev(last 20 daily returns) × sqrt(horizon_days)
    stop_pct     = stop_mult × typical_move     (clamped to [MIN_STOP, MAX_STOP])
    take_pct     = take_mult × typical_move     (clamped to [MIN_TAKE, MAX_TAKE])

The multipliers are set per portfolio mode in config.py and can be changed in the
Portfolio tab. The same function feeds both the UI and the paper trader, so what
you see is what it trades on.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from config import STOP_MULT_BY_MODE, TAKE_MULT_BY_MODE

VOL_WINDOW_DAYS = 20
HORIZON_DAYS = 5          # the primary model predicts 5 trading days ahead
MIN_STOP, MAX_STOP = 0.03, 0.35
MIN_TAKE, MAX_TAKE = 0.04, 0.60
# Used when a stock has too little price history to measure (≈ a 30%-vol stock).
FALLBACK_DAILY_VOL = 0.019


def default_multipliers(mode: str) -> tuple[float, float]:
    return STOP_MULT_BY_MODE.get(mode, 2.0), TAKE_MULT_BY_MODE.get(mode, 3.0)


def daily_volatility(ticker: str, window: int = VOL_WINDOW_DAYS) -> float | None:
    """Standard deviation of the last `window` daily returns from cached prices."""
    from data.cache import load_price_history

    try:
        prices = load_price_history(ticker)
    except Exception:
        return None
    if prices is None or prices.empty or "Close" not in prices:
        return None
    close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
    rets = close.pct_change().dropna().tail(window)
    if len(rets) < max(10, window // 2):
        return None
    vol = float(rets.std())
    return vol if math.isfinite(vol) and vol > 0 else None


def risk_levels(
    ticker: str,
    stop_mult: float,
    take_mult: float,
    *,
    daily_vol: float | None = None,
    horizon_days: int = HORIZON_DAYS,
) -> dict[str, Any]:
    """Stop-loss / take-profit fractions for one stock.

    Returns {"stop_pct", "take_pct", "typical_move", "daily_vol", "estimated"}.
    """
    vol = daily_vol if daily_vol is not None else daily_volatility(ticker)
    estimated = vol is None
    if vol is None:
        vol = FALLBACK_DAILY_VOL
    move = vol * math.sqrt(horizon_days)
    return {
        "daily_vol": vol,
        "typical_move": move,
        "stop_pct": min(MAX_STOP, max(MIN_STOP, stop_mult * move)),
        "take_pct": min(MAX_TAKE, max(MIN_TAKE, take_mult * move)),
        "estimated": estimated,
    }


def price_levels(last_close: float, action: str, levels: dict[str, Any]) -> tuple[float | None, float | None]:
    """(stop_price, target_price) for a position. Shorts are mirrored."""
    if not last_close or last_close <= 0:
        return None, None
    if str(action).lower() == "short":
        return last_close * (1 + levels["stop_pct"]), last_close * (1 - levels["take_pct"])
    return last_close * (1 - levels["stop_pct"]), last_close * (1 + levels["take_pct"])
