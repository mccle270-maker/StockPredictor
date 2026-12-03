"""Target variable factory for all supported training target types.

Timing guarantee
----------------
Every target type is computed as  close.shift(-h) / close - 1  (and variants
thereof).  This is an inherently forward-looking quantity — it IS the label we
are trying to predict.  Features, by contrast, are all .shift(+1) so they
never contain same-day or future price information.  There is no leakage from
features into targets or vice-versa.

The last `horizon` rows of every target series will be NaN (the future window
has not yet closed).  build_training_dataset() calls dropna(), so those rows
are automatically excluded from training.

Supported target types
----------------------
  raw_forward_return          reg  — raw h-day forward return
  vol_scaled_forward_return   reg  — return / realized vol_20d  (current prod)
  spy_relative_forward_return reg  — stock fwd - SPY fwd
  sector_relative_forward_return reg — stock fwd - sector ETF fwd
  sector_relative_vol_scaled  reg  — (stock fwd - sector fwd) / vol_20d
  direction_classification    clf  — 1 if fwd > 0 else 0
  quantile_classification     clf  — 1 top tercile / 0 middle / -1 bottom
  triple_barrier              clf  — +1 TP hit / -1 SL hit / 0 timeout
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class TargetResult:
    """Holds everything downstream code needs from a target computation."""
    y: pd.Series               # the actual training label (may be scaled/classified)
    raw_return: pd.Series      # always the raw h-day forward return (for Sharpe + scoring)
    target_type: str
    task: str                  # "reg" or "clf"
    metadata: dict[str, Any] = field(default_factory=dict)


# ── Public entry point ────────────────────────────────────────────────────────

def build_target(
    prices: pd.DataFrame,
    *,
    horizon: int = 5,
    target_type: str = "vol_scaled_forward_return",
    spy_prices: pd.DataFrame | None = None,
    sector_etf_prices: pd.DataFrame | None = None,
    barrier_width: float = 0.02,
    vol_window: int = 20,
) -> TargetResult:
    """Compute the training target for `prices` using the specified target type.

    Parameters
    ----------
    prices : OHLCV DataFrame indexed by date (Close column required).
    horizon : look-ahead window in trading days.
    target_type : one of the supported strings above.
    spy_prices : SPY price DataFrame (needed for spy_relative targets).
    sector_etf_prices : sector ETF DataFrame (needed for sector_relative targets).
    barrier_width : fraction for triple-barrier take-profit / stop-loss.
    vol_window : rolling window for realized volatility denominator.

    Returns
    -------
    TargetResult with `.y` (training label), `.raw_return`, `.task`, `.metadata`.
    """
    close = _to_clean_close(prices)
    raw_fwd = _raw_forward_return(close, horizon)

    metadata: dict[str, Any] = {
        "target_type": target_type,
        "horizon": horizon,
        "vol_window": vol_window,
        "barrier_width": barrier_width,
    }

    if target_type == "raw_forward_return":
        return TargetResult(
            y=raw_fwd, raw_return=raw_fwd, target_type=target_type,
            task="reg", metadata=metadata,
        )

    if target_type == "vol_scaled_forward_return":
        vol = _realized_vol(close, vol_window)
        y = (raw_fwd / vol).replace([np.inf, -np.inf], np.nan)
        return TargetResult(
            y=y, raw_return=raw_fwd, target_type=target_type,
            task="reg", metadata=metadata,
        )

    if target_type == "spy_relative_forward_return":
        spy_fwd = _benchmark_forward_return(spy_prices, close.index, horizon, "SPY")
        y = (raw_fwd - spy_fwd).dropna()
        metadata["benchmark"] = "SPY"
        return TargetResult(
            y=y, raw_return=raw_fwd, target_type=target_type,
            task="reg", metadata=metadata,
        )

    if target_type == "sector_relative_forward_return":
        sec_fwd = _benchmark_forward_return(sector_etf_prices, close.index, horizon, "sector_etf")
        y = (raw_fwd - sec_fwd).dropna()
        metadata["benchmark"] = "sector_etf"
        return TargetResult(
            y=y, raw_return=raw_fwd, target_type=target_type,
            task="reg", metadata=metadata,
        )

    if target_type == "sector_relative_vol_scaled":
        sec_fwd = _benchmark_forward_return(sector_etf_prices, close.index, horizon, "sector_etf")
        excess = (raw_fwd - sec_fwd)
        vol = _realized_vol(close, vol_window)
        y = (excess / vol).replace([np.inf, -np.inf], np.nan)
        metadata["benchmark"] = "sector_etf"
        return TargetResult(
            y=y, raw_return=raw_fwd, target_type=target_type,
            task="reg", metadata=metadata,
        )

    if target_type == "direction_classification":
        y = (raw_fwd > 0).astype(int)
        y[raw_fwd.isna()] = np.nan
        return TargetResult(
            y=y, raw_return=raw_fwd, target_type=target_type,
            task="clf", metadata=metadata,
        )

    if target_type == "quantile_classification":
        y = _quantile_labels(raw_fwd)
        return TargetResult(
            y=y, raw_return=raw_fwd, target_type=target_type,
            task="clf", metadata={**metadata, "classes": [-1, 0, 1]},
        )

    if target_type == "triple_barrier":
        y = _triple_barrier_labels(prices, horizon=horizon, width=barrier_width)
        return TargetResult(
            y=y, raw_return=raw_fwd, target_type=target_type,
            task="clf", metadata={**metadata, "classes": [-1, 0, 1]},
        )

    raise ValueError(
        f"Unknown target_type={target_type!r}. "
        f"Valid options: raw_forward_return, vol_scaled_forward_return, "
        f"spy_relative_forward_return, sector_relative_forward_return, "
        f"sector_relative_vol_scaled, direction_classification, "
        f"quantile_classification, triple_barrier"
    )


# ── Legacy shim ───────────────────────────────────────────────────────────────

def build_target_legacy(prices: pd.DataFrame, *, horizon: int = 5) -> pd.Series:
    """Thin wrapper preserving the old call signature used by src/core/features.py callers.

    Returns a plain Series (raw forward return), identical to the original
    build_target() before this refactor.  Only kept so that code outside the
    refactored pipeline doesn't break during transition.
    """
    close = _to_clean_close(prices)
    return _raw_forward_return(close, horizon)


# ── Target type helpers ───────────────────────────────────────────────────────

def _to_clean_close(prices: pd.DataFrame) -> pd.Series:
    if "Close" not in prices.columns:
        raise ValueError("prices DataFrame must have a 'Close' column")
    close = pd.to_numeric(prices["Close"], errors="coerce")
    close.index = pd.to_datetime(close.index).normalize()
    return close


def _raw_forward_return(close: pd.Series, horizon: int) -> pd.Series:
    """h-day forward return: close[t+h]/close[t] - 1.

    The last `horizon` entries will be NaN — they are excluded during training
    via dropna().  This is by design: the future window hasn't closed yet.
    """
    return close.pct_change(horizon).shift(-horizon)


def _realized_vol(close: pd.Series, window: int) -> pd.Series:
    """Backward-looking realized volatility at each date.

    At row t, this uses daily returns from t-(window-1) through t.
    This is always past data relative to the forward-looking target
    at t+horizon, so there is no look-ahead leakage.
    """
    vol = close.pct_change().rolling(window).std()
    return vol.replace(0.0, np.nan)


def _benchmark_forward_return(
    etf_prices: pd.DataFrame | None,
    stock_index: pd.Index,
    horizon: int,
    label: str,
) -> pd.Series:
    """Forward return of a benchmark ETF aligned to the stock's date index.

    Returns NaN-series if etf_prices is missing or has no Close column.
    """
    if etf_prices is None or etf_prices.empty or "Close" not in etf_prices.columns:
        return pd.Series(np.nan, index=stock_index, name=f"{label}_fwd_{horizon}d")

    etf_close = pd.to_numeric(etf_prices["Close"], errors="coerce")
    etf_close.index = pd.to_datetime(etf_prices.index).normalize()
    if etf_close.index.tz is not None:
        etf_close.index = etf_close.index.tz_localize(None)

    # Align to stock index (forward-fill for any trading calendar gaps)
    aligned = etf_close.reindex(
        pd.to_datetime(stock_index).normalize(), method="ffill"
    )
    return aligned.pct_change(horizon).shift(-horizon)


def _quantile_labels(raw_fwd: pd.Series) -> pd.Series:
    """Map raw forward returns to tercile labels: -1 / 0 / 1.

    Uses the distribution of the full available return series (excluding NaN).
    This is a valid approach for single-stock time-series because we are ranking
    each date's return against the historical distribution of that same stock —
    not against a cross-section of different stocks on the same date.
    """
    non_nan = raw_fwd.dropna()
    if non_nan.empty:
        return pd.Series(np.nan, index=raw_fwd.index, name=raw_fwd.name)

    q33 = non_nan.quantile(1 / 3)
    q67 = non_nan.quantile(2 / 3)

    labels = pd.Series(np.nan, index=raw_fwd.index)
    labels[raw_fwd <= q33] = -1
    labels[(raw_fwd > q33) & (raw_fwd <= q67)] = 0
    labels[raw_fwd > q67] = 1
    labels[raw_fwd.isna()] = np.nan
    return labels


def _triple_barrier_labels(
    prices: pd.DataFrame,
    *,
    horizon: int,
    width: float,
) -> pd.Series:
    """Compute triple-barrier labels for every row.

    For date t:
      - Take-profit barrier: close[t] * (1 + width)
      - Stop-loss barrier:   close[t] * (1 - width)
      - Within the next `horizon` trading days, check which barrier is hit first.
        If High[t+k] >= TP → label 1
        If Low[t+k]  <= SL → label -1
        If neither hits within horizon → label 0 (timeout)

    Uses High and Low prices to detect intra-day barrier touches.
    Falls back to using Close only if High/Low are missing.

    No look-ahead concern: the label IS the future event we want to predict.
    Features are all computed from past prices only.
    """
    close = _to_clean_close(prices)
    if "High" in prices.columns and "Low" in prices.columns:
        high = pd.to_numeric(prices["High"], errors="coerce")
        low  = pd.to_numeric(prices["Low"],  errors="coerce")
        high.index = pd.to_datetime(high.index).normalize()
        low.index  = pd.to_datetime(low.index).normalize()
    else:
        high = close
        low  = close

    n = len(close)
    labels = np.full(n, np.nan)
    close_arr = close.values
    high_arr  = high.reindex(close.index, method="ffill").values
    low_arr   = low.reindex(close.index, method="ffill").values

    for i in range(n - horizon):
        entry = close_arr[i]
        if np.isnan(entry) or entry <= 0:
            continue
        tp = entry * (1.0 + width)
        sl = entry * (1.0 - width)
        label = 0  # default: timeout
        for k in range(1, horizon + 1):
            j = i + k
            if j >= n:
                break
            if not np.isnan(high_arr[j]) and high_arr[j] >= tp:
                label = 1
                break
            if not np.isnan(low_arr[j]) and low_arr[j] <= sl:
                label = -1
                break
        labels[i] = label

    return pd.Series(labels, index=close.index, name=f"triple_barrier_h{horizon}")


# ── Inference helpers ─────────────────────────────────────────────────────────

def unscale_prediction(
    model_output: float,
    target_type: str,
    vol_20d: float | None = None,
) -> dict[str, Any]:
    """Convert a raw model output value to a display-ready return estimate.

    Parameters
    ----------
    model_output : raw number from model.predict() — may be a z-score, excess
                   return, or class probability depending on target_type.
    target_type : the string stored in the model bundle's metadata.
    vol_20d : realized daily vol at inference time (needed for vol-scaled targets).

    Returns
    -------
    dict with:
      pred_return    — best estimate of raw dollar return (may be NaN for clf types)
      pred_z_score   — raw model output (always preserved)
      task           — "reg" or "clf"
      direction      — "up" or "down"
    """
    pred_z = model_output
    task = "clf" if target_type in (
        "direction_classification", "quantile_classification", "triple_barrier"
    ) else "reg"

    if target_type == "vol_scaled_forward_return":
        # Model output is a return z-score; multiply by vol to get raw return
        if vol_20d and vol_20d > 0:
            pred_return = model_output * vol_20d
        else:
            pred_return = model_output  # best fallback without vol

    elif target_type in (
        "spy_relative_forward_return",
        "sector_relative_forward_return",
    ):
        # Model output is excess return over benchmark. We can't know the
        # benchmark's future return at inference time, so pred_return is the
        # excess return itself (useful for ranking, not for price targets).
        pred_return = model_output

    elif target_type == "sector_relative_vol_scaled":
        # Vol-scaled excess return — unscale vol
        if vol_20d and vol_20d > 0:
            pred_return = model_output * vol_20d
        else:
            pred_return = model_output

    elif target_type == "raw_forward_return":
        pred_return = model_output

    elif target_type in ("direction_classification",):
        # model_output is prob(up) for binary classifier
        pred_return = model_output - 0.5   # centered around 0

    elif target_type in ("quantile_classification", "triple_barrier"):
        # model_output is a class label or class probability
        # Map: -1 → down signal, 0 → neutral, 1 → up signal
        pred_return = float(model_output) * 0.01  # small magnitude, direction preserved

    else:
        pred_return = model_output

    direction = "up" if pred_return >= 0 else "down"
    return {
        "pred_return": float(pred_return),
        "pred_z_score": float(pred_z),
        "task": task,
        "direction": direction,
        "target_type": target_type,
    }


# ── Scoring helpers ───────────────────────────────────────────────────────────

def prediction_was_correct(
    pred_return: float,
    actual_return: float,
    target_type: str,
) -> bool | None:
    """Return True/False/None based on whether the direction prediction was correct.

    For regression targets: sign(pred) == sign(actual).
    For classification targets: pred label matches realized label (> 0 → up).
    Returns None if either value is NaN or the target type gives no clear signal.
    """
    if np.isnan(pred_return) or np.isnan(actual_return):
        return None
    if target_type in ("direction_classification",):
        # pred_return here is prob(up) - 0.5; actual_return is raw fwd return
        pred_dir = pred_return >= 0
        actual_dir = actual_return > 0
        return pred_dir == actual_dir
    # Default for regression and other types
    pred_dir = pred_return >= 0
    actual_dir = actual_return > 0
    return pred_dir == actual_dir


# ── Target type registry ──────────────────────────────────────────────────────

VALID_TARGET_TYPES = frozenset({
    "raw_forward_return",
    "vol_scaled_forward_return",
    "spy_relative_forward_return",
    "sector_relative_forward_return",
    "sector_relative_vol_scaled",
    "direction_classification",
    "quantile_classification",
    "triple_barrier",
})

TARGET_TASKS: dict[str, str] = {
    "raw_forward_return": "reg",
    "vol_scaled_forward_return": "reg",
    "spy_relative_forward_return": "reg",
    "sector_relative_forward_return": "reg",
    "sector_relative_vol_scaled": "reg",
    "direction_classification": "clf",
    "quantile_classification": "clf",
    "triple_barrier": "clf",
}
