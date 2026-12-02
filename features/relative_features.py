"""Sector-relative and SPY-relative feature engineering.

Timing assumption
-----------------
Predictions are generated after market close (scheduler fires at 16:30 ET).
Today's closing prices ARE available at prediction time.  However, all
features here apply `.shift(1)` so that at row t (today's date), every
feature reflects data through t-1 (yesterday's close).  This keeps the
training/inference convention identical and prevents any subtle look-ahead
leakage during walk-forward evaluation where the "last row" is today.

Missing data handling
---------------------
If the SPY or sector ETF DataFrame is empty (not yet fetched), the affected
feature columns are filled with NaN.  The existing drop_low_quality_features
in features/filter.py drops columns that are mostly NaN, so the pipeline
degrades gracefully — missing ETF data does not crash feature building.

Public API
----------
  add_sector_relative_features(df, spy_df, sector_etf_df) -> pd.DataFrame
"""

from __future__ import annotations

import numpy as np
import pandas as pd


_SECTOR_NULL_COLS = [
    "ret_1d_minus_sector",
    "ret_5d_minus_sector",
    "ret_10d_minus_sector",
    "ret_20d_minus_sector",
    "stock_vs_sector_zscore_20d",
    "beta_to_sector_60d",
    "corr_to_sector_20d",
    "sector_ret_1d",
    "sector_ret_5d",
    "sector_ret_20d",
    "sector_momentum_regime",
]

_SPY_NULL_COLS = [
    "ret_1d_minus_spy",
    "ret_5d_minus_spy",
    "ret_10d_minus_spy",
    "ret_20d_minus_spy",
    "stock_vs_spy_zscore_20d",
    "beta_to_spy_60d",
    "corr_to_spy_20d",
]

ALL_SECTOR_RELATIVE_COLUMNS = _SPY_NULL_COLS + _SECTOR_NULL_COLS


def _strip_tz(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_localize(None)
    return df


def _align_benchmark(stock_df: pd.DataFrame, etf_df: pd.DataFrame) -> pd.DataFrame | None:
    """Align ETF prices to the stock's date index.

    Returns a DataFrame aligned to stock_df.index with forward-fill, or None
    if etf_df is empty / missing the Close column.
    """
    if etf_df is None or etf_df.empty or "Close" not in etf_df.columns:
        return None
    etf = _strip_tz(etf_df.copy())
    stock = _strip_tz(stock_df)
    # Normalize to date (drop intraday time component if present)
    etf.index = pd.to_datetime(etf.index).normalize()
    aligned_idx = pd.to_datetime(stock.index).normalize()
    return etf.reindex(aligned_idx, method="ffill")


def _null_spy_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in _SPY_NULL_COLS:
        df[col] = np.nan
    return df


def _null_sector_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in _SECTOR_NULL_COLS:
        df[col] = np.nan
    return df


def add_sector_relative_features(
    df: pd.DataFrame,
    spy_df: pd.DataFrame | None,
    sector_etf_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Add 18 sector-relative and SPY-relative features to df.

    Parameters
    ----------
    df : stock OHLCV DataFrame, index must be DatetimeIndex.
    spy_df : SPY price DataFrame loaded from DB (may be None or empty).
    sector_etf_df : Sector ETF price DataFrame (e.g. XLK for AAPL).

    Returns
    -------
    df with new columns added in-place (copy returned).
    """
    df = df.copy()
    df.index = pd.to_datetime(df.index).normalize()

    stock_close = df["Close"]
    # Raw (unshifted) daily returns — used as intermediate for rolling stats.
    # .shift(1) is applied at the very end of each feature so that at row t
    # the feature reflects data through t-1.
    stock_r1 = stock_close.pct_change(1)

    # ── SPY-relative features ─────────────────────────────────────────────────
    spy_aligned = _align_benchmark(df, spy_df)
    if spy_aligned is None:
        df = _null_spy_features(df)
    else:
        spy_close = spy_aligned["Close"]
        spy_r1 = spy_close.pct_change(1)

        # Excess returns at multiple horizons
        for n in (1, 5, 10, 20):
            stock_rn = stock_close.pct_change(n)
            spy_rn   = spy_close.pct_change(n)
            df[f"ret_{n}d_minus_spy"] = (stock_rn - spy_rn).shift(1)

        # 20-day z-score of daily excess return
        excess_r1 = stock_r1 - spy_r1
        mu_20 = excess_r1.rolling(20).mean()
        sd_20 = excess_r1.rolling(20).std().replace(0, np.nan)
        df["stock_vs_spy_zscore_20d"] = ((excess_r1 - mu_20) / sd_20).shift(1)

        # 60-day beta: cov(stock, spy) / var(spy)
        cov_60 = stock_r1.rolling(60).cov(spy_r1)
        var_60 = spy_r1.rolling(60).var().replace(0, np.nan)
        df["beta_to_spy_60d"] = (cov_60 / var_60).shift(1)

        # 20-day rolling correlation
        df["corr_to_spy_20d"] = stock_r1.rolling(20).corr(spy_r1).shift(1)

    # ── Sector ETF-relative features ──────────────────────────────────────────
    sec_aligned = _align_benchmark(df, sector_etf_df)
    if sec_aligned is None:
        df = _null_sector_features(df)
    else:
        sec_close = sec_aligned["Close"]
        sec_r1 = sec_close.pct_change(1)

        # Excess returns at multiple horizons
        for n in (1, 5, 10, 20):
            stock_rn = stock_close.pct_change(n)
            sec_rn   = sec_close.pct_change(n)
            df[f"ret_{n}d_minus_sector"] = (stock_rn - sec_rn).shift(1)

        # 20-day z-score of daily excess return vs sector
        excess_r1_sec = stock_r1 - sec_r1
        mu_20_sec = excess_r1_sec.rolling(20).mean()
        sd_20_sec = excess_r1_sec.rolling(20).std().replace(0, np.nan)
        df["stock_vs_sector_zscore_20d"] = ((excess_r1_sec - mu_20_sec) / sd_20_sec).shift(1)

        # 60-day beta to sector ETF
        cov_60_sec = stock_r1.rolling(60).cov(sec_r1)
        var_60_sec = sec_r1.rolling(60).var().replace(0, np.nan)
        df["beta_to_sector_60d"] = (cov_60_sec / var_60_sec).shift(1)

        # 20-day rolling correlation to sector
        df["corr_to_sector_20d"] = stock_r1.rolling(20).corr(sec_r1).shift(1)

        # Absolute sector ETF return levels (useful as regime/context signal)
        df["sector_ret_1d"]  = sec_close.pct_change(1).shift(1)
        df["sector_ret_5d"]  = sec_close.pct_change(5).shift(1)
        df["sector_ret_20d"] = sec_close.pct_change(20).shift(1)

        # Binary momentum regime: sector ETF above its own 20-day MA
        sec_ma20 = sec_close.rolling(20).mean()
        df["sector_momentum_regime"] = (sec_close > sec_ma20).astype(int).shift(1)

    return df
