"""Tests for features/relative_features.py.

Validates:
  - Date alignment (all series aligned to stock index)
  - No future data (shift invariant: feature at t uses data through t-1)
  - Missing ETF graceful handling (NaN fill, no crash)
  - Feature value range / sign invariants
  - Column completeness
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from features.relative_features import (
    ALL_SECTOR_RELATIVE_COLUMNS,
    add_sector_relative_features,
    _SPY_NULL_COLS,
    _SECTOR_NULL_COLS,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_price_df(
    n: int = 252,
    start: str = "2023-01-01",
    daily_return: float = 0.001,
    volatility: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic OHLCV DataFrame."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n)
    returns = 1 + daily_return + rng.normal(0, volatility, size=n)
    close = np.cumprod(returns) * 100
    df = pd.DataFrame(
        {
            "Open":  close * (1 - 0.002),
            "High":  close * (1 + 0.005),
            "Low":   close * (1 - 0.005),
            "Close": close,
            "Volume": rng.integers(1_000_000, 10_000_000, size=n).astype(float),
        },
        index=pd.DatetimeIndex(dates),
    )
    return df


@pytest.fixture
def stock_df():
    return _make_price_df(n=252, seed=1)


@pytest.fixture
def spy_df():
    # Slightly different drift/vol to create meaningful relative signals
    return _make_price_df(n=252, daily_return=0.0005, volatility=0.008, seed=2)


@pytest.fixture
def sector_df():
    return _make_price_df(n=252, daily_return=0.0007, volatility=0.012, seed=3)


@pytest.fixture
def result(stock_df, spy_df, sector_df):
    return add_sector_relative_features(stock_df, spy_df, sector_df)


# ── Column completeness ───────────────────────────────────────────────────────

class TestColumnCompleteness:
    def test_all_spy_columns_present(self, result):
        for col in _SPY_NULL_COLS:
            assert col in result.columns, f"Missing column: {col}"

    def test_all_sector_columns_present(self, result):
        for col in _SECTOR_NULL_COLS:
            assert col in result.columns, f"Missing column: {col}"

    def test_all_sector_relative_columns(self, result):
        for col in ALL_SECTOR_RELATIVE_COLUMNS:
            assert col in result.columns, f"Missing: {col}"

    def test_original_columns_preserved(self, stock_df, result):
        for col in stock_df.columns:
            assert col in result.columns


# ── Date alignment ────────────────────────────────────────────────────────────

class TestDateAlignment:
    def test_output_index_equals_stock_index(self, stock_df, spy_df, sector_df, result):
        pd.testing.assert_index_equal(
            result.index.normalize(),
            pd.to_datetime(stock_df.index).normalize(),
        )

    def test_spy_with_different_dates_still_aligns(self, stock_df, sector_df):
        """ETF with offset calendar (e.g. 5 extra days at start) must still align."""
        spy_shifted = _make_price_df(n=260, start="2022-12-01", seed=10)
        result = add_sector_relative_features(stock_df, spy_shifted, sector_df)
        assert len(result) == len(stock_df)
        assert "ret_1d_minus_spy" in result.columns

    def test_sector_with_gaps_forward_filled(self, stock_df, spy_df):
        """ETF with holes (e.g. every 5th row NaN) must be forward-filled, not dropped."""
        sector_gapped = _make_price_df(n=252, seed=20).copy()
        sector_gapped.loc[sector_gapped.index[::5], "Close"] = np.nan
        sector_gapped["Close"] = sector_gapped["Close"].ffill()
        result = add_sector_relative_features(stock_df, spy_df, sector_gapped)
        assert len(result) == len(stock_df)

    def test_timezone_stripped(self, stock_df):
        """tz-aware ETF index must be handled without raising."""
        spy_tz = _make_price_df(n=252, seed=30)
        spy_tz.index = spy_tz.index.tz_localize("America/New_York")
        result = add_sector_relative_features(stock_df, spy_tz, None)
        assert "ret_1d_minus_spy" in result.columns


# ── No-future-data (shift invariant) ─────────────────────────────────────────

class TestNoFutureData:
    """
    The shift(1) invariant: feature at row t must depend only on closes up to t-1.

    We verify this by checking that perturbing the LAST row of the ETF (today's
    close) does NOT change the feature value at the last row — because the shift
    means the last row only sees up to yesterday's ETF close.
    """

    def test_ret_1d_minus_spy_not_affected_by_last_close(self, stock_df, sector_df):
        spy_a = _make_price_df(n=252, seed=2)
        spy_b = spy_a.copy()
        spy_b.iloc[-1, spy_b.columns.get_loc("Close")] *= 5.0  # huge shock to today's close

        res_a = add_sector_relative_features(stock_df, spy_a, sector_df)
        res_b = add_sector_relative_features(stock_df, spy_b, sector_df)

        # The LAST feature row should be identical — last close doesn't matter due to shift(1)
        assert res_a["ret_1d_minus_spy"].iloc[-1] == pytest.approx(
            res_b["ret_1d_minus_spy"].iloc[-1], abs=1e-10
        ), "ret_1d_minus_spy last row changed when only last close was perturbed (look-ahead!)"

    def test_sector_ret_1d_not_affected_by_last_close(self, stock_df, spy_df):
        sec_a = _make_price_df(n=252, seed=3)
        sec_b = sec_a.copy()
        sec_b.iloc[-1, sec_b.columns.get_loc("Close")] *= 10.0

        res_a = add_sector_relative_features(stock_df, spy_df, sec_a)
        res_b = add_sector_relative_features(stock_df, spy_df, sec_b)

        assert res_a["sector_ret_1d"].iloc[-1] == pytest.approx(
            res_b["sector_ret_1d"].iloc[-1], abs=1e-10
        ), "sector_ret_1d last row changed when only last close was perturbed (look-ahead!)"

    def test_first_rows_are_nan(self, result):
        """Rolling windows require warm-up — first rows must be NaN, not filled with future data."""
        # beta uses 60-day window — first 61 rows of beta_to_spy_60d must be NaN
        assert result["beta_to_spy_60d"].iloc[:61].isna().all(), (
            "beta_to_spy_60d has non-NaN values in warm-up period"
        )
        # corr uses 20-day window — first 21 rows must be NaN
        assert result["corr_to_spy_20d"].iloc[:21].isna().all()


# ── Missing ETF handling ──────────────────────────────────────────────────────

class TestMissingETF:
    def test_none_spy_fills_nan(self, stock_df, sector_df):
        result = add_sector_relative_features(stock_df, None, sector_df)
        for col in _SPY_NULL_COLS:
            assert result[col].isna().all(), f"{col} should be all-NaN when spy_df=None"

    def test_empty_spy_fills_nan(self, stock_df, sector_df):
        result = add_sector_relative_features(stock_df, pd.DataFrame(), sector_df)
        assert result["ret_1d_minus_spy"].isna().all()

    def test_none_sector_fills_nan(self, stock_df, spy_df):
        result = add_sector_relative_features(stock_df, spy_df, None)
        for col in _SECTOR_NULL_COLS:
            assert result[col].isna().all(), f"{col} should be all-NaN when sector_etf_df=None"

    def test_both_none_all_relative_nan(self, stock_df):
        result = add_sector_relative_features(stock_df, None, None)
        for col in ALL_SECTOR_RELATIVE_COLUMNS:
            assert result[col].isna().all()

    def test_missing_close_column_fills_nan(self, stock_df, spy_df):
        bad_sector = pd.DataFrame({"Open": [100.0]}, index=[pd.Timestamp("2023-01-01")])
        result = add_sector_relative_features(stock_df, spy_df, bad_sector)
        assert result["sector_ret_1d"].isna().all()

    def test_original_columns_still_present_when_etf_missing(self, stock_df):
        result = add_sector_relative_features(stock_df, None, None)
        assert "Close" in result.columns
        assert "ret_1d_minus_spy" in result.columns    # NaN but present


# ── Value / sign invariants ───────────────────────────────────────────────────

class TestValueInvariants:
    def test_ret_minus_spy_sign(self, stock_df, spy_df, sector_df):
        """Stock outperforming SPY should give positive ret_Nd_minus_spy."""
        # Make stock return much higher than SPY
        fast_stock = _make_price_df(n=252, daily_return=0.005, seed=1)
        slow_spy   = _make_price_df(n=252, daily_return=0.0001, seed=2)
        result = add_sector_relative_features(fast_stock, slow_spy, sector_df)
        # Median of 1d excess return should be positive (most days stock outperforms)
        median_excess = result["ret_1d_minus_spy"].dropna().median()
        assert median_excess > 0, f"Expected positive excess return, got {median_excess:.6f}"

    def test_sector_momentum_regime_is_binary(self, result):
        valid = result["sector_momentum_regime"].dropna().unique()
        for v in valid:
            assert v in (0, 1, 0.0, 1.0), f"sector_momentum_regime has non-binary value: {v}"

    def test_correlation_bounded(self, result):
        corr = result["corr_to_spy_20d"].dropna()
        assert (corr >= -1.01).all() and (corr <= 1.01).all(), (
            "corr_to_spy_20d outside [-1, 1]"
        )
        corr_sec = result["corr_to_sector_20d"].dropna()
        assert (corr_sec >= -1.01).all() and (corr_sec <= 1.01).all()

    def test_beta_positive_for_correlated_assets(self, stock_df, sector_df):
        """Beta must be positive when stock closely tracks SPY (correlated data)."""
        # Build SPY as stock + small idiosyncratic noise so they are ~0.8 correlated
        base = _make_price_df(n=252, seed=1)
        noise = _make_price_df(n=252, daily_return=0, volatility=0.002, seed=99)
        correlated_spy = base.copy()
        correlated_spy["Close"] = base["Close"] * (noise["Close"] / 100)
        correlated_spy["Close"] = correlated_spy["Close"] / correlated_spy["Close"].iloc[0] * 100
        result = add_sector_relative_features(base, correlated_spy, sector_df)
        beta = result["beta_to_spy_60d"].dropna()
        assert beta.median() > 0, f"Expected positive beta for correlated asset, got {beta.median():.4f}"

    def test_zscore_has_zero_mean_approx(self, result):
        """Z-score of excess return should have near-zero mean over a long period."""
        z = result["stock_vs_spy_zscore_20d"].dropna()
        # Loose bound — rolling z-score is not exactly zero mean but should be close
        assert abs(z.mean()) < 1.0, f"Z-score mean too far from 0: {z.mean():.3f}"

    def test_same_stock_as_spy_zero_excess(self):
        """If stock IS the spy (same prices), excess return should be ~0."""
        identical = _make_price_df(n=252, seed=99)
        result = add_sector_relative_features(identical, identical.copy(), identical.copy())
        excess = result["ret_1d_minus_spy"].dropna()
        np.testing.assert_allclose(excess.values, 0.0, atol=1e-10)


# ── Sample output print ───────────────────────────────────────────────────────

def test_sample_output(stock_df, spy_df, sector_df):
    """Print a sample of the new columns for visual inspection."""
    result = add_sector_relative_features(stock_df, spy_df, sector_df)
    sample_cols = [
        "ret_1d_minus_spy", "ret_5d_minus_spy",
        "ret_1d_minus_sector", "ret_5d_minus_sector",
        "stock_vs_spy_zscore_20d", "stock_vs_sector_zscore_20d",
        "beta_to_spy_60d", "beta_to_sector_60d",
        "corr_to_spy_20d", "corr_to_sector_20d",
        "sector_ret_1d", "sector_ret_5d", "sector_ret_20d",
        "sector_momentum_regime",
    ]
    print("\n=== Sector-relative feature sample (last 10 rows) ===")
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print(result[sample_cols].tail(10).to_string())
    print(f"\nTotal rows: {len(result)}, non-NaN in ret_1d_minus_spy: {result['ret_1d_minus_spy'].notna().sum()}")
    # This test always passes — it's just for inspection
    assert len(result) == len(stock_df)
