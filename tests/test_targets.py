"""Tests for features/targets.py — all 8 target types."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from features.targets import (
    TARGET_TASKS,
    VALID_TARGET_TYPES,
    TargetResult,
    build_target,
    prediction_was_correct,
    unscale_prediction,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_ohlcv(
    n: int = 252,
    start: str = "2022-01-01",
    drift: float = 0.001,
    vol: float = 0.01,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n)
    returns = 1 + drift + rng.normal(0, vol, size=n)
    close = np.cumprod(returns) * 100.0
    return pd.DataFrame(
        {
            "Open":  close * (1 - 0.002),
            "High":  close * (1 + 0.005),
            "Low":   close * (1 - 0.005),
            "Close": close,
            "Volume": rng.integers(1_000_000, 10_000_000, size=n).astype(float),
        },
        index=pd.DatetimeIndex(dates),
    )


@pytest.fixture
def prices():
    return _make_ohlcv(seed=1)


@pytest.fixture
def spy_prices():
    return _make_ohlcv(drift=0.0005, seed=2)


@pytest.fixture
def sector_prices():
    return _make_ohlcv(drift=0.0007, vol=0.012, seed=3)


# ── TargetResult contract ─────────────────────────────────────────────────────

class TestTargetResultContract:
    def test_returns_target_result(self, prices):
        result = build_target(prices)
        assert isinstance(result, TargetResult)

    def test_y_and_raw_return_are_series(self, prices):
        result = build_target(prices)
        assert isinstance(result.y, pd.Series)
        assert isinstance(result.raw_return, pd.Series)

    def test_y_index_matches_prices_index(self, prices):
        result = build_target(prices)
        pd.testing.assert_index_equal(
            result.y.index.normalize(),
            pd.to_datetime(prices.index).normalize(),
        )

    def test_metadata_contains_required_keys(self, prices):
        result = build_target(prices, horizon=5)
        assert result.metadata["horizon"] == 5
        assert "target_type" in result.metadata
        assert "vol_window" in result.metadata

    def test_task_in_valid_values(self, prices):
        for tt in VALID_TARGET_TYPES:
            result = build_target(
                prices,
                target_type=tt,
                spy_prices=_make_ohlcv(seed=10),
                sector_etf_prices=_make_ohlcv(seed=11),
            )
            assert result.task in ("reg", "clf")

    def test_task_matches_target_tasks_registry(self, prices):
        spy = _make_ohlcv(seed=10)
        sec = _make_ohlcv(seed=11)
        for tt in VALID_TARGET_TYPES:
            result = build_target(prices, target_type=tt, spy_prices=spy, sector_etf_prices=sec)
            assert result.task == TARGET_TASKS[tt], f"{tt}: task mismatch"


# ── No look-ahead (last-row stability) ───────────────────────────────────────

class TestNoLookAhead:
    """Perturbing the LAST row of prices must not change any feature except the last row's target.

    The NaN rule: the last `horizon` rows are always NaN (future hasn't closed),
    so the second-to-last row is the final non-NaN target.  A shock to the last
    close should change the last row's target but NOT rows before it.
    """

    def _perturb_last(self, df: pd.DataFrame, scale: float = 5.0) -> pd.DataFrame:
        out = df.copy()
        out.iloc[-1, out.columns.get_loc("Close")] *= scale
        out.iloc[-1, out.columns.get_loc("High")]  *= scale
        out.iloc[-1, out.columns.get_loc("Low")]   *= scale
        return out

    def test_raw_forward_return_stable_before_last(self, prices):
        horizon = 5
        a = build_target(prices, horizon=horizon, target_type="raw_forward_return")
        b = build_target(self._perturb_last(prices), horizon=horizon, target_type="raw_forward_return")
        # Perturbing close[T] affects rows where close[T] is the future value,
        # i.e. rows T-horizon through T.  Everything before T-horizon is unchanged.
        pd.testing.assert_series_equal(a.y.iloc[:-(horizon + 1)], b.y.iloc[:-(horizon + 1)])

    def test_vol_scaled_stable_before_last(self, prices):
        horizon = 5
        a = build_target(prices, horizon=horizon, target_type="vol_scaled_forward_return")
        b = build_target(self._perturb_last(prices), horizon=horizon, target_type="vol_scaled_forward_return")
        pd.testing.assert_series_equal(a.y.iloc[:-(horizon + 1)], b.y.iloc[:-(horizon + 1)])

    def test_last_horizon_rows_are_nan(self, prices):
        horizon = 5
        result = build_target(prices, horizon=horizon, target_type="raw_forward_return")
        assert result.y.iloc[-horizon:].isna().all(), "Last horizon rows must be NaN"

    def test_raw_return_always_populated(self, prices):
        """raw_return must be the raw forward return for every target type."""
        spy = _make_ohlcv(seed=10)
        result_vol = build_target(prices, target_type="vol_scaled_forward_return")
        result_raw = build_target(prices, target_type="raw_forward_return")
        # raw_return should be identical between the two (same underlying calculation)
        pd.testing.assert_series_equal(
            result_vol.raw_return.dropna(),
            result_raw.raw_return.dropna(),
            check_names=False,
        )


# ── Raw forward return ────────────────────────────────────────────────────────

class TestRawForwardReturn:
    def test_y_equals_raw_return(self, prices):
        result = build_target(prices, target_type="raw_forward_return")
        pd.testing.assert_series_equal(result.y, result.raw_return)

    def test_task_is_reg(self, prices):
        assert build_target(prices, target_type="raw_forward_return").task == "reg"

    def test_magnitude_plausible(self, prices):
        result = build_target(prices, target_type="raw_forward_return")
        y = result.y.dropna()
        assert (y.abs() < 0.5).all(), "5-day returns should be < 50%"


# ── Vol-scaled forward return ─────────────────────────────────────────────────

class TestVolScaledForwardReturn:
    def test_default_target_type(self, prices):
        result = build_target(prices)
        assert result.target_type == "vol_scaled_forward_return"

    def test_task_is_reg(self, prices):
        assert build_target(prices).task == "reg"

    def test_y_larger_stddev_than_raw(self, prices):
        raw = build_target(prices, target_type="raw_forward_return").y.dropna()
        scaled = build_target(prices, target_type="vol_scaled_forward_return").y.dropna()
        # Vol scaling should increase stddev (divides by small number)
        assert scaled.std() > raw.std()

    def test_no_inf_values(self, prices):
        result = build_target(prices)
        assert not result.y.replace([np.inf, -np.inf], np.nan).isna().all()
        assert np.isfinite(result.y.dropna().values).all()


# ── SPY-relative forward return ───────────────────────────────────────────────

class TestSPYRelativeForwardReturn:
    def test_task_is_reg(self, prices, spy_prices):
        result = build_target(prices, target_type="spy_relative_forward_return", spy_prices=spy_prices)
        assert result.task == "reg"

    def test_benchmark_key_in_metadata(self, prices, spy_prices):
        result = build_target(prices, target_type="spy_relative_forward_return", spy_prices=spy_prices)
        assert result.metadata.get("benchmark") == "SPY"

    def test_none_spy_produces_nan_y(self, prices):
        result = build_target(prices, target_type="spy_relative_forward_return", spy_prices=None)
        assert result.y.dropna().empty

    def test_identical_spy_gives_near_zero_excess(self, prices):
        # When stock == SPY, excess should be ~0
        result = build_target(prices, target_type="spy_relative_forward_return", spy_prices=prices.copy())
        y = result.y.dropna()
        np.testing.assert_allclose(y.values, 0.0, atol=1e-10)

    def test_outperforming_stock_positive_excess(self, spy_prices):
        fast = _make_ohlcv(drift=0.005, seed=5)
        result = build_target(fast, target_type="spy_relative_forward_return", spy_prices=spy_prices)
        assert result.y.dropna().median() > 0


# ── Sector-relative forward return ───────────────────────────────────────────

class TestSectorRelativeForwardReturn:
    def test_task_is_reg(self, prices, sector_prices):
        result = build_target(prices, target_type="sector_relative_forward_return", sector_etf_prices=sector_prices)
        assert result.task == "reg"

    def test_none_sector_produces_nan_y(self, prices):
        result = build_target(prices, target_type="sector_relative_forward_return", sector_etf_prices=None)
        assert result.y.dropna().empty

    def test_identical_sector_near_zero(self, prices):
        result = build_target(prices, target_type="sector_relative_forward_return", sector_etf_prices=prices.copy())
        y = result.y.dropna()
        np.testing.assert_allclose(y.values, 0.0, atol=1e-10)


# ── Sector-relative vol-scaled ────────────────────────────────────────────────

class TestSectorRelativeVolScaled:
    def test_task_is_reg(self, prices, sector_prices):
        result = build_target(prices, target_type="sector_relative_vol_scaled", sector_etf_prices=sector_prices)
        assert result.task == "reg"

    def test_larger_than_raw_excess(self, prices, sector_prices):
        raw_excess = build_target(prices, target_type="sector_relative_forward_return", sector_etf_prices=sector_prices).y.dropna()
        scaled = build_target(prices, target_type="sector_relative_vol_scaled", sector_etf_prices=sector_prices).y.dropna()
        assert scaled.std() > raw_excess.std()


# ── Direction classification ──────────────────────────────────────────────────

class TestDirectionClassification:
    def test_task_is_clf(self, prices):
        assert build_target(prices, target_type="direction_classification").task == "clf"

    def test_values_are_0_or_1(self, prices):
        result = build_target(prices, target_type="direction_classification")
        y = result.y.dropna()
        assert set(y.unique()).issubset({0, 1, 0.0, 1.0})

    def test_class_balance_not_extreme(self, prices):
        result = build_target(prices, target_type="direction_classification")
        y = result.y.dropna()
        frac_up = y.mean()
        # Random walk with slight drift — shouldn't be all up or all down
        assert 0.2 < frac_up < 0.9


# ── Quantile classification ───────────────────────────────────────────────────

class TestQuantileClassification:
    def test_task_is_clf(self, prices):
        assert build_target(prices, target_type="quantile_classification").task == "clf"

    def test_labels_are_minus1_0_or_1(self, prices):
        result = build_target(prices, target_type="quantile_classification")
        y = result.y.dropna()
        assert set(y.unique()).issubset({-1, 0, 1, -1.0, 0.0, 1.0})

    def test_roughly_equal_thirds(self, prices):
        result = build_target(prices, target_type="quantile_classification")
        y = result.y.dropna()
        counts = y.value_counts(normalize=True)
        for lbl in [-1, 0, 1]:
            frac = counts.get(lbl, 0.0)
            assert 0.2 < frac < 0.5, f"Label {lbl} fraction {frac:.2f} unexpected"

    def test_metadata_has_classes(self, prices):
        result = build_target(prices, target_type="quantile_classification")
        assert result.metadata.get("classes") == [-1, 0, 1]


# ── Triple barrier ────────────────────────────────────────────────────────────

class TestTripleBarrier:
    def test_task_is_clf(self, prices):
        assert build_target(prices, target_type="triple_barrier").task == "clf"

    def test_labels_are_minus1_0_or_1(self, prices):
        result = build_target(prices, target_type="triple_barrier")
        y = result.y.dropna()
        assert set(y.unique()).issubset({-1, 0, 1, -1.0, 0.0, 1.0})

    def test_last_horizon_rows_are_nan(self, prices):
        horizon = 5
        result = build_target(prices, horizon=horizon, target_type="triple_barrier")
        assert result.y.iloc[-horizon:].isna().all()

    def test_high_vol_triggers_barriers(self):
        # Very high-vol prices → barriers hit frequently, fewer timeouts
        high_vol = _make_ohlcv(vol=0.05, seed=42)
        result = build_target(high_vol, target_type="triple_barrier", barrier_width=0.01)
        y = result.y.dropna()
        n_timeout = (y == 0).sum()
        n_barrier = (y != 0).sum()
        assert n_barrier > n_timeout, "High vol should trigger more barrier hits than timeouts"

    def test_fallback_to_close_when_no_high_low(self):
        prices_no_hl = _make_ohlcv(seed=7)[["Open", "Close", "Volume"]]
        result = build_target(prices_no_hl, target_type="triple_barrier")
        assert isinstance(result.y, pd.Series)


# ── Unknown target type ───────────────────────────────────────────────────────

class TestUnknownTargetType:
    def test_raises_value_error(self, prices):
        with pytest.raises(ValueError, match="Unknown target_type"):
            build_target(prices, target_type="not_a_real_target")


# ── unscale_prediction ────────────────────────────────────────────────────────

class TestUnscalePrediction:
    def test_vol_scaled_multiplies_by_vol(self):
        result = unscale_prediction(2.0, "vol_scaled_forward_return", vol_20d=0.01)
        assert result["pred_return"] == pytest.approx(0.02)

    def test_vol_scaled_fallback_without_vol(self):
        result = unscale_prediction(2.0, "vol_scaled_forward_return", vol_20d=None)
        assert result["pred_return"] == pytest.approx(2.0)

    def test_raw_forward_return_passthrough(self):
        result = unscale_prediction(0.05, "raw_forward_return")
        assert result["pred_return"] == pytest.approx(0.05)

    def test_direction_classification_centered(self):
        result = unscale_prediction(0.8, "direction_classification")
        assert result["pred_return"] == pytest.approx(0.3)

    def test_quantile_small_magnitude(self):
        result = unscale_prediction(1.0, "quantile_classification")
        assert result["pred_return"] == pytest.approx(0.01)

    def test_direction_up_for_positive(self):
        result = unscale_prediction(0.03, "raw_forward_return")
        assert result["direction"] == "up"

    def test_direction_down_for_negative(self):
        result = unscale_prediction(-0.03, "raw_forward_return")
        assert result["direction"] == "down"

    def test_task_reg_for_regression_types(self):
        for tt in ("raw_forward_return", "vol_scaled_forward_return", "spy_relative_forward_return"):
            assert unscale_prediction(0.01, tt)["task"] == "reg"

    def test_task_clf_for_classification_types(self):
        for tt in ("direction_classification", "quantile_classification", "triple_barrier"):
            assert unscale_prediction(0.5, tt)["task"] == "clf"

    def test_target_type_preserved_in_output(self):
        result = unscale_prediction(0.01, "vol_scaled_forward_return", vol_20d=0.02)
        assert result["target_type"] == "vol_scaled_forward_return"


# ── prediction_was_correct ───────────────────────────────────────────────────

class TestPredictionWasCorrect:
    def test_same_sign_is_correct(self):
        assert prediction_was_correct(0.05, 0.03, "raw_forward_return") is True

    def test_opposite_sign_is_incorrect(self):
        assert prediction_was_correct(0.05, -0.03, "raw_forward_return") is False

    def test_nan_pred_returns_none(self):
        assert prediction_was_correct(float("nan"), 0.03, "raw_forward_return") is None

    def test_nan_actual_returns_none(self):
        assert prediction_was_correct(0.03, float("nan"), "raw_forward_return") is None

    def test_direction_clf_correct(self):
        # pred_return = prob(up) - 0.5 = 0.3 → bullish; actual up
        assert prediction_was_correct(0.3, 0.02, "direction_classification") is True

    def test_direction_clf_incorrect(self):
        # pred_return = prob(up) - 0.5 = 0.3 → bullish; actual down
        assert prediction_was_correct(0.3, -0.02, "direction_classification") is False


# ── VALID_TARGET_TYPES and TARGET_TASKS completeness ─────────────────────────

class TestRegistries:
    def test_all_types_have_task(self):
        for tt in VALID_TARGET_TYPES:
            assert tt in TARGET_TASKS, f"{tt} missing from TARGET_TASKS"

    def test_task_values_valid(self):
        for tt, task in TARGET_TASKS.items():
            assert task in ("reg", "clf"), f"{tt} has invalid task {task!r}"

    def test_valid_target_types_non_empty(self):
        assert len(VALID_TARGET_TYPES) == 8
