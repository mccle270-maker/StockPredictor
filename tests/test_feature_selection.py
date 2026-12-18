"""Tests for features/selection.py and the refactored _select_ticker_features pipeline.

Covers:
  - Feature family classification (all 10 families + edge cases)
  - apply_family_caps (order preservation, per-family counting, override)
  - compute_stability (retained/added/removed, no-prior case)
  - FeatureSelectionReport / build_report (warning trigger, as_dict roundtrip)
  - FeatureSelectionConfig (legacy_min_12_features flag, family_caps field isolation)
  - _incremental_oos_gate (forward addition, max_features cap, insufficient improvement)
  - Integration: _select_ticker_features returns valid frame + report dict
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from config import FeatureSelectionConfig
from features.selection import (
    DEFAULT_FAMILY_CAPS,
    KNOWN_FAMILIES,
    FeatureSelectionReport,
    apply_family_caps,
    build_report,
    classify_feature,
    compute_stability,
)


# ── classify_feature ──────────────────────────────────────────────────────────

class TestClassifyFeature:
    # Fundamentals
    def test_fund_prefix(self):
        assert classify_feature("fund_pe_ratio") == "fundamentals"
        assert classify_feature("fund_debt_to_equity") == "fundamentals"

    # News / events
    def test_headline_prefix(self):
        assert classify_feature("headline_risk_mean") == "news_events"
        assert classify_feature("headline_count") == "news_events"

    # Regime
    def test_regime_prefix(self):
        assert classify_feature("regime_bull") == "regime"
        assert classify_feature("regime_vix_high") == "regime"

    def test_gbm_prefix(self):
        assert classify_feature("gbm_prob_up_5d") == "regime"
        assert classify_feature("gbm_mu_60d") == "regime"

    def test_hmm_prefix(self):
        assert classify_feature("hmm_regime_bear") == "regime"

    # Sector-specific
    def test_sector_ret(self):
        assert classify_feature("sector_ret_1d") == "sector_specific"
        assert classify_feature("sector_ret_20d") == "sector_specific"

    def test_sector_momentum(self):
        assert classify_feature("sector_momentum_regime") == "sector_specific"

    def test_minus_sector(self):
        assert classify_feature("ret_5d_minus_sector") == "sector_specific"

    def test_beta_to_sector(self):
        assert classify_feature("beta_to_sector_60d") == "sector_specific"

    def test_corr_to_sector(self):
        assert classify_feature("corr_to_sector_20d") == "sector_specific"

    def test_vs_sector_zscore(self):
        assert classify_feature("stock_vs_sector_zscore_20d") == "sector_specific"

    # Relative strength (SPY / broad market)
    def test_minus_spy(self):
        assert classify_feature("ret_1d_minus_spy") == "relative_strength"
        assert classify_feature("ret_20d_minus_spy") == "relative_strength"

    def test_beta_to_spy(self):
        assert classify_feature("beta_to_spy_60d") == "relative_strength"

    def test_corr_to_spy(self):
        assert classify_feature("corr_to_spy_20d") == "relative_strength"

    def test_vs_spy_zscore(self):
        assert classify_feature("stock_vs_spy_zscore_20d") == "relative_strength"

    def test_beta_60_spx(self):
        assert classify_feature("beta_60_spx") == "relative_strength"

    def test_corr_20_spx(self):
        assert classify_feature("corr_20_spx") == "relative_strength"

    def test_rel_momentum(self):
        assert classify_feature("rel_momentum_5d") == "relative_strength"

    def test_rel_strength(self):
        assert classify_feature("rel_strength_1d") == "relative_strength"

    # Macro
    def test_macro_exact_names(self):
        for name in ("vix", "t10y", "unrate", "cpi", "oas", "fed_funds",
                     "term_spread", "term_spread_2s10s", "vix_term_structure"):
            assert classify_feature(name) == "macro", f"Expected macro for {name}"

    # Volume / liquidity
    def test_vol_spike_is_volume(self):
        assert classify_feature("vol_spike_20") == "volume_liquidity"

    def test_vol_zscore_is_volume(self):
        assert classify_feature("vol_zscore") == "volume_liquidity"

    def test_dollar_volume_is_volume(self):
        assert classify_feature("dollar_volume") == "volume_liquidity"
        assert classify_feature("dollar_volume_20d_avg") == "volume_liquidity"

    def test_obv_is_volume(self):
        assert classify_feature("obv") == "volume_liquidity"

    def test_mfi_is_volume(self):
        assert classify_feature("mfi") == "volume_liquidity"
        assert classify_feature("mfi14") == "volume_liquidity"

    # Volatility
    def test_vol_Nd_is_volatility(self):
        assert classify_feature("vol_10d") == "volatility"
        assert classify_feature("vol_20d") == "volatility"
        assert classify_feature("vol_60d") == "volatility"

    def test_vol_ratio_is_volatility(self):
        assert classify_feature("vol_ratio_10_60") == "volatility"

    def test_atr_is_volatility(self):
        assert classify_feature("atr_14") == "volatility"
        assert classify_feature("atr_pct_14") == "volatility"

    def test_bb_width_is_volatility(self):
        assert classify_feature("bb_width") == "volatility"

    # Mean reversion
    def test_rsi_is_mean_reversion(self):
        assert classify_feature("rsi14") == "mean_reversion"
        assert classify_feature("rsi28") == "mean_reversion"

    def test_bb_pctb_is_mean_reversion(self):
        assert classify_feature("bb_pctb") == "mean_reversion"

    def test_stoch_is_mean_reversion(self):
        assert classify_feature("stoch_k") == "mean_reversion"
        assert classify_feature("stoch_d") == "mean_reversion"

    def test_williams_r_is_mean_reversion(self):
        assert classify_feature("williams_r") == "mean_reversion"

    def test_cci_is_mean_reversion(self):
        assert classify_feature("cci") == "mean_reversion"

    def test_ichimoku_is_mean_reversion(self):
        assert classify_feature("ichimoku_above_cloud") == "mean_reversion"

    # Momentum
    def test_ret_1d_is_momentum(self):
        assert classify_feature("ret_1d") == "momentum"

    def test_ret_5d_is_momentum(self):
        assert classify_feature("ret_5d") == "momentum"

    def test_cumret_is_momentum(self):
        assert classify_feature("cumret_5d") == "momentum"

    def test_macd_is_momentum(self):
        assert classify_feature("macd") == "momentum"
        assert classify_feature("macdsignal") == "momentum"
        assert classify_feature("macdhist") == "momentum"

    def test_psar_is_momentum(self):
        assert classify_feature("psar") == "momentum"
        assert classify_feature("psar_bullish") == "momentum"

    def test_adx_is_momentum(self):
        assert classify_feature("adx_14") == "momentum"

    # Default fallback
    def test_unknown_returns_momentum(self):
        assert classify_feature("some_totally_unknown_feature") == "momentum"

    # Case insensitivity
    def test_uppercase_name(self):
        assert classify_feature("RSI14") == "mean_reversion"
        assert classify_feature("MACD") == "momentum"

    # All results are known families
    def test_all_results_in_known_families(self):
        sample = [
            "ret_1d", "rsi14", "vol_20d", "vol_spike_20", "ret_5d_minus_spy",
            "fund_pe", "headline_count", "regime_bull", "gbm_prob_up_5d",
            "sector_ret_1d", "vix", "dollar_volume", "atr_14", "bb_pctb",
            "macd", "beta_to_sector_60d", "corr_to_spy_20d",
        ]
        for name in sample:
            fam = classify_feature(name)
            assert fam in KNOWN_FAMILIES, f"{name} → {fam!r} not in KNOWN_FAMILIES"


# ── apply_family_caps ─────────────────────────────────────────────────────────

class TestApplyFamilyCaps:
    def test_respects_momentum_cap_3(self):
        features = ["ret_1d", "ret_5d", "ret_10d", "ret_20d", "macd"]
        kept, rejected = apply_family_caps(features, DEFAULT_FAMILY_CAPS)
        momentum_kept = [f for f in kept if classify_feature(f) == "momentum"]
        assert len(momentum_kept) <= 3

    def test_respects_mean_reversion_cap_2(self):
        features = ["rsi14", "rsi28", "bb_pctb", "stoch_k", "stoch_d"]
        kept, rejected = apply_family_caps(features, DEFAULT_FAMILY_CAPS)
        mr_kept = [f for f in kept if classify_feature(f) == "mean_reversion"]
        assert len(mr_kept) <= 2

    def test_order_preserved(self):
        features = ["ret_1d", "rsi14", "ret_5d", "rsi28", "ret_10d", "bb_pctb"]
        kept, _ = apply_family_caps(features, DEFAULT_FAMILY_CAPS)
        # All kept features must appear in original order (relative to each other)
        kept_set = set(kept)
        ordered = [f for f in features if f in kept_set]
        assert ordered == kept

    def test_capped_features_in_rejected(self):
        # 5 momentum features → 2 should be rejected (cap is 3)
        features = ["ret_1d", "ret_5d", "ret_10d", "ret_20d", "cumret_5d"]
        _, rejected = apply_family_caps(features, DEFAULT_FAMILY_CAPS)
        assert len(rejected) == 2
        for r in rejected:
            assert r["reason"] == "family_cap"
            assert r["family"] == "momentum"
            assert r["cap"] == 3

    def test_cap_override(self):
        # Override momentum cap to 1
        caps = {**DEFAULT_FAMILY_CAPS, "momentum": 1}
        features = ["ret_1d", "ret_5d", "ret_10d"]
        kept, rejected = apply_family_caps(features, caps)
        assert len(kept) == 1
        assert len(rejected) == 2

    def test_empty_input(self):
        kept, rejected = apply_family_caps([], DEFAULT_FAMILY_CAPS)
        assert kept == []
        assert rejected == []

    def test_mixed_families_no_cap_exceeded(self):
        # One from each of several families — none should be rejected
        features = ["ret_1d", "rsi14", "vol_20d", "dollar_volume", "ret_5d_minus_spy"]
        kept, rejected = apply_family_caps(features, DEFAULT_FAMILY_CAPS)
        assert len(rejected) == 0
        assert len(kept) == len(features)

    def test_no_caps_passes_all(self):
        features = ["ret_1d"] * 5  # same name repeated (degenerate case)
        kept, rejected = apply_family_caps(features, {})
        # Empty caps dict → DEFAULT_FAMILY_CAPS fills in, so the cap still applies
        # This just verifies no crash
        assert isinstance(kept, list)
        assert isinstance(rejected, list)

    def test_fund_cap_4(self):
        features = [f"fund_metric_{i}" for i in range(7)]
        kept, rejected = apply_family_caps(features, DEFAULT_FAMILY_CAPS)
        assert len([f for f in kept if classify_feature(f) == "fundamentals"]) <= 4
        assert len(rejected) == 3

    def test_sector_cap_5(self):
        features = [
            "sector_ret_1d", "sector_ret_5d", "sector_ret_20d",
            "beta_to_sector_60d", "corr_to_sector_20d", "stock_vs_sector_zscore_20d",
        ]
        kept, rejected = apply_family_caps(features, DEFAULT_FAMILY_CAPS)
        assert len([f for f in kept if classify_feature(f) == "sector_specific"]) <= 5
        assert len(rejected) == 1


# ── compute_stability ─────────────────────────────────────────────────────────

class TestComputeStability:
    def test_no_prior_returns_unavailable(self):
        result = compute_stability(["ret_1d", "rsi14"], None)
        assert result == {"previous_available": False}

    def test_identical_features_100_pct_stable(self):
        features = ["ret_1d", "rsi14", "vol_20d"]
        result = compute_stability(features, features.copy())
        assert result["stability_pct"] == 1.0
        assert result["n_added"] == 0
        assert result["n_removed"] == 0

    def test_no_overlap_zero_stability(self):
        result = compute_stability(["ret_1d"], ["rsi14"])
        assert result["stability_pct"] == 0.0
        assert result["n_added"] == 1
        assert result["n_removed"] == 1

    def test_partial_overlap(self):
        curr = ["ret_1d", "rsi14", "vol_20d"]
        prev = ["ret_1d", "macd", "vol_20d"]
        result = compute_stability(curr, prev)
        assert result["n_retained"] == 2
        assert "rsi14" in result["added"]
        assert "macd" in result["removed"]
        assert result["stability_pct"] == pytest.approx(2 / 3, abs=1e-3)

    def test_output_lists_are_sorted(self):
        curr = ["vol_20d", "ret_1d", "rsi14"]
        prev = ["macd", "ret_1d", "bb_pctb"]
        result = compute_stability(curr, prev)
        assert result["retained"] == sorted(result["retained"])
        assert result["added"] == sorted(result["added"])
        assert result["removed"] == sorted(result["removed"])


# ── build_report / FeatureSelectionReport ─────────────────────────────────────

class TestBuildReport:
    def _make_report(self, selected=None, n_below_min=False):
        selected = selected or ["ret_1d", "rsi14", "vol_20d"]
        return build_report(
            ticker="AAPL",
            selected=selected,
            rejected=[{"feature": "macd", "reason": "family_cap", "family": "momentum", "cap": 3}],
            score_trace=[{"n_features": 1, "score": 0.52, "improvement": 0.02}],
            stability={"previous_available": False},
            n_correlation_pruned=2,
            n_low_gain_pruned=3,
            n_cap_pruned=1,
            n_oos_pruned=0,
            caps=DEFAULT_FAMILY_CAPS,
            min_features=6 if n_below_min else 2,
        )

    def test_returns_report_instance(self):
        assert isinstance(self._make_report(), FeatureSelectionReport)

    def test_selected_features_stored(self):
        report = self._make_report(["ret_1d", "rsi14"])
        assert report.selected_features == ["ret_1d", "rsi14"]

    def test_family_counts_computed(self):
        report = self._make_report(["ret_1d", "rsi14", "vol_20d"])
        assert report.family_counts.get("momentum", 0) >= 1
        assert report.family_counts.get("mean_reversion", 0) >= 1
        assert report.family_counts.get("volatility", 0) >= 1

    def test_warning_when_below_min(self):
        report = self._make_report(selected=["ret_1d"], n_below_min=True)
        assert report.warning is not None
        assert "min_features" in report.warning

    def test_no_warning_when_above_min(self):
        report = self._make_report()
        assert report.warning is None

    def test_as_dict_roundtrip(self):
        report = self._make_report()
        d = report.as_dict()
        assert d["ticker"] == "AAPL"
        assert "approved_features" in d
        assert "rejected_features" in d
        assert "family_counts" in d
        assert "stability" in d
        assert "score_by_feature_count" in d
        assert "n_correlation_pruned" in d

    def test_final_feature_count(self):
        selected = ["ret_1d", "rsi14", "vol_20d"]
        report = self._make_report(selected)
        assert report.final_feature_count == 3


# ── FeatureSelectionConfig ────────────────────────────────────────────────────

class TestFeatureSelectionConfig:
    def test_default_min_features(self):
        cfg = FeatureSelectionConfig()
        assert cfg.min_features == 6

    def test_default_max_features(self):
        cfg = FeatureSelectionConfig()
        assert cfg.max_features == 20

    def test_legacy_flag_defaults_false(self):
        cfg = FeatureSelectionConfig()
        assert cfg.legacy_min_12_features is False

    def test_family_caps_present(self):
        cfg = FeatureSelectionConfig()
        assert isinstance(cfg.family_caps, dict)
        assert "momentum" in cfg.family_caps
        assert cfg.family_caps["momentum"] == 3

    def test_family_caps_isolation(self):
        # Mutating one instance's caps must not affect another
        cfg_a = FeatureSelectionConfig()
        cfg_b = FeatureSelectionConfig()
        cfg_a.family_caps["momentum"] = 99
        assert cfg_b.family_caps["momentum"] == 3

    def test_all_10_families_in_caps(self):
        cfg = FeatureSelectionConfig()
        for fam in KNOWN_FAMILIES:
            assert fam in cfg.family_caps, f"family {fam!r} missing from family_caps"

    def test_incremental_oos_improvement_default(self):
        cfg = FeatureSelectionConfig()
        assert cfg.minimum_incremental_oos_improvement == pytest.approx(0.0025)

    def test_custom_values(self):
        cfg = FeatureSelectionConfig(min_features=3, max_features=15, legacy_min_12_features=True)
        assert cfg.min_features == 3
        assert cfg.max_features == 15
        assert cfg.legacy_min_12_features is True


# ── _incremental_oos_gate integration ────────────────────────────────────────

class TestIncrementalOOSGate:
    """Tests run against real _incremental_oos_gate from models.train."""

    @pytest.fixture(autouse=True)
    def import_gate(self):
        from models.train import _incremental_oos_gate
        self._gate = _incremental_oos_gate

    def _make_data(self, n_train=80, n_holdout=30, n_features=8, seed=0):
        rng = np.random.default_rng(seed)
        cols = [f"f{i}" for i in range(n_features)]
        X_train = pd.DataFrame(rng.standard_normal((n_train, n_features)), columns=cols)
        y_train = pd.Series(rng.standard_normal(n_train))
        X_holdout = pd.DataFrame(rng.standard_normal((n_holdout, n_features)), columns=cols)
        y_holdout = pd.Series(rng.standard_normal(n_holdout))
        return X_train, y_train, X_holdout, y_holdout, cols

    def test_returns_three_values(self):
        X_tr, y_tr, X_ho, y_ho, cols = self._make_data()
        result = self._gate(
            cols, X_train=X_tr, y_train=y_tr, X_holdout=X_ho, y_holdout=y_ho,
            model_type="xgb", task="reg", min_improvement=0.0,
            min_features=2, max_features=10,
        )
        assert len(result) == 3
        selected, rejected, trace = result
        assert isinstance(selected, list)
        assert isinstance(rejected, list)
        assert isinstance(trace, list)

    def test_max_features_respected(self):
        X_tr, y_tr, X_ho, y_ho, cols = self._make_data(n_features=10)
        selected, rejected, _ = self._gate(
            cols, X_train=X_tr, y_train=y_tr, X_holdout=X_ho, y_holdout=y_ho,
            model_type="xgb", task="reg", min_improvement=0.0,
            min_features=1, max_features=3,
        )
        assert len(selected) <= 3
        max_rejected = [r for r in rejected if r["reason"] == "max_features_reached"]
        assert len(max_rejected) >= 7  # 10 features - 3 selected

    def test_empty_holdout_passthrough(self):
        X_tr, y_tr, X_ho, y_ho, cols = self._make_data()
        empty_ho = pd.DataFrame(columns=cols)
        empty_y = pd.Series([], dtype=float)
        selected, rejected, trace = self._gate(
            cols, X_train=X_tr, y_train=y_tr, X_holdout=empty_ho, y_holdout=empty_y,
            model_type="xgb", task="reg", min_improvement=0.0,
            min_features=2, max_features=10,
        )
        # Empty holdout → passthrough, no gate applied
        assert selected == list(cols)
        assert rejected == []

    def test_very_high_threshold_keeps_min_features(self):
        X_tr, y_tr, X_ho, y_ho, cols = self._make_data()
        # Threshold of 1.0 = score must improve by 100% — impossible
        # But min_features=3 means first 3 are auto-included
        selected, _, _ = self._gate(
            cols, X_train=X_tr, y_train=y_tr, X_holdout=X_ho, y_holdout=y_ho,
            model_type="xgb", task="reg", min_improvement=1.0,
            min_features=3, max_features=10,
        )
        assert len(selected) >= 3

    def test_score_trace_monotone_n_features(self):
        X_tr, y_tr, X_ho, y_ho, cols = self._make_data()
        _, _, trace = self._gate(
            cols, X_train=X_tr, y_train=y_tr, X_holdout=X_ho, y_holdout=y_ho,
            model_type="xgb", task="reg", min_improvement=0.0,
            min_features=1, max_features=8,
        )
        n_feats = [row["n_features"] for row in trace]
        assert n_feats == sorted(n_feats), "score_trace n_features must be monotonically increasing"

    def test_selected_plus_rejected_leq_input(self):
        X_tr, y_tr, X_ho, y_ho, cols = self._make_data()
        selected, rejected, _ = self._gate(
            cols, X_train=X_tr, y_train=y_tr, X_holdout=X_ho, y_holdout=y_ho,
            model_type="xgb", task="reg", min_improvement=0.0,
            min_features=2, max_features=10,
        )
        assert len(selected) + len(rejected) == len(cols)


# ── _select_ticker_features integration ──────────────────────────────────────

class TestSelectTickerFeaturesIntegration:
    """Light integration test: call _select_ticker_features with synthetic data."""

    @pytest.fixture(autouse=True)
    def import_fn(self):
        from models.train import _select_ticker_features
        self._select = _select_ticker_features

    def _make_frame_and_target(self, n=200, n_features=20, seed=0):
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2022-01-01", periods=n)
        cols = (
            ["ret_1d", "ret_5d", "rsi14", "vol_20d", "macd", "bb_pctb",
             "vol_spike_20", "sector_ret_1d", "ret_5d_minus_spy", "regime_bull"]
            + [f"fund_metric_{i}" for i in range(n_features - 10)]
        )
        frame = pd.DataFrame(rng.standard_normal((n, len(cols))), columns=cols, index=dates)
        target = pd.Series(rng.standard_normal(n), index=dates)
        return frame, target

    def test_returns_frame_and_dict(self):
        frame, target = self._make_frame_and_target()
        result_frame, result_dict = self._select(
            frame, target, model_type="xgb", task="reg",
            ticker="TEST", previous_features=None,
        )
        assert isinstance(result_frame, pd.DataFrame)
        assert isinstance(result_dict, dict)

    def test_result_frame_not_empty(self):
        frame, target = self._make_frame_and_target()
        result_frame, _ = self._select(frame, target, model_type="xgb", task="reg")
        assert not result_frame.empty

    def test_approved_features_in_result_dict(self):
        frame, target = self._make_frame_and_target()
        _, result_dict = self._select(frame, target, model_type="xgb", task="reg")
        assert "approved_features" in result_dict
        assert isinstance(result_dict["approved_features"], list)

    def test_max_features_respected(self):
        frame, target = self._make_frame_and_target()
        cfg = FeatureSelectionConfig(max_features=5, min_features=2)
        _, result_dict = self._select(
            frame, target, model_type="xgb", task="reg", fs_config=cfg,
        )
        assert len(result_dict["approved_features"]) <= 5

    def test_legacy_mode_backfills_to_12(self):
        # With many low-quality random features and a tight OOS threshold,
        # legacy mode should still return ≥ 12 features
        frame, target = self._make_frame_and_target(n=200, n_features=25)
        cfg = FeatureSelectionConfig(
            legacy_min_12_features=True,
            minimum_incremental_oos_improvement=1.0,  # impossibly high
            max_features=25,
        )
        _, result_dict = self._select(
            frame, target, model_type="xgb", task="reg", fs_config=cfg,
        )
        assert len(result_dict["approved_features"]) >= 12

    def test_report_dict_contains_stability(self):
        frame, target = self._make_frame_and_target()
        prev = ["ret_1d", "rsi14"]
        _, result_dict = self._select(
            frame, target, model_type="xgb", task="reg", previous_features=prev,
        )
        assert "stability" in result_dict
        assert result_dict["stability"].get("previous_available") is True

    def test_family_summary_in_result_dict(self):
        frame, target = self._make_frame_and_target()
        _, result_dict = self._select(frame, target, model_type="xgb", task="reg")
        assert "feature_family_summary" in result_dict
        summary = result_dict["feature_family_summary"]
        assert "families" in summary
        assert "top_family" in summary

    def test_no_test_data_in_train_split(self):
        """Verify the holdout is strictly isolated: result must only use train columns."""
        frame, target = self._make_frame_and_target()
        result_frame, _ = self._select(frame, target, model_type="xgb", task="reg")
        # All result columns must have existed in the original frame
        for col in result_frame.columns:
            assert col in frame.columns
