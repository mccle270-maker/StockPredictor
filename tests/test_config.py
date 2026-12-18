"""Tests for the centralized config structure.

Run with:  pytest tests/test_config.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from config import (
    SETTINGS,
    AppConfig,
    BrokerConfig,
    CalibrationConfig,
    DataConfig,
    EnsembleConfig,
    ExecutionConfig,
    FeatureSelectionConfig,
    ModelConfig,
    PortfolioConfig,
    PortfolioRiskConfig,
    RegimeConfig,
    TargetConfig,
    # Module-level constants
    SIGNAL_FILTER_ENABLED,
    VOL_SCALED_TARGET,
    MIN_HOLD_CONFIDENCE_BY_MODE,
    STOP_LOSS_BY_MODE,
    TAKE_PROFIT_BY_MODE,
    DEFAULT_MODEL_TYPE,
    DEFAULT_PORTFOLIO_MODE,
)


# ── Smoke tests ───────────────────────────────────────────────────────────────

class TestSettingsSingleton:
    def test_settings_is_appconfig(self):
        assert isinstance(SETTINGS, AppConfig)

    def test_settings_has_all_sub_configs(self):
        assert isinstance(SETTINGS.data, DataConfig)
        assert isinstance(SETTINGS.model, ModelConfig)
        assert isinstance(SETTINGS.portfolio, PortfolioConfig)
        assert isinstance(SETTINGS.broker, BrokerConfig)
        assert isinstance(SETTINGS.feature_selection, FeatureSelectionConfig)
        assert isinstance(SETTINGS.targets, TargetConfig)
        assert isinstance(SETTINGS.regime, RegimeConfig)
        assert isinstance(SETTINGS.portfolio_risk, PortfolioRiskConfig)
        assert isinstance(SETTINGS.execution, ExecutionConfig)
        assert isinstance(SETTINGS.ensemble, EnsembleConfig)
        assert isinstance(SETTINGS.calibration, CalibrationConfig)


# ── Backward-compatibility ────────────────────────────────────────────────────

class TestBackwardCompatibility:
    """Existing module-level constants and SETTINGS fields must be unchanged."""

    def test_signal_filter_enabled(self):
        assert SIGNAL_FILTER_ENABLED is True

    def test_vol_scaled_target(self):
        assert VOL_SCALED_TARGET is True

    def test_default_model_type(self):
        assert DEFAULT_MODEL_TYPE == "xgb"

    def test_default_portfolio_mode(self):
        assert DEFAULT_PORTFOLIO_MODE == "Conservative"

    def test_min_hold_confidence_keys(self):
        assert set(MIN_HOLD_CONFIDENCE_BY_MODE) == {"Conservative", "Risky", "Model-Driven"}

    def test_stop_loss_keys(self):
        assert set(STOP_LOSS_BY_MODE) == {"Conservative", "Risky", "Model-Driven"}

    def test_take_profit_keys(self):
        assert set(TAKE_PROFIT_BY_MODE) == {"Conservative", "Risky", "Model-Driven"}

    def test_portfolio_max_position_weight(self):
        assert SETTINGS.portfolio.max_position_weight == 0.35


# ── FeatureSelectionConfig ────────────────────────────────────────────────────

class TestFeatureSelectionConfig:
    def test_defaults(self):
        cfg = FeatureSelectionConfig()
        assert cfg.min_features == 6
        assert cfg.max_features == 20
        assert cfg.feature_family_caps_enabled is True
        assert cfg.minimum_incremental_oos_improvement == pytest.approx(0.0025)

    def test_min_less_than_max(self):
        cfg = FeatureSelectionConfig()
        assert cfg.min_features < cfg.max_features

    def test_custom_values(self):
        cfg = FeatureSelectionConfig(min_features=10, max_features=50)
        assert cfg.min_features == 10
        assert cfg.max_features == 50


# ── TargetConfig ──────────────────────────────────────────────────────────────

class TestTargetConfig:
    def test_defaults(self):
        cfg = TargetConfig()
        assert cfg.enable_raw_return_target is False
        assert cfg.enable_vol_scaled_target is True    # currently live
        assert cfg.enable_spy_relative_target is False
        assert cfg.enable_sector_relative_target is False
        assert cfg.enable_triple_barrier_target is False
        assert cfg.primary_target == "vol_scaled"

    def test_valid_primary_target_values(self):
        valid = {"raw_return", "vol_scaled", "spy_relative",
                 "sector_relative_vol_scaled", "triple_barrier"}
        cfg = TargetConfig()
        assert cfg.primary_target in valid

    def test_enable_flags_are_bool(self):
        cfg = TargetConfig()
        flags = [
            cfg.enable_raw_return_target,
            cfg.enable_vol_scaled_target,
            cfg.enable_spy_relative_target,
            cfg.enable_sector_relative_target,
            cfg.enable_triple_barrier_target,
        ]
        assert all(isinstance(f, bool) for f in flags)


# ── RegimeConfig ──────────────────────────────────────────────────────────────

class TestRegimeConfig:
    def test_all_disabled_by_default(self):
        cfg = RegimeConfig()
        assert cfg.enable_vix_regime is False
        assert cfg.enable_spy_trend_regime is False
        assert cfg.enable_yield_curve_regime is False
        assert cfg.enable_credit_spread_regime is False
        assert cfg.enable_sector_momentum_regime is False

    def test_can_enable_individually(self):
        cfg = RegimeConfig(enable_vix_regime=True)
        assert cfg.enable_vix_regime is True
        assert cfg.enable_spy_trend_regime is False  # others unchanged


# ── PortfolioRiskConfig ───────────────────────────────────────────────────────

class TestPortfolioRiskConfig:
    def test_defaults(self):
        cfg = PortfolioRiskConfig()
        assert cfg.max_position_pct == pytest.approx(0.35)
        assert cfg.max_sector_exposure_pct == pytest.approx(0.40)
        assert cfg.max_names_per_sector == 5
        assert cfg.max_gross_exposure == pytest.approx(1.0)
        assert cfg.max_net_beta == pytest.approx(0.80)
        assert cfg.vix_scale_threshold == pytest.approx(35.0)
        assert cfg.earnings_blackout_days == 3

    def test_position_pct_in_range(self):
        cfg = PortfolioRiskConfig()
        assert 0 < cfg.max_position_pct <= 1.0

    def test_sector_exposure_gte_position(self):
        cfg = PortfolioRiskConfig()
        assert cfg.max_sector_exposure_pct >= cfg.max_position_pct


# ── ExecutionConfig ───────────────────────────────────────────────────────────

class TestExecutionConfig:
    def test_defaults(self):
        cfg = ExecutionConfig()
        assert cfg.use_limit_orders is False
        assert cfg.max_spread_pct == pytest.approx(0.005)
        assert cfg.avoid_first_minutes_after_open == 15
        assert cfg.avoid_last_minutes_before_close == 10
        assert cfg.cancel_unfilled_after_seconds == 60
        assert cfg.paper_trading is True

    def test_paper_trading_on_by_default(self):
        assert ExecutionConfig().paper_trading is True

    def test_timing_windows_positive(self):
        cfg = ExecutionConfig()
        assert cfg.avoid_first_minutes_after_open > 0
        assert cfg.avoid_last_minutes_before_close > 0


# ── EnsembleConfig ────────────────────────────────────────────────────────────

class TestEnsembleConfig:
    def test_defaults(self):
        cfg = EnsembleConfig()
        assert cfg.enable_xgb is True
        assert cfg.enable_random_forest is False
        assert cfg.enable_extra_trees is False
        assert cfg.enable_elasticnet is False
        assert cfg.enable_ridge is False
        assert cfg.require_model_agreement is True
        assert cfg.min_model_agreement_fraction == pytest.approx(0.67)

    def test_active_models_default(self):
        cfg = EnsembleConfig()
        assert cfg.active_models == ["xgb"]

    def test_active_models_multi(self):
        cfg = EnsembleConfig(enable_xgb=True, enable_random_forest=True)
        assert set(cfg.active_models) == {"xgb", "rf"}

    def test_active_models_empty_when_all_disabled(self):
        cfg = EnsembleConfig(enable_xgb=False)
        assert cfg.active_models == []

    def test_agreement_fraction_in_range(self):
        cfg = EnsembleConfig()
        assert 0.5 <= cfg.min_model_agreement_fraction <= 1.0


# ── CalibrationConfig ─────────────────────────────────────────────────────────

class TestCalibrationConfig:
    def test_defaults(self):
        cfg = CalibrationConfig()
        assert cfg.enable_prediction_bucket_calibration is False
        assert cfg.bucket_edges == [0.5, 1.0, 1.5, 2.0]
        assert cfg.min_bucket_sample_size == 30

    def test_bucket_edges_sorted(self):
        cfg = CalibrationConfig()
        assert cfg.bucket_edges == sorted(cfg.bucket_edges)

    def test_bucket_edges_independent_instances(self):
        a = CalibrationConfig()
        b = CalibrationConfig()
        a.bucket_edges.append(3.0)
        assert b.bucket_edges == [0.5, 1.0, 1.5, 2.0]  # no shared mutable state

    def test_disabled_by_default(self):
        assert CalibrationConfig().enable_prediction_bucket_calibration is False


# ── Integration: AppConfig round-trip ─────────────────────────────────────────

class TestAppConfigIntegration:
    def test_fresh_appconfig_matches_settings(self):
        fresh = AppConfig()
        assert fresh.feature_selection.min_features == SETTINGS.feature_selection.min_features
        assert fresh.targets.primary_target == SETTINGS.targets.primary_target
        assert fresh.execution.paper_trading == SETTINGS.execution.paper_trading

    def test_no_regime_features_enabled_by_default(self):
        r = SETTINGS.regime
        assert not any([
            r.enable_vix_regime,
            r.enable_spy_trend_regime,
            r.enable_yield_curve_regime,
            r.enable_credit_spread_regime,
            r.enable_sector_momentum_regime,
        ])

    def test_only_xgb_active_in_ensemble(self):
        assert SETTINGS.ensemble.active_models == ["xgb"]

    def test_calibration_off_by_default(self):
        assert SETTINGS.calibration.enable_prediction_bucket_calibration is False
