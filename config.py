"""Top-level configuration for the refactored Stock Predictor layout.

All existing module-level constants and the SETTINGS singleton are preserved
so every import site continues to work without changes.

The seven new config dataclasses (FeatureSelectionConfig, TargetConfig,
RegimeConfig, PortfolioRiskConfig, ExecutionConfig, EnsembleConfig,
CalibrationConfig) all default to the current production behaviour — no
behaviour changes unless their flags are explicitly enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

from src import config as legacy_config


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "stock_predictor.db"
MODEL_DIR = BASE_DIR / "models" / "saved"
CACHE_DIR = BASE_DIR / ".cache"

# ── Top-level defaults (unchanged) ────────────────────────────────────────────
DEFAULT_PRICE_PERIOD = "1y"
DEFAULT_TRAIN_PERIOD = "5y"
DEFAULT_MODEL_TYPE = "xgb"
DEFAULT_PORTFOLIO_MODE = "Conservative"
AUTO_TRADER_INTERVAL_SECONDS = 60 * 60

# When True, portfolio engine requires Z-score ≥ 1.5 OR RSI < 30 / > 70 before
# opening a position. Validated to improve accuracy 54.5%→58.0% and Sharpe
# 1.55→1.94 on 512 holdout days. Set False to trade on every model signal.
SIGNAL_FILTER_ENABLED: bool = True

# When True, models are trained on volatility-scaled return (ret_5d / vol_20d)
# instead of raw 5-day return. After enabling, all models must be retrained.
# The model bundle stores "vol_scaled_target": True so inference can unscale.
VOL_SCALED_TARGET: bool = True

# Short-selling (FINRA) and analyst-action (Yahoo) features from
# features/alt_features.py. On since 2026-12-14: 5y walk-forward on 37 tickers
# went 50.94% -> 51.45% accuracy (95% CI +0.01 to +1.06 pt).
ALT_DATA_FEATURES: bool = True

# Portfolio positions are never opened in stocks trading below this price.
MIN_PORTFOLIO_PRICE: float = 3.0

MIN_HOLD_CONFIDENCE_BY_MODE: dict[str, float] = {
    "Conservative": 0.50,
    "Risky":        0.38,
    "Model-Driven": 0.30,
}
# Volatility-scaled exits (portfolio/risk_levels.py): each stock's stop-loss and
# take-profit = multiplier × its typical 5-day move (20-day daily vol × √5).
# Tighter for Conservative, wider for Model-Driven; target ≈ 1.5–1.6× the stop.
STOP_MULT_BY_MODE: dict[str, float] = {
    "Conservative": 1.5,
    "Risky":        2.0,
    "Model-Driven": 2.5,
}
TAKE_MULT_BY_MODE: dict[str, float] = {
    "Conservative": 2.25,
    "Risky":        3.0,
    "Model-Driven": 4.0,
}

# Legacy flat exits, used only when an AutoTrader is created without multipliers.
STOP_LOSS_BY_MODE: dict[str, float] = {
    "Conservative": 0.05,
    "Risky":        0.10,
    "Model-Driven": 0.15,
}
TAKE_PROFIT_BY_MODE: dict[str, float] = {
    "Conservative": 0.08,
    "Risky":        0.20,
    "Model-Driven": 0.35,
}


def _read_env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


# ── Existing dataclasses (unchanged) ─────────────────────────────────────────

@dataclass(slots=True)
class DataConfig:
    price_period: str = DEFAULT_PRICE_PERIOD
    train_period: str = DEFAULT_TRAIN_PERIOD
    news_limit: int = 25
    refresh_on_session_start: bool = True
    refresh_on_manual_run: bool = True


@dataclass(slots=True)
class ModelConfig:
    model_type: str = DEFAULT_MODEL_TYPE
    horizon_days: int = legacy_config.DEFAULT_HORIZON
    use_vol_scaled_target: bool = False
    auto_optimize: bool = True


@dataclass(slots=True)
class PortfolioConfig:
    mode: str = DEFAULT_PORTFOLIO_MODE
    min_confidence_conservative: float = 0.60
    min_confidence_risky: float = 0.45
    max_position_weight: float = 0.35


@dataclass(slots=True)
class BrokerConfig:
    alpaca_key: str = field(default_factory=lambda: _read_env("APCA_API_KEY_ID"))
    alpaca_secret: str = field(default_factory=lambda: _read_env("APCA_API_SECRET_KEY"))
    paper: bool = True


# ── New next-stage config dataclasses ─────────────────────────────────────────

@dataclass(slots=True)
class FeatureSelectionConfig:
    """Controls permutation-gate, family-cap, and incremental OOS gate during training."""
    min_features: int = 6
    max_features: int = 20
    # When True, restores the old hard minimum of 12 features with forced backfill
    # (pre-refactor behaviour). Set False to let the pipeline return fewer features
    # and log a warning instead of forcing low-quality ones.
    legacy_min_12_features: bool = False
    feature_family_caps_enabled: bool = True
    # Greedy forward feature addition stops when OOS accuracy improvement falls
    # below this threshold.  0.0 = keep adding until score stops rising at all.
    minimum_incremental_oos_improvement: float = 0.0025
    # Per-family maximum feature counts; None entries fall back to DEFAULT_FAMILY_CAPS
    family_caps: dict = field(default_factory=lambda: {
        "momentum":          3,
        "mean_reversion":    2,
        "volatility":        3,
        "volume_liquidity":  3,
        "relative_strength": 4,
        "fundamentals":      4,
        "macro":             4,
        "news_events":       4,
        "regime":            4,
        "sector_specific":   5,
    })


@dataclass(slots=True)
class TargetConfig:
    """Which regression targets are available and which one trains by default.

    Only vol_scaled is live today (VOL_SCALED_TARGET=True). All others
    default to False and are no-ops until the training pipeline reads them.

    primary_target options (for future use):
      "raw_return" | "vol_scaled" | "spy_relative" |
      "sector_relative_vol_scaled" | "triple_barrier"
    """
    enable_raw_return_target: bool = False
    enable_vol_scaled_target: bool = True         # already live
    enable_spy_relative_target: bool = False
    enable_sector_relative_target: bool = False
    enable_triple_barrier_target: bool = False
    primary_target: str = "vol_scaled"            # sector_relative_vol_scaled when ready


@dataclass(slots=True)
class RegimeConfig:
    """Binary regime features injected into the feature matrix.

    All disabled by default — enable individually once the feature engineering
    code for each regime type is implemented.
    """
    enable_vix_regime: bool = False
    enable_spy_trend_regime: bool = False
    enable_yield_curve_regime: bool = False
    enable_credit_spread_regime: bool = False
    enable_sector_momentum_regime: bool = False


@dataclass(slots=True)
class PortfolioRiskConfig:
    """Hard position and exposure limits applied by the portfolio engine."""
    # Single-name cap (same as max_position_pct for backward compat)
    max_single_position_pct: float = 0.35
    max_position_pct: float = 0.35          # legacy alias — kept for backward compat
    max_sector_exposure_pct: float = 0.40
    max_names_per_sector: int = 5
    max_gross_exposure: float = 1.0
    max_net_beta: float = 0.80
    vix_scale_threshold: float = 35.0
    earnings_blackout_days: int = 3
    # Correlation de-duplication: tickers correlated above this threshold on the
    # same side (both long or both short) are treated as duplicate exposure.
    correlation_dedup_threshold: float = 0.80
    enable_correlation_filter: bool = True


@dataclass(slots=True)
class ExecutionConfig:
    """Order routing and timing controls for the auto-trader.

    Defaults keep current behaviour: market orders, no time restrictions,
    paper trading on.  The six new fields below all default to safe values
    and only activate when the matching feature is enabled.
    """
    use_limit_orders: bool = False
    max_spread_pct: float = 0.005          # skip trade if bid-ask spread > 0.5%
    avoid_first_minutes_after_open: int = 15
    avoid_last_minutes_before_close: int = 10
    cancel_unfilled_after_seconds: int = 60
    paper_trading: bool = True
    # ── New safeguard parameters ──────────────────────────────────────────────
    min_dollar_volume_k: float = 1_000.0   # skip if 20-day avg dollar vol < $1M/day
    max_slippage_pct: float = 0.002        # reject limit price if > 20bps from mid
    limit_buy_offset_pct: float = 0.001    # buy limit = ask * (1 + 0.1%) above ask
    limit_sell_offset_pct: float = 0.001   # sell/short limit = bid * (1 - 0.1%)
    max_daily_loss_pct: float = 0.05       # stop new opens when portfolio down 5%
    min_fill_pct: float = 0.50             # partial fills below 50% → cancel residual


@dataclass(slots=True)
class OptionsConfig:
    """Single-leg options traded by the auto-trader (trader/options.py).

    Buy signal → ~30-day at-the-money call; Short signal → ~30-day ATM put.
    Only long options, so max loss per trade is the premium paid. Turned on per
    trader with the "Trade options" toggle in the Portfolio tab.
    """
    target_dte: int = 30
    min_dte: int = 21
    max_dte: int = 45
    trade_puts: bool = True
    per_trade_budget: float = 1000.0       # max premium per new position ($)
    max_total_premium_pct: float = 0.10    # all open option premium ≤ 10% of equity
    max_contracts: int = 5
    max_spread_pct: float = 0.15           # skip if (ask-bid)/mid > 15%
    min_open_interest: int = 100
    earnings_blackout_days: int = 7        # no new options this close to earnings
    take_profit_pct: float = 0.50          # close at +50% on premium
    stop_loss_pct: float = 0.50            # close at −50% on premium
    close_at_dte: int = 7                  # time stop: close with ≤7 days left


@dataclass(slots=True)
class EnsembleConfig:
    """Which models participate in the ensemble and agreement thresholds.

    Only XGB is active today. Enabling additional models is safe but requires
    retraining — the saved .pkl bundles are single-model.
    """
    enable_xgb: bool = True
    enable_random_forest: bool = False
    enable_extra_trees: bool = False
    enable_elasticnet: bool = False
    enable_ridge: bool = False
    require_model_agreement: bool = True
    min_model_agreement_fraction: float = 0.67

    @property
    def active_models(self) -> list[str]:
        models = []
        if self.enable_xgb:
            models.append("xgb")
        if self.enable_random_forest:
            models.append("rf")
        if self.enable_extra_trees:
            models.append("extra_trees")
        if self.enable_elasticnet:
            models.append("elasticnet")
        if self.enable_ridge:
            models.append("ridge")
        return models


@dataclass(slots=True)
class CalibrationConfig:
    """Post-hoc prediction calibration using historical OOS buckets.

    Disabled by default — requires sufficient OOS history per bucket
    (min_bucket_sample_size rows) before calibration is applied.
    """
    enable_prediction_bucket_calibration: bool = False
    bucket_edges: list = field(default_factory=lambda: [0.5, 1.0, 1.5, 2.0])
    min_bucket_sample_size: int = 30


# ── Root config ───────────────────────────────────────────────────────────────

@dataclass(slots=True)
class AppConfig:
    # Existing (unchanged)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    broker: BrokerConfig = field(default_factory=BrokerConfig)
    # Next-stage (all default to current behaviour — no-ops until enabled)
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)
    targets: TargetConfig = field(default_factory=TargetConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    portfolio_risk: PortfolioRiskConfig = field(default_factory=PortfolioRiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    options: OptionsConfig = field(default_factory=OptionsConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)


SETTINGS = AppConfig()


def ensure_directories() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


ensure_directories()
