"""Top-level configuration for the refactored Stock Predictor layout."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

from src import config as legacy_config


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "stock_predictor.db"
MODEL_DIR = BASE_DIR / "models" / "saved"
CACHE_DIR = BASE_DIR / ".cache"
DEFAULT_PRICE_PERIOD = "1y"
DEFAULT_TRAIN_PERIOD = "5y"
DEFAULT_MODEL_TYPE = "xgb"
DEFAULT_PORTFOLIO_MODE = "Conservative"
AUTO_TRADER_INTERVAL_SECONDS = 60 * 60


def _read_env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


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


@dataclass(slots=True)
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    broker: BrokerConfig = field(default_factory=BrokerConfig)


SETTINGS = AppConfig()


def ensure_directories() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


ensure_directories()
