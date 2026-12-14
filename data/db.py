"""Database helpers and schema management for the refactored pipeline."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3

from config import DATABASE_PATH


SCHEMA = """
CREATE TABLE IF NOT EXISTS cached_prices (
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    volume REAL,
    refreshed_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (ticker, trade_date)
);

CREATE TABLE IF NOT EXISTS cached_fundamentals (
    ticker TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    earnings_date TEXT,
    payload_json TEXT NOT NULL,
    refreshed_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (ticker, as_of_date)
);

CREATE TABLE IF NOT EXISTS historical_fundamentals (
    ticker TEXT NOT NULL,
    effective_date TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    refreshed_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (ticker, effective_date)
);

CREATE TABLE IF NOT EXISTS macro_history (
    snapshot_date TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    refreshed_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS scored_headlines (
    ticker TEXT NOT NULL,
    published_at TEXT NOT NULL,
    headline TEXT NOT NULL,
    source TEXT,
    url TEXT,
    sentiment_score REAL,
    risk_score INTEGER NOT NULL,
    direction TEXT NOT NULL,
    is_major INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    refreshed_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (ticker, published_at, headline)
);

CREATE TABLE IF NOT EXISTS headline_classifications (
    headline_hash TEXT PRIMARY KEY,
    headline TEXT NOT NULL,
    classification TEXT NOT NULL,
    reason TEXT,
    model_used TEXT,
    classified_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS data_quality_snapshots (
    ticker TEXT NOT NULL,
    as_of_timestamp TEXT NOT NULL,
    stage TEXT NOT NULL,
    completeness_score REAL,
    source_summary_json TEXT,
    metrics_json TEXT NOT NULL,
    PRIMARY KEY (ticker, as_of_timestamp, stage)
);

CREATE TABLE IF NOT EXISTS feature_snapshots (
    ticker TEXT NOT NULL,
    as_of_timestamp TEXT NOT NULL,
    feature_json TEXT NOT NULL,
    metadata_json TEXT,
    PRIMARY KEY (ticker, as_of_timestamp)
);

CREATE TABLE IF NOT EXISTS inference_results (
    ticker TEXT NOT NULL,
    as_of_timestamp TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_path TEXT,
    predicted_direction TEXT NOT NULL,
    predicted_price_target REAL,
    confidence_score REAL,
    accuracy_score REAL,
    last_close REAL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (ticker, as_of_timestamp, model_name)
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    tickers_json TEXT NOT NULL,
    capital REAL,
    portfolio_mode TEXT,
    status TEXT NOT NULL,
    payload_json TEXT
);

CREATE TABLE IF NOT EXISTS portfolio_recommendations (
    ticker TEXT NOT NULL,
    as_of_timestamp TEXT NOT NULL,
    portfolio_mode TEXT NOT NULL,
    action TEXT NOT NULL,
    target_weight REAL NOT NULL,
    confidence_score REAL,
    rationale TEXT,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (ticker, as_of_timestamp, portfolio_mode)
);

CREATE TABLE IF NOT EXISTS strategy_scorecards (
    ticker TEXT NOT NULL,
    as_of_timestamp TEXT NOT NULL,
    portfolio_mode TEXT NOT NULL,
    recommended_structure TEXT NOT NULL,
    strategy_bucket TEXT,
    rationale TEXT,
    recent_hit_rate REAL,
    recent_avg_return REAL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (ticker, as_of_timestamp, portfolio_mode, recommended_structure)
);

CREATE TABLE IF NOT EXISTS trade_log (
    trade_id TEXT PRIMARY KEY,
    logged_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    action TEXT NOT NULL,
    quantity REAL,
    price REAL,
    confidence_score REAL,
    portfolio_mode TEXT,
    broker_order_id TEXT,
    notes TEXT,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trade_scorecard (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id_open             TEXT,
    trade_id_close            TEXT,
    ticker                    TEXT    NOT NULL,
    sector                    TEXT,
    side                      TEXT    NOT NULL,
    entry_date                TEXT    NOT NULL,
    exit_date                 TEXT,
    entry_price               REAL    NOT NULL,
    exit_price                REAL,
    quantity                  REAL    NOT NULL,
    gross_return              REAL,
    net_return_after_slippage REAL,
    slippage_cost             REAL,
    max_drawdown_during_trade REAL,
    max_favorable_excursion   REAL,
    exit_reason               TEXT,
    model_signal_at_entry     TEXT,
    model_signal_at_exit      TEXT,
    confidence_at_entry       REAL,
    confidence_at_exit        REAL,
    regime_at_entry           TEXT,
    target_type               TEXT,
    model_type                TEXT,
    portfolio_mode            TEXT,
    status                    TEXT    DEFAULT 'open',
    created_at                TEXT    DEFAULT CURRENT_TIMESTAMP,
    updated_at                TEXT    DEFAULT CURRENT_TIMESTAMP,
    payload_json              TEXT
);

CREATE INDEX IF NOT EXISTS idx_ts_ticker_status ON trade_scorecard(ticker, status);
CREATE INDEX IF NOT EXISTS idx_ts_entry_date    ON trade_scorecard(entry_date DESC);
"""


@contextmanager
def connect(db_path: Path | None = None):
    path = db_path or DATABASE_PATH
    conn = sqlite3.connect(path, timeout=30)  # parallel refresh/training share the DB
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_schema() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
