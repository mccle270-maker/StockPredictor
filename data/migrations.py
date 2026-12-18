"""Idempotent schema migrations for the stock predictor database.

Each migration adds tables or columns that were absent from the original schema.
All migrations are safe to run multiple times:
  - Tables use CREATE TABLE IF NOT EXISTS
  - Columns use ALTER TABLE … ADD COLUMN IF NOT EXISTS (SQLite 3.37+)

Usage:
    from data.migrations import run_migrations
    run_migrations()
"""

from __future__ import annotations

import logging
from typing import Callable

_log = logging.getLogger(__name__)


# ── Column / table helpers ─────────────────────────────────────────────────────

def _table_exists(conn, table: str) -> bool:
    return bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
    )


def _col_exists(conn, table: str, col: str) -> bool:
    return col in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _add_col(conn, table: str, col: str, col_type: str) -> bool:
    """Add column if absent.  Returns True when a column was added."""
    if _col_exists(conn, table, col):
        return False
    conn.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {col} {col_type}")
    return True


# ── Migration 001: extend prediction_history ───────────────────────────────────

def _m001_prediction_history_scorecard_cols(conn) -> None:
    """Add expanded scorecard columns to prediction_history."""
    if not _table_exists(conn, "prediction_history"):
        return   # table created by src/data/database.py on first run

    added = []
    for col, col_type in [
        ("target_type",            "TEXT"),
        ("prediction_z",           "REAL"),
        ("predicted_direction",    "INTEGER"),
        ("realized_direction",     "INTEGER"),
        ("realized_excess_return", "REAL"),
        ("prediction_bucket",      "TEXT"),
        ("calibration_json",       "TEXT"),
    ]:
        if _add_col(conn, "prediction_history", col, col_type):
            added.append(col)
    if added:
        _log.info("[migration 001] prediction_history: added %s", added)


# ── Migration 002: trade_scorecard table ──────────────────────────────────────

def _m002_trade_scorecard_table(conn) -> None:
    """Create trade_scorecard for complete round-trip trade analytics."""
    conn.execute("""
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
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_ts_ticker_status
        ON trade_scorecard(ticker, status)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_ts_entry_date
        ON trade_scorecard(entry_date DESC)
    """)
    _log.debug("[migration 002] trade_scorecard ready")


# ── Migration 003: prediction_history indexes ──────────────────────────────────

def _m003_prediction_history_indexes(conn) -> None:
    """Add composite indexes for scorecard query patterns."""
    if not _table_exists(conn, "prediction_history"):
        return
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_ph_target_bucket
        ON prediction_history(target_type, prediction_bucket)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_ph_model_horizon
        ON prediction_history(model_type, horizon)
    """)


# ── Migration 004: trade_log scorecard columns ────────────────────────────────

def _m004_trade_log_extra_cols(conn) -> None:
    """Add side column to trade_log for easier scorecard matching."""
    if not _table_exists(conn, "trade_log"):
        return
    added = []
    for col, col_type in [
        ("side",         "TEXT"),    # "long" | "short"
        ("regime",       "TEXT"),    # regime label at time of trade
        ("target_type",  "TEXT"),
    ]:
        if _add_col(conn, "trade_log", col, col_type):
            added.append(col)
    if added:
        _log.info("[migration 004] trade_log: added %s", added)


# ── Registry & runner ──────────────────────────────────────────────────────────

_MIGRATIONS: list[tuple[str, Callable]] = [
    ("001_prediction_history_scorecard_cols", _m001_prediction_history_scorecard_cols),
    ("002_trade_scorecard_table",             _m002_trade_scorecard_table),
    ("003_prediction_history_indexes",        _m003_prediction_history_indexes),
    ("004_trade_log_extra_cols",              _m004_trade_log_extra_cols),
]


def run_migrations(conn=None) -> list[str]:
    """Apply all migrations.  Safe to call multiple times.

    Pass an existing connection to run within a transaction, or leave None
    to open/close a fresh connection per migration (the safer default).
    Returns list of migration names that were attempted.
    """
    from data.db import connect

    attempted: list[str] = []
    errors: list[str] = []

    def _run_one(name: str, fn: Callable, c) -> None:
        try:
            fn(c)
            attempted.append(name)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            _log.debug("[migration] %s — %s", name, exc)

    if conn is not None:
        for name, fn in _MIGRATIONS:
            _run_one(name, fn, conn)
    else:
        with connect() as c:
            for name, fn in _MIGRATIONS:
                _run_one(name, fn, c)

    if errors:
        _log.warning("[migrations] %d error(s) (may be pre-applied): %s", len(errors), errors)

    return attempted
