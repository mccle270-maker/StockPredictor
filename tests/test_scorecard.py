"""Tests for models/scorecard.py — prediction and trade scorecard."""

from __future__ import annotations

import math
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd


# ── In-memory DB fixture ───────────────────────────────────────────────────────

def _make_conn(schema_sql: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(schema_sql)
    conn.commit()
    return conn


PREDICTION_HISTORY_DDL = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    ticker TEXT NOT NULL,
    period TEXT NOT NULL DEFAULT '1y',
    model_type TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    pred_next_ret REAL,
    pred_next_price REAL,
    prob_up REAL,
    prob_down REAL,
    last_close REAL,
    confidence_score REAL,
    actual_ret REAL,
    actual_price REAL,
    outcome_date DATE,
    was_correct INTEGER,
    prediction_json TEXT,
    target_type TEXT,
    prediction_z REAL,
    predicted_direction INTEGER,
    realized_direction INTEGER,
    realized_excess_return REAL,
    prediction_bucket TEXT,
    calibration_json TEXT,
    UNIQUE(ticker, timestamp, model_type, horizon)
);
"""

TRADE_SCORECARD_DDL = """
CREATE TABLE IF NOT EXISTS trade_scorecard (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id_open TEXT,
    trade_id_close TEXT,
    ticker TEXT NOT NULL,
    sector TEXT,
    side TEXT NOT NULL,
    entry_date TEXT NOT NULL,
    exit_date TEXT,
    entry_price REAL NOT NULL,
    exit_price REAL,
    quantity REAL NOT NULL,
    gross_return REAL,
    net_return_after_slippage REAL,
    slippage_cost REAL,
    max_drawdown_during_trade REAL,
    max_favorable_excursion REAL,
    exit_reason TEXT,
    model_signal_at_entry TEXT,
    model_signal_at_exit TEXT,
    confidence_at_entry REAL,
    confidence_at_exit REAL,
    regime_at_entry TEXT,
    target_type TEXT,
    model_type TEXT,
    portfolio_mode TEXT,
    status TEXT DEFAULT 'open',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    payload_json TEXT
);
"""

FULL_DDL = PREDICTION_HISTORY_DDL + TRADE_SCORECARD_DDL


# ── Helpers ────────────────────────────────────────────────────────────────────

def _patch_connect(conn):
    """Context-manager that patches models.scorecard.connect to use `conn`.

    scorecard.py does `from data.db import connect` so we must patch the
    name in that module's namespace, not in data.db itself.
    """
    from contextlib import contextmanager

    @contextmanager
    def _fake_connect(*args, **kwargs):
        yield conn
        conn.commit()

    return patch("models.scorecard.connect", _fake_connect)


# ── Bucket classification ──────────────────────────────────────────────────────

class TestBucketClassification(unittest.TestCase):

    def _classify(self, z):
        from models.scorecard import _classify_bucket
        return _classify_bucket(z)

    def test_strong_long(self):
        self.assertEqual(self._classify(2.0),  "strong_long")

    def test_long(self):
        self.assertEqual(self._classify(1.0),  "long")

    def test_neutral(self):
        self.assertEqual(self._classify(0.0),  "neutral")

    def test_short(self):
        self.assertEqual(self._classify(-1.0), "short")

    def test_strong_short(self):
        self.assertEqual(self._classify(-2.0), "strong_short")

    def test_boundary_exactly_1_5(self):
        self.assertEqual(self._classify(1.5),  "strong_long")

    def test_boundary_negative_1_5(self):
        self.assertEqual(self._classify(-1.5), "strong_short")


# ── Metric helpers ─────────────────────────────────────────────────────────────

class TestComputeMetrics(unittest.TestCase):

    def _metrics(self, rets, horizon=5):
        from models.scorecard import _compute_metrics
        return _compute_metrics(pd.Series(rets), horizon)

    def test_insufficient_data_returns_none(self):
        m = self._metrics([0.01, 0.02])
        self.assertIsNone(m["sharpe"])

    def test_positive_returns_positive_sharpe(self):
        rets = [0.02] * 20
        m = self._metrics(rets)
        # All identical positive returns — std=0, Sharpe should be None
        self.assertIsNone(m["sharpe"])

    def test_mixed_returns_sharpe_exists(self):
        np.random.seed(42)
        rets = np.random.normal(0.001, 0.01, 100).tolist()
        m = self._metrics(rets)
        self.assertIsNotNone(m["sharpe"])
        self.assertIsNotNone(m["sortino"])
        self.assertIsNotNone(m["max_drawdown"])
        self.assertLessEqual(m["max_drawdown"], 0.0)

    def test_annualized_return_formula(self):
        rets = [0.01] * 100
        m = self._metrics(rets, horizon=5)
        # ann_ret = (1.01)^(252/5) - 1 ≈ huge
        self.assertGreater(m["annualized_return"], 0.0)

    def test_n_equals_input_length(self):
        rets = [0.01] * 10
        m = self._metrics(rets)
        self.assertEqual(m["n"], 10)


class TestProfitFactor(unittest.TestCase):

    def _pf(self, rets):
        from models.scorecard import _profit_factor
        return _profit_factor(pd.Series(rets))

    def test_all_wins_returns_none(self):
        self.assertIsNone(self._pf([0.01, 0.02, 0.03]))

    def test_mixed(self):
        # wins=0.03, losses=0.01 → pf=3.0
        pf = self._pf([0.01, 0.02, -0.01])
        self.assertAlmostEqual(pf, 3.0, places=3)


class TestPrecisionAtDecile(unittest.TestCase):

    def _precision(self, zscores, correct, top=True):
        from models.scorecard import _precision_at_decile
        df = pd.DataFrame({"prediction_z": zscores, "was_correct": correct})
        return _precision_at_decile(df, top=top)

    def test_insufficient_data_returns_none(self):
        self.assertIsNone(self._precision([1.0] * 5, [1] * 5))

    def test_top_decile_all_correct(self):
        zscores = list(range(100))
        correct = [1 if z >= 90 else 0 for z in zscores]
        p = self._precision(zscores, correct, top=True)
        self.assertEqual(p, 1.0)

    def test_bottom_decile_all_wrong(self):
        zscores = list(range(100))
        correct = [0 if z < 10 else 1 for z in zscores]
        p = self._precision(zscores, correct, top=False)
        self.assertEqual(p, 0.0)


# ── Prediction logging (with patched DB) ──────────────────────────────────────

class TestLogPrediction(unittest.TestCase):

    def setUp(self):
        self.conn = _make_conn(FULL_DDL)

    def tearDown(self):
        self.conn.close()

    def test_log_prediction_inserts_row(self):
        from models.scorecard import log_prediction
        with _patch_connect(self.conn):
            row_id = log_prediction(
                "AAPL", 5, "xgb", "vol_scaled_forward_return", 0.02,
                last_close=150.0, confidence=0.65, period="1y",
            )
        self.assertIsNotNone(row_id)
        row = self.conn.execute("SELECT * FROM prediction_history WHERE id=?", (row_id,)).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["ticker"], "AAPL")
        self.assertEqual(row["horizon"], 5)
        self.assertEqual(row["pred_next_ret"], 0.02)
        self.assertEqual(row["predicted_direction"], 1)

    def test_bucket_set_correctly(self):
        from models.scorecard import log_prediction
        with _patch_connect(self.conn):
            row_id = log_prediction(
                "MSFT", 5, "xgb", "raw_forward_return", -0.03,
                pred_z=-2.0,
            )
        row = self.conn.execute("SELECT prediction_bucket FROM prediction_history WHERE id=?", (row_id,)).fetchone()
        self.assertEqual(row["prediction_bucket"], "strong_short")

    def test_negative_pred_direction_minus_1(self):
        from models.scorecard import log_prediction
        with _patch_connect(self.conn):
            row_id = log_prediction("TSLA", 5, "xgb", "raw", -0.01)
        row = self.conn.execute("SELECT predicted_direction FROM prediction_history WHERE id=?", (row_id,)).fetchone()
        self.assertEqual(row["predicted_direction"], -1)


# ── Trade open/close (with patched DB) ────────────────────────────────────────

class TestOpenCloseTrade(unittest.TestCase):

    def setUp(self):
        self.conn = _make_conn(FULL_DDL)

    def tearDown(self):
        self.conn.close()

    def test_open_trade_inserts_row(self):
        from models.scorecard import open_trade
        with _patch_connect(self.conn):
            row_id = open_trade(
                trade_id_open="tid-001",
                ticker="AAPL",
                side="long",
                entry_price=150.0,
                quantity=10,
                sector="Technology",
            )
        self.assertIsNotNone(row_id)
        row = self.conn.execute("SELECT * FROM trade_scorecard WHERE id=?", (row_id,)).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["ticker"], "AAPL")
        self.assertEqual(row["side"], "long")
        self.assertEqual(row["entry_price"], 150.0)
        self.assertEqual(row["status"], "open")

    def test_close_trade_computes_gross_return(self):
        from models.scorecard import open_trade, close_trade

        # Patch _compute_mfe_mdd to avoid OHLCV dependency
        with _patch_connect(self.conn):
            with patch("models.scorecard._compute_mfe_mdd", return_value=(0.05, 0.02)):
                open_trade("tid-002", "MSFT", "long", 200.0, 5)
                result = close_trade("MSFT", "long", 220.0, "stop_profit")

        self.assertNotIn("error", result)
        self.assertAlmostEqual(result["gross_return"], 0.1, places=4)  # (220-200)/200 = 0.10

    def test_close_short_computes_return_correctly(self):
        from models.scorecard import open_trade, close_trade

        with _patch_connect(self.conn):
            with patch("models.scorecard._compute_mfe_mdd", return_value=(0.05, 0.02)):
                open_trade("tid-003", "TSLA", "short", 300.0, 3)
                # Price fell from 300 → 270, short wins
                result = close_trade("TSLA", "short", 270.0, "target")

        self.assertNotIn("error", result)
        expected = (300 - 270) / 300
        self.assertAlmostEqual(result["gross_return"], expected, places=4)

    def test_close_trade_no_open_returns_error(self):
        from models.scorecard import close_trade
        with _patch_connect(self.conn):
            result = close_trade("NVDA", "long", 400.0, "manual")
        self.assertIn("error", result)

    def test_open_then_close_sets_status_closed(self):
        from models.scorecard import open_trade, close_trade

        with _patch_connect(self.conn):
            with patch("models.scorecard._compute_mfe_mdd", return_value=(None, None)):
                open_trade("tid-004", "GOOGL", "long", 100.0, 1)
                close_trade("GOOGL", "long", 110.0, "target")

        row = self.conn.execute(
            "SELECT status FROM trade_scorecard WHERE trade_id_open='tid-004'"
        ).fetchone()
        self.assertEqual(row["status"], "closed")


# ── Prediction report ──────────────────────────────────────────────────────────

class TestPredictionReport(unittest.TestCase):

    def _make_df(self, n=50, hit_rate=0.6, horizon=5):
        np.random.seed(0)
        pred = np.random.normal(0.01, 0.02, n)
        actual = np.where(
            np.random.rand(n) < hit_rate,
            np.abs(np.random.normal(0.01, 0.02, n)),
            -np.abs(np.random.normal(0.01, 0.02, n)),
        )
        return pd.DataFrame({
            "pred_next_ret": pred,
            "actual_ret": actual,
            "was_correct": (np.sign(pred) == np.sign(actual)).astype(int),
            "horizon": [horizon] * n,
            "confidence_score": np.random.uniform(0.4, 0.9, n),
            "prediction_z": np.random.normal(0, 1, n),
            "prediction_bucket": np.random.choice(
                ["strong_long", "long", "neutral", "short", "strong_short"], n
            ),
            "model_type": ["xgb"] * n,
            "target_type": ["vol_scaled_forward_return"] * n,
        })

    def test_report_has_required_keys(self):
        from models.scorecard import prediction_report
        df = self._make_df()
        report = prediction_report(df)
        for key in ("hit_rate", "sharpe", "sortino", "max_drawdown",
                    "profit_factor", "precision_top_decile", "total_predictions"):
            self.assertIn(key, report)

    def test_hit_rate_in_range(self):
        from models.scorecard import prediction_report
        df = self._make_df(hit_rate=0.6)
        report = prediction_report(df)
        self.assertIsNotNone(report["hit_rate"])
        self.assertGreaterEqual(report["hit_rate"], 0.0)
        self.assertLessEqual(report["hit_rate"], 1.0)

    def test_empty_df_returns_error(self):
        from models.scorecard import prediction_report
        report = prediction_report(pd.DataFrame())
        self.assertIn("error", report)

    def test_breakdowns_present(self):
        from models.scorecard import prediction_report
        df = self._make_df()
        report = prediction_report(df)
        self.assertIn("by_prediction_bucket", report)
        self.assertIn("by_model_type", report)
        self.assertIn("by_target_type", report)


# ── Trade report ───────────────────────────────────────────────────────────────

class TestTradeReport(unittest.TestCase):

    def _make_trade_df(self, n=30):
        np.random.seed(1)
        rets = np.random.normal(0.005, 0.02, n)
        return pd.DataFrame({
            "net_return_after_slippage": rets,
            "gross_return": rets + 0.001,
            "status": ["closed"] * n,
            "sector": np.random.choice(["Technology", "Energy", "Finance"], n),
            "side": np.random.choice(["long", "short"], n),
            "exit_reason": np.random.choice(["stop_loss", "target", "time"], n),
            "regime_at_entry": np.random.choice(["bull", "bear", "neutral"], n),
            "model_type": ["xgb"] * n,
            "target_type": ["vol_scaled"] * n,
            "max_favorable_excursion": np.random.uniform(0.0, 0.1, n),
            "max_drawdown_during_trade": np.random.uniform(0.0, 0.05, n),
        })

    def test_report_has_required_keys(self):
        from models.scorecard import trade_report
        df = self._make_trade_df()
        report = trade_report(df)
        for key in ("hit_rate", "sharpe", "profit_factor",
                    "total_trades", "avg_mfe", "avg_mdd"):
            self.assertIn(key, report)

    def test_hit_rate_positive_rets(self):
        from models.scorecard import trade_report
        df = self._make_trade_df()
        report = trade_report(df)
        n_wins = int((df["net_return_after_slippage"] > 0).sum())
        expected = n_wins / len(df)
        self.assertAlmostEqual(report["hit_rate"], expected, places=2)

    def test_empty_closed_returns_error(self):
        from models.scorecard import trade_report
        report = trade_report(pd.DataFrame({"status": ["open"] * 5, "net_return_after_slippage": [0.01]*5}))
        self.assertIn("error", report)

    def test_breakdowns_by_sector(self):
        from models.scorecard import trade_report
        df = self._make_trade_df()
        report = trade_report(df)
        self.assertIn("by_sector", report)
        # Each unique sector should appear as a key
        for sector in df["sector"].unique():
            self.assertIn(sector, report["by_sector"])


# ── Migrations integration ─────────────────────────────────────────────────────

class TestMigrations(unittest.TestCase):

    def test_run_migrations_with_inline_conn(self):
        """Migrations should be idempotent and run without error on a fresh db."""
        from data.migrations import run_migrations

        conn = _make_conn(FULL_DDL)
        try:
            attempted = run_migrations(conn)
            self.assertIsInstance(attempted, list)
            # Migration 001: prediction_history cols should now exist
            cols = {row[1] for row in conn.execute("PRAGMA table_info(prediction_history)")}
            self.assertIn("target_type", cols)
            self.assertIn("prediction_z", cols)
            self.assertIn("prediction_bucket", cols)
        finally:
            conn.close()

    def test_migrations_idempotent(self):
        """Calling run_migrations twice should not raise."""
        from data.migrations import run_migrations

        conn = _make_conn(FULL_DDL)
        try:
            run_migrations(conn)
            run_migrations(conn)  # second call must not throw
        finally:
            conn.close()

    def test_trade_scorecard_table_created(self):
        """Migration 002 should create trade_scorecard."""
        from data.migrations import run_migrations

        # Start with only prediction_history
        conn = _make_conn(PREDICTION_HISTORY_DDL)
        try:
            run_migrations(conn)
            tables = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
            self.assertIn("trade_scorecard", tables)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
