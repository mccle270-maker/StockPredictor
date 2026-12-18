"""SQLite storage for alert rules, settings and the sent-alert log (dedupe)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from data.db import connect, initialize_schema

ALERT_SCHEMA = """
CREATE TABLE IF NOT EXISTS alert_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    kind TEXT NOT NULL,            -- price_above | price_below | ma_cross
    value REAL,                    -- price level, or MA window (20/50/200)
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    triggered_at TEXT,
    note TEXT
);
CREATE TABLE IF NOT EXISTS alert_log (
    alert_key TEXT PRIMARY KEY,    -- dedupe key: the same event never emails twice
    sent_at TEXT NOT NULL,
    category TEXT NOT NULL,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    delivered INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS alert_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

DEFAULT_SETTINGS: dict[str, Any] = {
    "price_rules": True,
    "model_changes": True,
    "portfolio_trades": True,
    "daily_summary": True,
    "refresh_after_close": True,   # run the pipeline after the close before the summary
    "summary_after_hour_et": 16.25,  # 4:15 PM ET
}

MA_WINDOWS = (20, 50, 200)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_alert_schema() -> None:
    initialize_schema()
    with connect() as conn:
        conn.executescript(ALERT_SCHEMA)


# ── Settings ──────────────────────────────────────────────────────────────────

def get_settings() -> dict[str, Any]:
    init_alert_schema()
    settings = dict(DEFAULT_SETTINGS)
    with connect() as conn:
        for row in conn.execute("SELECT key, value FROM alert_settings"):
            try:
                settings[row["key"]] = json.loads(row["value"])
            except ValueError:
                settings[row["key"]] = row["value"]
    return settings


def set_setting(key: str, value: Any) -> None:
    init_alert_schema()
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO alert_settings (key, value) VALUES (?, ?)",
            (key, json.dumps(value)),
        )


# ── Rules ─────────────────────────────────────────────────────────────────────

def add_rule(ticker: str, kind: str, value: float, note: str = "") -> int:
    if kind not in {"price_above", "price_below", "ma_cross"}:
        raise ValueError(f"Unknown rule kind: {kind}")
    if kind == "ma_cross" and int(value) not in MA_WINDOWS:
        raise ValueError(f"Moving-average window must be one of {MA_WINDOWS}")
    init_alert_schema()
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO alert_rules (ticker, kind, value, created_at, note) VALUES (?, ?, ?, ?, ?)",
            (ticker.upper().strip(), kind, float(value), _now(), note),
        )
        return int(cur.lastrowid)


def list_rules(active_only: bool = False) -> pd.DataFrame:
    init_alert_schema()
    sql = "SELECT * FROM alert_rules" + (" WHERE active = 1" if active_only else "") + " ORDER BY ticker, id"
    with connect() as conn:
        return pd.read_sql_query(sql, conn)


def set_rule_active(rule_id: int, active: bool) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE alert_rules SET active = ?, triggered_at = CASE WHEN ? = 1 THEN NULL ELSE triggered_at END WHERE id = ?",
            (int(active), int(active), int(rule_id)),
        )


def mark_rule_triggered(rule_id: int) -> None:
    with connect() as conn:
        conn.execute("UPDATE alert_rules SET active = 0, triggered_at = ? WHERE id = ?", (_now(), int(rule_id)))


def delete_rule(rule_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM alert_rules WHERE id = ?", (int(rule_id),))


# ── Log / dedupe ──────────────────────────────────────────────────────────────

def already_sent(alert_key: str) -> bool:
    init_alert_schema()
    with connect() as conn:
        return conn.execute("SELECT 1 FROM alert_log WHERE alert_key = ?", (alert_key,)).fetchone() is not None


def record_alert(alert_key: str, category: str, subject: str, body: str, delivered: bool) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO alert_log (alert_key, sent_at, category, subject, body, delivered) VALUES (?, ?, ?, ?, ?, ?)",
            (alert_key, _now(), category, subject, body, int(delivered)),
        )


def recent_alerts(limit: int = 50) -> pd.DataFrame:
    init_alert_schema()
    with connect() as conn:
        return pd.read_sql_query(
            "SELECT sent_at, category, subject, delivered FROM alert_log ORDER BY sent_at DESC LIMIT ?",
            conn,
            params=[limit],
        )
