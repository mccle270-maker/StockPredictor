"""Caching utilities backed by the shared project database."""

from __future__ import annotations

import json
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from data.db import connect, initialize_schema


def _last_completed_session_date():
    """Latest date whose US regular session has finished (16:15 ET, small buffer)."""
    now_et = datetime.now(ZoneInfo("America/New_York"))
    if now_et.time() >= time(16, 15):
        return now_et.date()
    return now_et.date() - timedelta(days=1)


def store_price_history(ticker: str, history: pd.DataFrame) -> int:
    initialize_schema()
    if history is None or history.empty:
        return 0

    rows = []
    frame = history.copy()
    frame.index = pd.to_datetime(frame.index).tz_localize(None)
    # Some sources (e.g. yfinance) return today's still-forming bar during market
    # hours. Storing it as a "close" would feed a partial day to the models, so keep
    # only completed sessions. INSERT OR REPLACE picks up the real close on the next
    # refresh after the bell.
    frame = frame[frame.index.date <= _last_completed_session_date()]
    for idx, row in frame.iterrows():
        rows.append(
            (
                ticker.upper(),
                idx.date().isoformat(),
                _to_float(row.get("Open")),
                _to_float(row.get("High")),
                _to_float(row.get("Low")),
                _to_float(row.get("Close")),
                _to_float(row.get("Volume")),
            )
        )

    with connect() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO cached_prices
            (ticker, trade_date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def load_price_history(ticker: str) -> pd.DataFrame:
    initialize_schema()
    with connect() as conn:
        frame = pd.read_sql_query(
            """
            SELECT trade_date, open, high, low, close, volume
            FROM cached_prices
            WHERE ticker = ?
            ORDER BY trade_date
            """,
            conn,
            params=[ticker.upper()],
            parse_dates=["trade_date"],
        )
    if frame.empty:
        return frame
    frame = frame.rename(
        columns={
            "trade_date": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    ).set_index("Date")
    return frame


def store_fundamentals(ticker: str, payload: dict[str, Any], as_of_date: str, earnings_date: str | None = None) -> None:
    initialize_schema()
    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO cached_fundamentals
            (ticker, as_of_date, earnings_date, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (ticker.upper(), as_of_date, earnings_date, json.dumps(payload, default=str)),
        )


def store_historical_fundamentals(ticker: str, rows: list[dict[str, Any]]) -> int:
    initialize_schema()
    if not rows:
        return 0
    values = []
    for row in rows:
        effective_date = row.get("effective_date") or row.get("date") or row.get("period")
        if not effective_date:
            continue
        values.append(
            (
                ticker.upper(),
                str(effective_date),
                json.dumps(row, default=str),
            )
        )
    if not values:
        return 0
    with connect() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO historical_fundamentals
            (ticker, effective_date, payload_json)
            VALUES (?, ?, ?)
            """,
            values,
        )
    return len(values)


def load_historical_fundamentals(ticker: str) -> pd.DataFrame:
    initialize_schema()
    with connect() as conn:
        frame = pd.read_sql_query(
            """
            SELECT effective_date, payload_json
            FROM historical_fundamentals
            WHERE ticker = ?
            ORDER BY effective_date
            """,
            conn,
            params=[ticker.upper()],
            parse_dates=["effective_date"],
        )
    if frame.empty:
        return frame
    payload = frame["payload_json"].apply(json.loads)
    expanded = pd.json_normalize(payload)
    expanded.index = pd.to_datetime(frame["effective_date"])
    if "effective_date" in expanded.columns:
        expanded = expanded.drop(columns=["effective_date"])
    return expanded


def store_macro_history(frame: pd.DataFrame) -> int:
    initialize_schema()
    if frame is None or frame.empty:
        return 0

    macro = frame.copy()
    macro.index = pd.to_datetime(macro.index).tz_localize(None)
    rows = []
    for idx, row in macro.iterrows():
        payload = {column: _to_float(value) for column, value in row.items()}
        rows.append((idx.date().isoformat(), json.dumps(payload, default=str)))

    with connect() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO macro_history
            (snapshot_date, payload_json)
            VALUES (?, ?)
            """,
            rows,
        )
    return len(rows)


def load_macro_history() -> pd.DataFrame:
    initialize_schema()
    with connect() as conn:
        frame = pd.read_sql_query(
            """
            SELECT snapshot_date, payload_json
            FROM macro_history
            ORDER BY snapshot_date
            """,
            conn,
            parse_dates=["snapshot_date"],
        )
    if frame.empty:
        return pd.DataFrame()
    payload = frame["payload_json"].apply(json.loads)
    expanded = pd.json_normalize(payload)
    expanded.index = pd.to_datetime(frame["snapshot_date"])
    return expanded


def load_latest_fundamentals(ticker: str) -> dict[str, Any]:
    initialize_schema()
    with connect() as conn:
        row = conn.execute(
            """
            SELECT payload_json
            FROM cached_fundamentals
            WHERE ticker = ?
            ORDER BY as_of_date DESC
            LIMIT 1
            """,
            (ticker.upper(),),
        ).fetchone()
    return json.loads(row["payload_json"]) if row else {}


def store_strategy_scorecard(
    ticker: str,
    as_of_timestamp: str,
    portfolio_mode: str,
    recommended_structure: str,
    strategy_bucket: str,
    rationale: str,
    recent_hit_rate: float | None,
    recent_avg_return: float | None,
    payload: dict[str, Any],
) -> None:
    initialize_schema()
    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO strategy_scorecards
            (ticker, as_of_timestamp, portfolio_mode, recommended_structure, strategy_bucket,
             rationale, recent_hit_rate, recent_avg_return, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker.upper(),
                as_of_timestamp,
                portfolio_mode,
                recommended_structure,
                strategy_bucket,
                rationale,
                recent_hit_rate,
                recent_avg_return,
                json.dumps(payload, default=str),
            ),
        )


def load_latest_strategy_scorecard(ticker: str, portfolio_mode: str | None = None) -> dict[str, Any]:
    initialize_schema()
    query = """
        SELECT *
        FROM strategy_scorecards
        WHERE ticker = ?
    """
    params: list[Any] = [ticker.upper()]
    if portfolio_mode:
        query += " AND portfolio_mode = ?"
        params.append(portfolio_mode)
    query += " ORDER BY as_of_timestamp DESC LIMIT 1"
    with connect() as conn:
        row = conn.execute(query, params).fetchone()
    if not row:
        return {}
    payload = dict(row)
    payload["payload"] = json.loads(payload["payload_json"]) if payload.get("payload_json") else {}
    return payload


def store_scored_headlines(ticker: str, rows: list[dict[str, Any]]) -> int:
    initialize_schema()
    if not rows:
        return 0
    # Migrate: add is_major column if it doesn't exist yet
    with connect() as conn:
        try:
            conn.execute("ALTER TABLE scored_headlines ADD COLUMN is_major INTEGER NOT NULL DEFAULT 0")
        except Exception:
            pass
    values = []
    for row in rows:
        values.append(
            (
                ticker.upper(),
                row.get("published_at") or "",
                row.get("headline") or "",
                row.get("source"),
                row.get("url"),
                _to_float(row.get("sentiment")),
                int(row.get("risk_score", 5)),
                row.get("direction", "neutral"),
                int(bool(row.get("is_major", False))),
                json.dumps(row, default=str),
            )
        )
    with connect() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO scored_headlines
            (ticker, published_at, headline, source, url, sentiment_score, risk_score, direction, is_major, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )
    return len(values)


def load_scored_headlines(ticker: str, limit: int = 50) -> pd.DataFrame:
    initialize_schema()
    with connect() as conn:
        return pd.read_sql_query(
            """
            SELECT published_at, headline, source, url, sentiment_score, risk_score, direction,
                   COALESCE(is_major, 0) as is_major, payload_json
            FROM scored_headlines
            WHERE ticker = ?
            ORDER BY published_at DESC
            LIMIT ?
            """,
            conn,
            params=[ticker.upper(), limit],
        )


def store_feature_snapshot(ticker: str, as_of_timestamp: str, feature_row: dict[str, Any], metadata: dict[str, Any] | None = None) -> None:
    initialize_schema()
    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO feature_snapshots
            (ticker, as_of_timestamp, feature_json, metadata_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                ticker.upper(),
                as_of_timestamp,
                json.dumps(feature_row, default=str),
                json.dumps(metadata or {}, default=str),
            ),
        )


def load_latest_feature_snapshot(ticker: str) -> dict[str, Any]:
    initialize_schema()
    with connect() as conn:
        row = conn.execute(
            """
            SELECT feature_json
            FROM feature_snapshots
            WHERE ticker = ?
            ORDER BY as_of_timestamp DESC
            LIMIT 1
            """,
            (ticker.upper(),),
        ).fetchone()
    return json.loads(row["feature_json"]) if row else {}


def store_data_quality_snapshot(
    ticker: str,
    as_of_timestamp: str,
    stage: str,
    metrics: dict[str, Any],
    source_summary: dict[str, Any] | None = None,
    completeness_score: float | None = None,
) -> None:
    initialize_schema()
    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO data_quality_snapshots
            (ticker, as_of_timestamp, stage, completeness_score, source_summary_json, metrics_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                ticker.upper(),
                as_of_timestamp,
                stage,
                completeness_score,
                json.dumps(source_summary or {}, default=str),
                json.dumps(metrics, default=str),
            ),
        )


def load_latest_data_quality_snapshot(ticker: str, stage: str | None = None) -> dict[str, Any]:
    initialize_schema()
    query = """
        SELECT as_of_timestamp, stage, completeness_score, source_summary_json, metrics_json
        FROM data_quality_snapshots
        WHERE ticker = ?
    """
    params: list[Any] = [ticker.upper()]
    if stage:
        query += " AND stage = ?"
        params.append(stage)
    query += " ORDER BY as_of_timestamp DESC LIMIT 1"

    with connect() as conn:
        row = conn.execute(query, params).fetchone()
    if not row:
        return {}
    return {
        "as_of_timestamp": row["as_of_timestamp"],
        "stage": row["stage"],
        "completeness_score": row["completeness_score"],
        "source_summary": json.loads(row["source_summary_json"] or "{}"),
        "metrics": json.loads(row["metrics_json"] or "{}"),
    }


def _to_float(value: Any) -> float | None:
    try:
        return None if value is None or pd.isna(value) else float(value)
    except Exception:
        return None
