"""Alert checks. Each returns a list of Alert events; the runner dedupes and emails them."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from alerts import store
from data.cache import load_price_history
from data.db import connect

_log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")


@dataclass
class Alert:
    key: str            # dedupe key
    category: str       # price | model | portfolio | trade | summary
    headline: str       # one line, used in the email subject / list
    detail: str = ""    # extra lines (plain text)
    rule_id: int | None = None
    one_shot: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


# ── Market clock ──────────────────────────────────────────────────────────────

def market_status() -> dict[str, Any]:
    """{'is_open': bool, 'is_trading_day': bool, 'now_et': datetime}. Uses Alpaca's clock/calendar
    (handles holidays and early closes) and falls back to a weekday 9:30-16:00 ET window."""
    now_et = datetime.now(ET)
    try:
        from trader.broker import get_broker_client

        client = get_broker_client(paper=True)
        if client is not None:
            from alpaca.trading.requests import GetCalendarRequest

            clock = client.get_clock()
            cal = client.get_calendar(GetCalendarRequest(start=now_et.date(), end=now_et.date()))
            return {"is_open": bool(clock.is_open), "is_trading_day": bool(cal), "now_et": now_et, "source": "alpaca"}
    except Exception as exc:
        _log.info("Alpaca clock unavailable (%s); using a simple weekday window.", exc)
    weekday = now_et.weekday() < 5
    minutes = now_et.hour * 60 + now_et.minute
    return {
        "is_open": weekday and 9 * 60 + 30 <= minutes < 16 * 60,
        "is_trading_day": weekday,
        "now_et": now_et,
        "source": "fallback",
    }


# ── Price & moving-average rules ──────────────────────────────────────────────

def live_prices(tickers: list[str]) -> dict[str, float]:
    import yfinance as yf

    out: dict[str, float] = {}
    for t in sorted(set(tickers)):
        try:
            price = float(yf.Ticker(t).fast_info.last_price)
            if price > 0:
                out[t] = price
        except Exception as exc:
            _log.warning("No live price for %s: %s", t, exc)
    return out


def check_price_rules(now_et: datetime) -> list[Alert]:
    rules = store.list_rules(active_only=True)
    if rules.empty:
        return []
    prices = live_prices(rules["ticker"].tolist())
    today = now_et.date().isoformat()
    alerts: list[Alert] = []
    for r in rules.itertuples():
        price = prices.get(r.ticker)
        if price is None:
            continue
        if r.kind == "price_above" and price >= r.value:
            alerts.append(Alert(
                key=f"rule:{r.id}", category="price", rule_id=int(r.id), one_shot=True,
                headline=f"{r.ticker} is above ${r.value:,.2f} (now ${price:,.2f})",
                detail=r.note or "",
            ))
        elif r.kind == "price_below" and price <= r.value:
            alerts.append(Alert(
                key=f"rule:{r.id}", category="price", rule_id=int(r.id), one_shot=True,
                headline=f"{r.ticker} is below ${r.value:,.2f} (now ${price:,.2f})",
                detail=r.note or "",
            ))
        elif r.kind == "ma_cross":
            window = int(r.value)
            hist = load_price_history(r.ticker)
            close = pd.to_numeric(hist.get("Close", pd.Series(dtype=float)), errors="coerce").dropna()
            if len(close) < window:
                continue
            sma = float(close.tail(window).mean())
            prev = float(close.iloc[-1])
            if prev < sma <= price:
                direction = "above"
            elif prev > sma >= price:
                direction = "below"
            else:
                continue
            # MA rules stay active; dedupe once per day per direction.
            alerts.append(Alert(
                key=f"rule:{r.id}:{today}:{direction}", category="price", rule_id=int(r.id),
                headline=f"{r.ticker} crossed {direction} its {window}-day average (${sma:,.2f}); now ${price:,.2f}",
                detail=r.note or "",
            ))
    return alerts


# ── Model call changes ────────────────────────────────────────────────────────

def check_model_changes(horizon_model: str = "xgb_h5") -> list[Alert]:
    with connect() as conn:
        df = pd.read_sql_query(
            """
            SELECT ticker, as_of_timestamp, predicted_direction, confidence_score, predicted_price_target, last_close
            FROM inference_results WHERE model_name = ? ORDER BY ticker, as_of_timestamp DESC
            """,
            conn,
            params=[horizon_model],
        )
    alerts: list[Alert] = []
    for ticker, rows in df.groupby("ticker", sort=True):
        if len(rows) < 2:
            continue
        latest, previous = rows.iloc[0], rows.iloc[1]
        if latest["predicted_direction"] == previous["predicted_direction"]:
            continue
        move = (float(latest["predicted_price_target"]) / float(latest["last_close"]) - 1) if latest["last_close"] else 0.0
        alerts.append(Alert(
            key=f"model:{ticker}:{latest['as_of_timestamp']}", category="model",
            headline=f"{ticker} model flipped {previous['predicted_direction']} → {latest['predicted_direction']} "
                     f"(5D target {move:+.1%}, confidence {float(latest['confidence_score']):.0%})",
        ))
    return alerts


# ── Portfolio & paper trades ──────────────────────────────────────────────────

def _positions(frame: pd.DataFrame) -> dict[str, tuple[str, float]]:
    live = frame[frame["target_weight"].abs() > 0]
    return {r.ticker: (r.action, float(r.target_weight)) for r in live.itertuples()}


def check_portfolio_changes() -> list[Alert]:
    with connect() as conn:
        df = pd.read_sql_query(
            "SELECT ticker, as_of_timestamp, portfolio_mode, action, target_weight FROM portfolio_recommendations",
            conn,
        )
    alerts: list[Alert] = []
    for mode, rows in df.groupby("portfolio_mode"):
        runs = sorted(rows["as_of_timestamp"].unique(), reverse=True)
        if len(runs) < 2:
            continue
        new = _positions(rows[rows["as_of_timestamp"] == runs[0]])
        old = _positions(rows[rows["as_of_timestamp"] == runs[1]])
        if new == old:
            continue
        lines = []
        for t in sorted(set(new) | set(old)):
            if t not in old:
                lines.append(f"NEW  {new[t][0]} {t} at {new[t][1]:.0%}")
            elif t not in new:
                lines.append(f"EXIT {old[t][0]} {t} (was {old[t][1]:.0%})")
            elif new[t][0] != old[t][0] or abs(new[t][1] - old[t][1]) >= 0.05:
                lines.append(f"CHG  {t}: {old[t][0]} {old[t][1]:.0%} → {new[t][0]} {new[t][1]:.0%}")
        if lines:
            alerts.append(Alert(
                key=f"portfolio:{mode}:{runs[0]}", category="portfolio",
                headline=f"{mode} portfolio changed: {len(new)} position(s)",
                detail="\n".join(lines),
            ))
    return alerts


def check_trades(limit: int = 200) -> list[Alert]:
    from trader.log import get_trade_history

    trades = get_trade_history(limit=limit)
    alerts: list[Alert] = []
    for r in trades.itertuples():
        qty = float(r.quantity or 0)
        price = float(r.price or 0)
        dry = "dry_run" in str(r.notes or "")
        alerts.append(Alert(
            key=f"trade:{r.logged_at}:{r.ticker}:{r.action}", category="trade",
            headline=("Dry-run trade (not sent to Alpaca)" if dry else "Paper trade")
                     + f": {r.action} {qty:g} {r.ticker}" + (f" @ ${price:,.2f}" if price else "")
                     + (f" ({r.portfolio_mode})" if r.portfolio_mode else ""),
            detail=str(r.notes or ""),
        ))
    return alerts


# ── Daily summary ─────────────────────────────────────────────────────────────

def build_daily_summary(now_et: datetime) -> Alert:
    from ui.insights import load_market_overview
    from portfolio.engine import load_latest_portfolio_recommendations

    ov = load_market_overview()
    lines: list[str] = []
    if not ov.empty:
        as_of = ov["as_of"].max()
        up = int((ov["chg_1d"] > 0).sum())
        lines.append(f"Prices as of the {as_of} close. {up} up / {len(ov) - up} down. Median move {ov['chg_1d'].median():+.2%}.")
        top = ov.sort_values("chg_1d", ascending=False)
        lines.append("Top movers: " + ", ".join(f"{r.ticker} {r.chg_1d:+.1%}" for r in top.head(3).itertuples()))
        lines.append("Bottom movers: " + ", ".join(f"{r.ticker} {r.chg_1d:+.1%}" for r in top.tail(3).iloc[::-1].itertuples()))
        calls = ov.dropna(subset=["model_move_5d"]).sort_values("model_move_5d")
        if not calls.empty:
            lines.append("Strongest model calls (5D): "
                         + ", ".join(f"{r.ticker} {r.model_move_5d:+.1%}" for r in calls.tail(3).iloc[::-1].itertuples())
                         + " | " + ", ".join(f"{r.ticker} {r.model_move_5d:+.1%}" for r in calls.head(3).itertuples()))
    recs = load_latest_portfolio_recommendations(limit=500)
    if not recs.empty:
        for mode, rows in recs.groupby("portfolio_mode"):
            pos = _positions(rows)
            when = pd.to_datetime(rows["as_of_timestamp"].max()).strftime("%b %d")
            text = ", ".join(f"{a} {t} {w:.0%}" for t, (a, w) in sorted(pos.items())) or "no positions (cash)"
            lines.append(f"{mode} portfolio ({when}): {text}")
    return Alert(
        key=f"daily:{now_et.date().isoformat()}", category="summary",
        headline=f"Daily summary for {now_et:%a %b %d}",
        detail="\n".join(lines) or "No data.",
    )
