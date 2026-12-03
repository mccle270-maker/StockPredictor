"""Single-leg options for the auto-trader: ~30-day at-the-money calls on Buy
signals, puts on Short signals.

Risk controls (all in OptionsConfig, config.py)
------------------------------------------------
Defined risk by construction: we only ever BUY options, so the most a trade can
lose is the premium paid. On top of that:

  * Per-trade budget       — premium per new position is capped (default $1,000).
  * Total options budget   — all open option premium ≤ a % of account equity.
  * Max contracts          — hard cap per order.
  * One per underlying     — never stack a second option on the same stock.
  * Liquidity              — skip contracts with wide bid/ask or low open interest.
  * Earnings blackout      — no new options within N days of earnings (IV crush / gap).
  * Exits every cycle      — take-profit, stop-loss, signal flip, and time stop
                             (close at ≤ N days to expiry to avoid fast decay and
                             assignment/exercise handling).
  * Marketable limits      — orders are limit orders at the ask (buy) / bid (sell),
                             never naked market orders, so a bad quote can't fill
                             far from the screen.

Everything respects dry_run: nothing is sent to Alpaca unless dry_run is False.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from config import SETTINGS
from trader.log import log_trade

_log = logging.getLogger(__name__)

# OCC option symbol: ROOT + YYMMDD + C/P + strike*1000 (8 digits), e.g. T261231C00023000
_OCC_RE = re.compile(r"^([A-Z.]{1,6})(\d{6})([CP])(\d{8})$")


# ── Symbol helpers ─────────────────────────────────────────────────────────────

def parse_occ_symbol(symbol: str) -> dict[str, Any] | None:
    """Split an OCC option symbol into its parts. Returns None for stock symbols."""
    m = _OCC_RE.match(str(symbol).upper())
    if not m:
        return None
    root, ymd, right, strike = m.groups()
    return {
        "underlying": root,
        "expiration": datetime.strptime(ymd, "%y%m%d").date(),
        "right": "call" if right == "C" else "put",
        "strike": int(strike) / 1000.0,
    }


def is_option_symbol(symbol: str) -> bool:
    return parse_occ_symbol(symbol) is not None


# ── Data clients ───────────────────────────────────────────────────────────────

def _option_data_client():
    from alpaca.data.historical import OptionHistoricalDataClient
    from auto_paper_trade import get_alpaca_credentials

    key, secret = get_alpaca_credentials()
    return OptionHistoricalDataClient(key, secret)


def get_option_quote(symbol: str, data_client=None) -> tuple[float, float]:
    """Latest (bid, ask) for an option contract; (0, 0) if unavailable."""
    from alpaca.data.requests import OptionLatestQuoteRequest

    try:
        data_client = data_client or _option_data_client()
        resp = data_client.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=[symbol]))
        q = resp.get(symbol) if hasattr(resp, "get") else None
        if q is None:
            return 0.0, 0.0
        return float(q.bid_price or 0.0), float(q.ask_price or 0.0)
    except Exception as exc:
        _log.debug("[options] quote failed for %s: %s", symbol, exc)
        return 0.0, 0.0


def _days_to_earnings(ticker: str) -> int | None:
    """Days until the next earnings date, or None if unknown."""
    try:
        import yfinance as yf

        cal = yf.Ticker(ticker).calendar
        dates = None
        if isinstance(cal, dict):
            dates = cal.get("Earnings Date")
        elif cal is not None and hasattr(cal, "index") and "Earnings Date" in cal.index:
            dates = list(cal.loc["Earnings Date"])
        if not dates:
            return None
        if not isinstance(dates, (list, tuple)):
            dates = [dates]
        today = date.today()
        upcoming = []
        for d in dates:
            d = d.date() if hasattr(d, "date") and callable(d.date) else d
            if isinstance(d, date) and d >= today:
                upcoming.append((d - today).days)
        return min(upcoming) if upcoming else None
    except Exception:
        return None


# ── Contract selection ─────────────────────────────────────────────────────────

@dataclass(slots=True)
class OptionPick:
    symbol: str
    underlying: str
    right: str
    strike: float
    expiration: date
    dte: int
    bid: float
    ask: float
    open_interest: int

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread_pct(self) -> float:
        return (self.ask - self.bid) / self.mid if self.mid > 0 else 1.0


def find_atm_options(
    trading_client: Any,
    underlying: str,
    right: str,
    spot: float,
    *,
    target_dte: int,
    min_dte: int,
    max_dte: int,
    data_client=None,
    max_expiries: int = 4,
) -> list[OptionPick]:
    """At-the-money contracts, one per expiry, ordered by closeness to target_dte.

    Returning several lets the caller fall back from a thin weekly (often the
    closest to 30 days) to a liquid monthly a week or two further out.
    """
    from alpaca.trading.enums import AssetStatus, ContractType
    from alpaca.trading.requests import GetOptionContractsRequest

    if spot <= 0:
        return []
    today = date.today()
    req = GetOptionContractsRequest(
        underlying_symbols=[underlying],
        status=AssetStatus.ACTIVE,
        type=ContractType.CALL if right == "call" else ContractType.PUT,
        expiration_date_gte=today + timedelta(days=min_dte),
        expiration_date_lte=today + timedelta(days=max_dte),
        strike_price_gte=str(round(spot * 0.85, 2)),
        strike_price_lte=str(round(spot * 1.15, 2)),
        limit=1000,
    )
    resp = trading_client.get_option_contracts(req)
    contracts = [c for c in (getattr(resp, "option_contracts", None) or []) if c.tradable]
    if not contracts:
        return []

    def _exp(c) -> date:
        e = c.expiration_date
        return e if isinstance(e, date) else datetime.strptime(str(e), "%Y-%m-%d").date()

    expiries = sorted({_exp(c) for c in contracts}, key=lambda e: abs((e - today).days - target_dte))
    picks: list[OptionPick] = []
    for exp in expiries[:max_expiries]:
        c = min((c for c in contracts if _exp(c) == exp), key=lambda c: abs(float(c.strike_price) - spot))
        bid, ask = get_option_quote(c.symbol, data_client)
        picks.append(OptionPick(
            symbol=c.symbol, underlying=underlying, right=right,
            strike=float(c.strike_price), expiration=exp, dte=(exp - today).days,
            bid=bid, ask=ask, open_interest=int(float(c.open_interest or 0)),
        ))
    return picks


# ── Orders ─────────────────────────────────────────────────────────────────────

def _limit_order(client: Any, symbol: str, side: str, qty: int, limit_price: float):
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest

    req = LimitOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
        time_in_force=TimeInForce.DAY,  # options must be DAY
        limit_price=round(limit_price, 2),
    )
    return client.submit_order(req)


def _open_option_orders(client: Any) -> dict[str, str]:
    """Open (unfilled) option orders: {underlying: order symbol}."""
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest

    out: dict[str, str] = {}
    try:
        for o in client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)):
            parts = parse_occ_symbol(o.symbol)
            if parts:
                out[parts["underlying"]] = o.symbol
    except Exception as exc:
        _log.debug("[options] could not list open orders: %s", exc)
    return out


# ── The per-cycle step ─────────────────────────────────────────────────────────

def run_options_cycle(
    client: Any,
    rec_map: dict[str, dict[str, Any]],
    option_positions: list[dict[str, Any]],
    *,
    mode: str,
    dry_run: bool = True,
    opens_blocked: bool = False,
    within_trading_window: bool = True,
    per_trade_budget: float | None = None,
) -> list[dict[str, Any]]:
    """Manage existing option positions, then open new ones from model signals.

    rec_map          : {TICKER: portfolio recommendation row} from this cycle's pipeline.
    option_positions : open positions whose symbol is an OCC option symbol.
    """
    cfg = SETTINGS.options
    events: list[dict[str, Any]] = []
    if client is None:
        return events

    data_client = None
    try:
        data_client = _option_data_client()
    except Exception as exc:
        _log.warning("[options] no option data client: %s", exc)
        return events

    today = date.today()
    held_underlyings: set[str] = set()
    open_premium = 0.0

    # ── 1. Exits ──────────────────────────────────────────────────────────────
    for pos in option_positions:
        parts = parse_occ_symbol(pos["ticker"])
        if not parts:
            continue
        sym = pos["ticker"]
        und = parts["underlying"]
        held_underlyings.add(und)
        qty = int(abs(float(pos.get("qty") or 0)))
        cost = float(pos.get("avg_entry_price") or 0.0) * qty * 100
        mkt_value = abs(float(pos.get("market_value") or 0.0))
        open_premium += mkt_value
        pnl_pct = (float(pos.get("unrealized_pl") or 0.0) / cost) if cost > 0 else 0.0
        dte = (parts["expiration"] - today).days

        rec = rec_map.get(und)
        signal = str(rec.get("action") or "Hold") if rec else None
        wanted = "Buy" if parts["right"] == "call" else "Short"

        reason = None
        if dte <= cfg.close_at_dte:
            reason = f"time stop: {dte} days to expiry ≤ {cfg.close_at_dte}"
        elif pnl_pct <= -cfg.stop_loss_pct:
            reason = f"stop-loss {pnl_pct:.0%} ≤ −{cfg.stop_loss_pct:.0%}"
        elif pnl_pct >= cfg.take_profit_pct:
            reason = f"take-profit {pnl_pct:.0%} ≥ +{cfg.take_profit_pct:.0%}"
        elif signal is not None and signal != wanted:
            reason = f"model signal on {und} is now {signal}"

        if not reason or qty < 1:
            continue
        if not within_trading_window:
            _log.info("[options] would close %s (%s) but market is closed", sym, reason)
            continue

        bid, ask = get_option_quote(sym, data_client)
        status, order_id = "dry_run_option_close", None
        if not dry_run:
            if bid <= 0:
                status = "skipped_no_bid"
            else:
                try:
                    order = _limit_order(client, sym, "sell", qty, bid)
                    status, order_id = "submitted", str(order.id)
                except Exception as exc:
                    status = f"error: {exc}"
        _log.info("[options] close %s x%d @ %.2f — %s | %s", sym, qty, bid, reason, status)
        payload = {"symbol": sym, "qty": qty, "bid": bid, "ask": ask, "pnl_pct": pnl_pct,
                   "dte": dte, "reason": reason, "status": status, "broker_order_id": order_id}
        log_trade(und, "Close_Option", quantity=qty, price=bid, portfolio_mode=mode,
                  broker_order_id=order_id, notes=f"{sym} {reason} | {status}", payload=payload)
        events.append(payload)

    # ── 2. Opens ──────────────────────────────────────────────────────────────
    if opens_blocked or not within_trading_window:
        return events

    try:
        equity = float(client.get_account().equity)
    except Exception:
        equity = 0.0
    budget_left = cfg.max_total_premium_pct * equity - open_premium
    pending = _open_option_orders(client)

    for ticker, rec in rec_map.items():
        action = str(rec.get("action") or "Hold")
        if action not in ("Buy", "Short"):
            continue
        right = "call" if action == "Buy" else "put"
        if right == "put" and not cfg.trade_puts:
            continue
        if ticker in held_underlyings or ticker in pending:
            continue

        def _skip(why: str) -> None:
            _log.info("[options] skip %s %s: %s", right, ticker, why)
            log_trade(ticker, f"Skipped_{right.title()}", quantity=0, price=0.0,
                      confidence_score=float(rec.get("confidence_score") or 0.0),
                      portfolio_mode=mode, notes=f"options_skip: {why}",
                      payload={"ticker": ticker, "right": right, "skip_reason": why})

        if budget_left < 50:
            _skip(f"options budget used (${open_premium:,.0f} open of "
                  f"{cfg.max_total_premium_pct:.0%} × ${equity:,.0f})")
            break

        dte_earn = _days_to_earnings(ticker)
        if dte_earn is not None and dte_earn <= cfg.earnings_blackout_days:
            _skip(f"earnings in {dte_earn} days")
            continue

        spot = float(rec.get("last_close") or 0.0)
        try:
            candidates = find_atm_options(client, ticker, right, spot, target_dte=cfg.target_dte,
                                          min_dte=cfg.min_dte, max_dte=cfg.max_dte, data_client=data_client)
        except Exception as exc:
            _skip(f"contract lookup failed: {exc}")
            continue
        if not candidates:
            _skip(f"no {cfg.min_dte}–{cfg.max_dte} day contracts")
            continue

        # First expiry (closest to target DTE) that passes the liquidity checks.
        pick, rejects = None, []
        for cand in candidates:
            if cand.bid <= 0 or cand.ask <= 0:
                rejects.append(f"{cand.symbol} no quote")
            elif cand.spread_pct > cfg.max_spread_pct:
                rejects.append(f"{cand.symbol} spread {cand.spread_pct:.0%}")
            elif cand.open_interest < cfg.min_open_interest:
                rejects.append(f"{cand.symbol} OI {cand.open_interest}")
            else:
                pick = cand
                break
        if pick is None:
            _skip("no liquid contract (" + "; ".join(rejects) + f"; need spread ≤ {cfg.max_spread_pct:.0%}, "
                  f"OI ≥ {cfg.min_open_interest})")
            continue

        cost_per_contract = pick.ask * 100
        allowed = min(per_trade_budget or cfg.per_trade_budget, budget_left)
        qty = min(cfg.max_contracts, int(math.floor(allowed / cost_per_contract)))
        if qty < 1:
            _skip(f"one contract costs ${cost_per_contract:,.0f} > budget ${allowed:,.0f}")
            continue

        status, order_id = "dry_run_option_open", None
        if not dry_run:
            try:
                order = _limit_order(client, pick.symbol, "buy", qty, pick.ask)
                status, order_id = "submitted", str(order.id)
            except Exception as exc:
                status = f"error: {exc}"

        total = qty * cost_per_contract
        if status in ("submitted", "dry_run_option_open"):
            budget_left -= total
            held_underlyings.add(ticker)
        payload = {
            "symbol": pick.symbol, "underlying": ticker, "right": right, "strike": pick.strike,
            "expiration": str(pick.expiration), "dte": pick.dte, "qty": qty,
            "bid": pick.bid, "ask": pick.ask, "spread_pct": round(pick.spread_pct, 4),
            "open_interest": pick.open_interest, "premium": total, "status": status,
            "broker_order_id": order_id,
        }
        _log.info("[options] BUY %s x%d @ %.2f ($%.0f) — %s %s signal | %s",
                  pick.symbol, qty, pick.ask, total, ticker, action, status)
        log_trade(ticker, f"Buy_{right.title()}", quantity=qty, price=pick.ask,
                  confidence_score=float(rec.get("confidence_score") or 0.0), portfolio_mode=mode,
                  broker_order_id=order_id,
                  notes=f"{pick.symbol} {pick.dte}d ${pick.strike:g} {right} ×{qty} | {status}",
                  payload=payload)
        events.append(payload)

    return events
