"""Pre-submission execution safeguards.

evaluate_order() is the single entry point — call it for every new order
before submission.  Returns an ExecutionDecision describing whether the
trade is approved, what order type / limit price to use, and the full
context needed for the execution log.

Checks performed (in order):
  1. Market day   — weekdays only
  2. Market hours — 09:30–16:00 ET
  3. Avoid first N minutes after open
  4. Avoid last N minutes before close
  5. Bid-ask spread ≤ max_spread_pct
  6. Dollar volume ≥ min_dollar_volume_k × 1 000
  7. Limit-price slippage ≤ max_slippage_pct  (when use_limit_orders=True)

All seven checks must pass before a trade is approved.  The first failing
check sets skip_reason and short-circuits the remainder.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

_log = logging.getLogger(__name__)

# Names trading at least this much per day (20-day avg) have real spreads of a few
# bps; a wide IEX-only quote for them is treated as a data artifact.
_LIQUID_DOLLAR_VOLUME = 50_000_000.0

_ET = ZoneInfo("America/New_York")
_MARKET_OPEN  = dtime(9, 30)
_MARKET_CLOSE = dtime(16, 0)


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class MarketQuote:
    """Live or estimated bid/ask snapshot for one ticker."""
    ticker: str
    bid: float
    ask: float
    last: float
    dollar_volume: float    # 20-day avg daily dollar volume (USD)
    source: str = "estimated"  # "live" | "estimated"

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2.0
        return self.last

    @property
    def spread_pct(self) -> float:
        mid = self.mid
        if mid <= 0:
            return 0.0
        return (self.ask - self.bid) / mid


@dataclass
class ExecutionDecision:
    """Result of all pre-submission checks for one order."""
    ticker: str
    action: str                  # "Buy" | "Short" | "Close"
    approved: bool
    skip_reason: str | None      # None when approved=True
    order_type: str              # "market" | "limit"
    limit_price: float | None
    intended_qty: int | None
    intended_notional: float | None
    spread_pct: float
    dollar_volume: float
    signal: str                  # human-readable description, e.g. "Buy @ 72%"
    quote: MarketQuote | None = field(default=None, repr=False)

    def as_log_dict(self) -> dict[str, Any]:
        return {
            "ticker":            self.ticker,
            "action":            self.action,
            "approved":          self.approved,
            "skip_reason":       self.skip_reason,
            "order_type":        self.order_type,
            "limit_price":       round(self.limit_price, 4) if self.limit_price else None,
            "intended_qty":      self.intended_qty,
            "intended_notional": round(self.intended_notional, 2) if self.intended_notional else None,
            "spread_bps":        round(self.spread_pct * 10_000, 1),
            "dollar_volume_k":   round(self.dollar_volume / 1_000, 0),
            "signal":            self.signal,
        }


# ── Time-window check ──────────────────────────────────────────────────────────

def is_within_trading_window(
    avoid_open_minutes: int = 15,
    avoid_close_minutes: int = 10,
) -> tuple[bool, str | None]:
    """Return (approved, skip_reason).  skip_reason is None when approved=True."""
    now = datetime.now(_ET)

    # Check weekday (0=Mon … 4=Fri; 5=Sat, 6=Sun)
    if now.weekday() >= 5:
        return False, f"market closed ({now.strftime('%A')})"

    t = now.time()

    if t < _MARKET_OPEN:
        return False, f"pre-market ({now.strftime('%H:%M')} ET)"
    if t >= _MARKET_CLOSE:
        return False, f"after-hours ({now.strftime('%H:%M')} ET)"

    mins_since_open  = (t.hour * 60 + t.minute) - (9 * 60 + 30)
    mins_until_close = (16 * 60) - (t.hour * 60 + t.minute)

    if mins_since_open < avoid_open_minutes:
        wait = avoid_open_minutes - mins_since_open
        return False, (
            f"within first {avoid_open_minutes}min of open "
            f"(wait {wait}min, open buffer={avoid_open_minutes}min)"
        )
    if mins_until_close <= avoid_close_minutes:
        return False, (
            f"within last {avoid_close_minutes}min of close "
            f"({mins_until_close}min remaining)"
        )

    return True, None


# ── Quote fetching ─────────────────────────────────────────────────────────────

def fetch_market_quote(
    trading_client: Any,
    ticker: str,
    recommendation: dict[str, Any],
) -> MarketQuote:
    """Fetch live bid/ask via Alpaca Data API; fall back to price-history estimate.

    Falls back gracefully when:
      • credentials are unavailable
      • ticker is not in Alpaca's data universe
      • network error occurs
    Fallback uses ±0.05% half-spread around last_close as a conservative estimate.
    """
    last_close = float(recommendation.get("last_close") or 0.0)
    dollar_volume = _dollar_volume_from_cache(ticker, last_close)

    # Try Alpaca Data API for live NBBO
    if trading_client is not None:
        try:
            from alpaca.data.historical.stock import StockHistoricalDataClient
            from alpaca.data.requests import StockLatestQuoteRequest
            from auto_paper_trade import get_alpaca_credentials

            key, secret = get_alpaca_credentials()
            data_client = StockHistoricalDataClient(key, secret)
            resp = data_client.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=ticker)
            )
            q = resp.get(ticker)
            if q is not None:
                bid = float(q.bid_price or 0.0)
                ask = float(q.ask_price or 0.0)
                if bid > 0 and ask > 0 and bid < ask:
                    _log.debug("[exec] live quote %s: bid=%.4f ask=%.4f", ticker, bid, ask)
                    return MarketQuote(
                        ticker=ticker,
                        bid=bid, ask=ask, last=last_close,
                        dollar_volume=dollar_volume,
                        source="live",
                    )
        except Exception as exc:
            _log.debug("[exec] live quote failed for %s: %s", ticker, exc)

    # Fallback: ±0.05% half-spread estimate
    half = last_close * 0.0005 if last_close > 0 else 0.01
    return MarketQuote(
        ticker=ticker,
        bid=max(0.01, last_close - half),
        ask=last_close + half,
        last=last_close,
        dollar_volume=dollar_volume,
        source="estimated",
    )


def _dollar_volume_from_cache(ticker: str, last_close: float) -> float:
    """Return 20-day avg daily dollar volume from cached price history."""
    try:
        from data.cache import load_price_history
        df = load_price_history(ticker)
        if df.empty or "Volume" not in df.columns or "Close" not in df.columns:
            return last_close * 1_000_000
        vol   = pd.to_numeric(df["Volume"], errors="coerce")
        close = pd.to_numeric(df["Close"],  errors="coerce")
        dv = (vol * close).tail(20).mean()
        return float(dv) if not pd.isna(dv) else last_close * 1_000_000
    except Exception:
        return last_close * 1_000_000


# ── Main evaluation entry point ────────────────────────────────────────────────

def evaluate_order(
    ticker: str,
    action: str,
    recommendation: dict[str, Any],
    allocation: float,
    trading_client: Any,
    *,
    use_limit_orders: bool = False,
    max_spread_pct: float = 0.005,
    min_dollar_volume_k: float = 1_000.0,
    max_slippage_pct: float = 0.002,
    limit_buy_offset_pct: float = 0.001,
    limit_sell_offset_pct: float = 0.001,
    avoid_open_minutes: int = 15,
    avoid_close_minutes: int = 10,
) -> ExecutionDecision:
    """Run all pre-submission checks.  Returns approved=True only if all pass.

    Parameters
    ----------
    ticker, action      : Ticker and direction ("Buy" | "Short" | "Close")
    recommendation      : Full row dict from the portfolio engine
    allocation          : Dollar amount to allocate to this order
    trading_client      : Alpaca TradingClient (may be None in dry-run)
    use_limit_orders    : If True, compute and validate a limit price
    max_spread_pct      : Maximum allowed bid-ask spread fraction
    min_dollar_volume_k : Minimum 20-day avg dollar volume in thousands
    max_slippage_pct    : Maximum allowed slippage from mid for limit orders
    limit_buy_offset_pct  : Buy limit price = ask × (1 + offset)
    limit_sell_offset_pct : Sell/short limit price = bid × (1 − offset)
    avoid_open_minutes  : Skip this many minutes after the open
    avoid_close_minutes : Skip this many minutes before the close
    """
    confidence = float(recommendation.get("confidence_score") or 0.0)
    signal_str = f"{action} @ confidence={confidence:.0%}"

    def _skip(reason: str, *, spread=0.0, dv=0.0, otype="market", lp=None, q=None) -> ExecutionDecision:
        return ExecutionDecision(
            ticker=ticker, action=action, approved=False, skip_reason=reason,
            order_type=otype, limit_price=lp,
            intended_qty=None, intended_notional=None,
            spread_pct=spread, dollar_volume=dv,
            signal=signal_str, quote=q,
        )

    # ── Checks 1-4: market hours + time buffers ───────────────────────────────
    ok, reason = is_within_trading_window(avoid_open_minutes, avoid_close_minutes)
    if not ok:
        return _skip(reason)

    # ── Fetch quote (needed for all remaining checks) ─────────────────────────
    quote = fetch_market_quote(trading_client, ticker, recommendation)

    # Alpaca's free data feed is IEX-only, so its "latest quote" is often a stale or
    # one-sided IEX book (we've seen JPM at 5.5%, AAPL at 0.66%). For names this
    # liquid the real spread is a few bps, so a wide IEX quote is a feed artifact,
    # not a reason to skip. Fall back to the estimated spread instead.
    if (
        quote.source == "live"
        and quote.spread_pct > max_spread_pct
        and quote.dollar_volume >= _LIQUID_DOLLAR_VOLUME
    ):
        _log.info(
            "[exec] %s IEX quote spread %.2f%% looks stale for a $%.0fM/day name — using estimate",
            ticker, quote.spread_pct * 100, quote.dollar_volume / 1e6,
        )
        last = float(recommendation.get("last_close") or 0.0) or quote.mid
        half = last * 0.0005
        quote = MarketQuote(
            ticker=ticker, bid=max(0.01, last - half), ask=last + half, last=last,
            dollar_volume=quote.dollar_volume, source="estimated_iex_wide",
        )

    # ── Check 5: bid-ask spread ───────────────────────────────────────────────
    if quote.spread_pct > max_spread_pct:
        return _skip(
            f"spread {quote.spread_pct:.2%} > max {max_spread_pct:.2%}",
            spread=quote.spread_pct, dv=quote.dollar_volume, q=quote,
        )

    # ── Check 6: dollar volume / liquidity ───────────────────────────────────
    min_dv = min_dollar_volume_k * 1_000
    if quote.dollar_volume < min_dv:
        return _skip(
            f"dollar_volume ${quote.dollar_volume / 1e6:.1f}M < min ${min_dollar_volume_k / 1_000:.0f}M",
            spread=quote.spread_pct, dv=quote.dollar_volume, q=quote,
        )

    # ── Check 7: limit price + slippage (only when use_limit_orders=True) ────
    order_type = "limit" if use_limit_orders else "market"
    limit_price: float | None = None

    if use_limit_orders:
        is_buy_side = action in ("Buy",)
        if is_buy_side:
            limit_price = round(quote.ask * (1.0 + limit_buy_offset_pct), 2)
        else:
            limit_price = round(quote.bid * (1.0 - limit_sell_offset_pct), 2)

        mid = quote.mid
        slippage = abs(limit_price - mid) / mid if mid > 0 else 0.0
        if slippage > max_slippage_pct:
            return _skip(
                f"slippage {slippage:.2%} > max {max_slippage_pct:.2%}",
                spread=quote.spread_pct, dv=quote.dollar_volume,
                otype=order_type, lp=limit_price, q=quote,
            )

    # ── Compute intended quantity ─────────────────────────────────────────────
    ref_price = limit_price or quote.mid or float(recommendation.get("last_close") or 1.0)
    intended_qty = max(1, int(allocation / ref_price)) if ref_price > 0 else None

    _log.info(
        "[exec] APPROVED %s %s: type=%s limit=%s qty=%s notional=$%.0f spread=%.1fbps dv=$%.0fk (quote=%s)",
        action, ticker, order_type,
        f"{limit_price:.4f}" if limit_price else "—",
        intended_qty, allocation,
        quote.spread_pct * 10_000, quote.dollar_volume / 1_000, quote.source,
    )

    return ExecutionDecision(
        ticker=ticker,
        action=action,
        approved=True,
        skip_reason=None,
        order_type=order_type,
        limit_price=limit_price,
        intended_qty=intended_qty,
        intended_notional=allocation,
        spread_pct=quote.spread_pct,
        dollar_volume=quote.dollar_volume,
        signal=signal_str,
        quote=quote,
    )


# ── Paper-trade conservative fill simulation ───────────────────────────────────

def simulate_paper_fill(decision: ExecutionDecision) -> dict[str, Any]:
    """Return a conservative simulated fill for paper-trading dry-run logging.

    For market orders:
      • Buy  fills at ask (worst-case for buyer)
      • Sell/Short fills at bid (worst-case for seller)
    For limit orders:
      • Assumed filled at limit_price (optimistic but bounded by slippage check)
    """
    if decision.quote is None:
        return {"simulated_fill_price": None, "simulated_fill_qty": decision.intended_qty}

    q = decision.quote
    is_buy = decision.action == "Buy"

    if decision.order_type == "limit" and decision.limit_price:
        fill_price = decision.limit_price
    elif is_buy:
        fill_price = q.ask  # conservative: pay the ask
    else:
        fill_price = q.bid  # conservative: receive the bid

    fill_qty = decision.intended_qty
    notional = round(fill_price * fill_qty, 2) if fill_qty else None

    return {
        "simulated_fill_price": round(fill_price, 4),
        "simulated_fill_qty":   fill_qty,
        "simulated_notional":   notional,
        "fill_type":            "paper_simulated",
    }
