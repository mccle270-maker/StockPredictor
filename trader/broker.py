"""Broker adapter — Alpaca paper/live order submission.

Public API
----------
submit_recommendation(client, rec, decision, dry_run)
    Submit a new position based on a portfolio recommendation.
    Uses market or limit order based on the ExecutionDecision.

close_position(client, ticker, qty, side, dry_run)
    Close an open position with a market or limit order.

get_order_status(client, order_id)
    Return fill status for a submitted order.

cancel_order(client, order_id)
    Cancel an open/pending order by ID.

get_pending_orders(client)
    Return all currently open orders as plain dicts.

cancel_all_orders(client)
    Cancel every open order; return count cancelled.

get_open_positions(client)
    Return all currently open positions as plain dicts.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

try:
    from auto_paper_trade import get_alpaca_credentials
except Exception:
    get_alpaca_credentials = None


# ── Client factory ─────────────────────────────────────────────────────────────

def get_broker_client(paper: bool = True):
    if get_alpaca_credentials is None:
        return None
    try:
        api_key, secret_key = get_alpaca_credentials()
        from alpaca.trading.client import TradingClient
        return TradingClient(api_key, secret_key, paper=paper)
    except Exception as exc:
        logger.warning("Could not create Alpaca client: %s", exc)
        return None


# ── Order submission ───────────────────────────────────────────────────────────

def submit_recommendation(
    client: Any,
    recommendation: dict[str, Any],
    dry_run: bool = True,
    decision: Any | None = None,   # ExecutionDecision — carries order_type / limit_price / qty
) -> dict[str, Any]:
    """Submit a portfolio recommendation as a market or limit order to Alpaca.

    When ``decision`` is provided its order_type, limit_price, and intended_qty
    are used.  Otherwise falls back to a simple market-notional order.

    dry_run=True (default): logs locally, never sends to Alpaca.
    paper_trading is handled transparently by the Alpaca client endpoint.
    """
    ticker     = str(recommendation.get("ticker", ""))
    action     = str(recommendation.get("action", "Hold"))
    allocation = float(recommendation.get("capital_allocation") or 0.0)

    # Pull order details from decision when provided
    order_type  = getattr(decision, "order_type",  "market") if decision else "market"
    limit_price = getattr(decision, "limit_price", None)      if decision else None
    intended_qty = getattr(decision, "intended_qty", None)    if decision else None
    spread_pct  = getattr(decision, "spread_pct",  0.0)      if decision else 0.0
    dv_k        = (getattr(decision, "dollar_volume", 0.0) / 1_000) if decision else 0.0

    base = {
        "ticker":          ticker,
        "action":          action,
        "notional":        allocation,
        "order_type":      order_type,
        "limit_price":     limit_price,
        "broker_order_id": None,
        "spread_bps":      round(spread_pct * 10_000, 1),
        "dollar_volume_k": round(dv_k, 0),
    }

    # ── Dry-run / no-op paths ─────────────────────────────────────────────────
    if action == "Hold":
        return {**base, "status": "hold_skipped"}

    if dry_run:
        paper_fill = {}
        if decision is not None and hasattr(decision, "quote"):
            try:
                from trader.execution import simulate_paper_fill
                paper_fill = simulate_paper_fill(decision)
            except Exception:
                pass
        return {**base, "status": "dry_run", **paper_fill}

    if client is None:
        return {**base, "status": "no_client"}

    if allocation < 1.0 and not intended_qty:
        return {**base, "status": "skipped_too_small",
                "error": f"Allocation ${allocation:.2f} below $1 minimum"}

    # ── Live / paper order placement ──────────────────────────────────────────
    try:
        from alpaca.trading.enums import OrderSide, TimeInForce

        is_short = action == "Short"
        side     = OrderSide.SELL if is_short else OrderSide.BUY

        # For closing short → buy; for short sell → sell
        if is_short:
            side = OrderSide.SELL

        if order_type == "limit" and limit_price:
            result = _submit_limit_order(
                client, ticker, side, intended_qty or 1, limit_price,
                time_in_force=TimeInForce.DAY,
            )
        elif is_short:
            result = _submit_short_market_order(
                client, ticker, allocation,
                float(recommendation.get("last_close") or 0.0),
            )
        else:
            result = _submit_buy_market_order(client, ticker, allocation)

        return {**base, **result}

    except Exception as exc:
        logger.warning("Order failed for %s (%s): %s", ticker, action, exc)
        return {**base, "status": "error", "error": str(exc)}


def _submit_buy_market_order(client: Any, ticker: str, notional: float) -> dict:
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce

    req = MarketOrderRequest(
        symbol=ticker,
        notional=round(notional, 2),
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
    )
    order = client.submit_order(req)
    logger.info("Market BUY %s $%.2f — id=%s status=%s", ticker, notional, order.id, order.status)
    return {"status": "submitted", "broker_order_id": str(order.id), "order_status": str(order.status)}


def _submit_short_market_order(client: Any, ticker: str, allocation: float, last_close: float) -> dict:
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce

    if last_close <= 0:
        return {"status": "skipped_no_price", "error": "Cannot compute short qty — last_close is 0"}
    qty = int(allocation / last_close)
    if qty < 1:
        return {"status": "skipped_too_small",
                "error": f"Allocation ${allocation:.2f} buys < 1 share at ${last_close:.2f}"}

    req = MarketOrderRequest(
        symbol=ticker, qty=qty,
        side=OrderSide.SELL,
        time_in_force=TimeInForce.DAY,
    )
    order = client.submit_order(req)
    logger.info("Market SHORT %s x%d — id=%s status=%s", ticker, qty, order.id, order.status)
    return {"status": "submitted", "broker_order_id": str(order.id), "order_status": str(order.status)}


def _submit_limit_order(
    client: Any,
    ticker: str,
    side: Any,
    qty: int,
    limit_price: float,
    time_in_force: Any,
) -> dict:
    from alpaca.trading.requests import LimitOrderRequest

    req = LimitOrderRequest(
        symbol=ticker,
        qty=qty,
        side=side,
        limit_price=round(limit_price, 2),
        time_in_force=time_in_force,
    )
    order = client.submit_order(req)
    logger.info(
        "Limit %s %s x%d @ $%.4f — id=%s status=%s",
        side.value, ticker, qty, limit_price, order.id, order.status,
    )
    return {"status": "submitted", "broker_order_id": str(order.id), "order_status": str(order.status)}


# ── Position closing ───────────────────────────────────────────────────────────

def close_position(
    client: Any,
    ticker: str,
    qty: float,
    side: str,
    *,
    dry_run: bool = True,
    limit_price: float | None = None,
) -> dict[str, Any]:
    """Close an existing long or short position.

    Long  → SELL qty shares.
    Short → BUY  qty shares (cover).

    Supports both market and limit orders.  limit_price=None → market.
    """
    base = {
        "ticker": ticker, "action": "Close", "qty": qty,
        "side": side, "broker_order_id": None,
        "order_type": "limit" if limit_price else "market",
        "limit_price": limit_price,
    }

    if dry_run:
        return {**base, "status": "dry_run_close"}
    if client is None:
        return {**base, "status": "no_client"}

    whole_qty = int(qty)
    is_fractional = abs(float(qty) - whole_qty) > 1e-9

    # Fractional positions (from notional buys) can't be closed with a whole-share
    # order — int(0.89) is 0, which used to skip the close forever, and closing
    # int(20.93) left 0.93 behind. Alpaca's close-position endpoint liquidates the
    # exact quantity (fractional included) at market.
    if is_fractional:
        try:
            order = client.close_position(ticker)
            logger.info("Closed full %s position %s (%.6f sh) — id=%s", side, ticker, qty, order.id)
            return {
                **base, "order_type": "market", "limit_price": None,
                "status": "submitted", "broker_order_id": str(order.id),
                "order_status": str(order.status),
            }
        except Exception as exc:
            logger.warning("close_position failed for %s (%s): %s", ticker, side, exc)
            return {**base, "status": "error", "error": str(exc)}

    try:
        from alpaca.trading.enums import OrderSide, TimeInForce

        close_side = OrderSide.SELL if side == "long" else OrderSide.BUY

        if limit_price:
            result = _submit_limit_order(client, ticker, close_side, whole_qty, limit_price, TimeInForce.DAY)
        else:
            from alpaca.trading.requests import MarketOrderRequest
            req = MarketOrderRequest(symbol=ticker, qty=whole_qty, side=close_side, time_in_force=TimeInForce.DAY)
            order = client.submit_order(req)
            logger.info("Closed %s %s x%d — id=%s", side, ticker, whole_qty, order.id)
            result = {"status": "submitted", "broker_order_id": str(order.id), "order_status": str(order.status)}

        return {**base, **result}

    except Exception as exc:
        logger.warning("close_position failed for %s (%s): %s", ticker, side, exc)
        return {**base, "status": "error", "error": str(exc)}


# ── Order lifecycle ────────────────────────────────────────────────────────────

def get_order_status(client: Any, order_id: str) -> dict[str, Any]:
    """Return fill status for a submitted order.

    Returns a dict with:
      status          — "filled" | "partially_filled" | "new" | "accepted" |
                        "cancelled" | "expired" | "error" | "unknown"
      filled_qty      — float (shares filled so far)
      remaining_qty   — float (shares not yet filled)
      filled_avg_price — float or None
    """
    if client is None or not order_id:
        return {"status": "unknown", "filled_qty": 0.0, "remaining_qty": 0.0, "filled_avg_price": None}
    try:
        order = client.get_order_by_id(order_id)
        filled_qty = float(order.filled_qty or 0.0)
        total_qty  = float(getattr(order, "qty", 0.0) or 0.0)
        remaining  = max(0.0, total_qty - filled_qty)
        return {
            "status":            str(order.status).lower(),
            "filled_qty":        filled_qty,
            "remaining_qty":     remaining,
            "filled_avg_price":  float(order.filled_avg_price) if order.filled_avg_price else None,
        }
    except Exception as exc:
        logger.debug("get_order_status failed for %s: %s", order_id, exc)
        return {"status": "error", "filled_qty": 0.0, "remaining_qty": 0.0, "filled_avg_price": None,
                "error": str(exc)}


def cancel_order(client: Any, order_id: str) -> bool:
    """Cancel a single open order by ID.  Returns True on success."""
    if client is None or not order_id:
        return False
    try:
        client.cancel_order_by_id(order_id)
        logger.info("Cancelled order %s", order_id)
        return True
    except Exception as exc:
        logger.warning("cancel_order failed for %s: %s", order_id, exc)
        return False


def get_pending_orders(client: Any) -> list[dict[str, Any]]:
    """Return all currently open (unfilled/partially-filled) orders."""
    if client is None:
        return []
    try:
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus

        orders = client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
        result = []
        for o in orders:
            result.append({
                "order_id":       str(o.id),
                "ticker":         str(o.symbol),
                "side":           str(o.side.value if hasattr(o.side, "value") else o.side),
                "qty":            float(o.qty or 0.0),
                "filled_qty":     float(o.filled_qty or 0.0),
                "limit_price":    float(o.limit_price) if o.limit_price else None,
                "order_type":     str(o.order_type.value if hasattr(o.order_type, "value") else o.order_type),
                "status":         str(o.status.value if hasattr(o.status, "value") else o.status),
                "submitted_at":   str(o.submitted_at) if o.submitted_at else None,
            })
        return result
    except Exception as exc:
        logger.warning("get_pending_orders failed: %s", exc)
        return []


def cancel_all_orders(client: Any) -> int:
    """Cancel all open orders. Returns count cancelled."""
    if client is None:
        return 0
    try:
        cancelled = client.cancel_orders()
        return len(cancelled) if cancelled else 0
    except Exception as exc:
        logger.warning("cancel_all_orders failed: %s", exc)
        return 0


# ── Position fetching ──────────────────────────────────────────────────────────

def get_open_positions(client: Any) -> list[dict[str, Any]]:
    """Return all currently open positions as plain dicts."""
    if client is None:
        return []
    try:
        positions = client.get_all_positions()
        return [
            {
                "ticker":          p.symbol,
                "qty":             float(p.qty),
                "side":            p.side.value if hasattr(p.side, "value") else str(p.side),
                "market_value":    float(p.market_value or 0),
                "unrealized_pl":   float(p.unrealized_pl or 0),
                "avg_entry_price": float(p.avg_entry_price or 0),
            }
            for p in positions
        ]
    except Exception as exc:
        logger.warning("get_open_positions failed: %s", exc)
        return []
