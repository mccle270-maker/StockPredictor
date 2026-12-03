"""Persistent auto-trader loop built on top of the refactored pipeline.

Decision logic for each open position every cycle
---------------------------------------------------
Priority order (first match wins):

1. STOP-LOSS   — position is down more than stop_loss_pct → close immediately,
                 regardless of model signal.

2. TAKE-PROFIT — position is up more than take_profit_pct → close immediately,
                 regardless of model signal.

3. SIGNAL FLIP — model direction has reversed:
                 long  + new signal is Short or Hold → close
                 short + new signal is Buy  or Hold  → cover

4. CONFIDENCE  — same direction, conviction fell below min_hold_confidence → close.

5. HOLD        — model still agrees with current direction → do nothing.

For tickers with no current position the model recommends:
  - Buy / Short → run execution safeguards; open if approved
  - Hold        → skip

Execution safeguards (applied before every new open)
------------------------------------------------------
All 7 checks in trader/execution.py must pass:
  1. Market day (weekdays only)
  2. Market hours (09:30–16:00 ET)
  3. Avoid first N minutes after open
  4. Avoid last N minutes before close
  5. Bid-ask spread ≤ max_spread_pct
  6. Dollar volume ≥ min_dollar_volume_k
  7. Limit-price slippage ≤ max_slippage_pct (when use_limit_orders=True)

Order lifecycle
---------------
• Pending orders are tracked in _pending_orders (order_id → metadata).
• At the start of every cycle, stale unfilled orders are cancelled after
  cancel_unfilled_after_seconds.
• Partially-filled orders below min_fill_pct trigger residual cancellation.
• Duplicate order prevention: tickers with active pending orders are skipped.
• Portfolio daily loss stop: new opens are blocked when total unrealized P&L
  falls below −max_daily_loss_pct.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

from config import (
    AUTO_TRADER_INTERVAL_SECONDS,
    MIN_HOLD_CONFIDENCE_BY_MODE,
    SETTINGS,
    STOP_LOSS_BY_MODE,
    TAKE_PROFIT_BY_MODE,
)
from pipeline import run_pipeline
from trader.broker import (
    cancel_order,
    close_position,
    get_broker_client,
    get_open_positions,
    get_order_status,
    submit_recommendation,
)
from trader.execution import evaluate_order, is_within_trading_window
from trader.options import is_option_symbol, run_options_cycle
from portfolio.risk_levels import risk_levels
from trader.log import log_trade

_log = logging.getLogger(__name__)


class AutoTrader:
    """Periodic trading loop that runs the pipeline and reconciles positions.

    Parameters
    ----------
    tickers:           Stocks to trade.
    capital:           Total notional capital to allocate.
    mode:              Portfolio mode (Conservative / Risky / Model-Driven).
    interval_seconds:  How often to re-run (default from config).
    paper:             True = Alpaca paper endpoint; False = live.
    stop_mult / take_mult:
                       Volatility-scaled exits: each position's stop-loss and
                       take-profit = multiplier × that stock's typical 5-day move
                       (portfolio/risk_levels.py). Takes priority over the flat %.
    stop_loss_pct:     Flat stop-loss fraction for every stock (legacy; used only
                       when stop_mult is None). Defaults to STOP_LOSS_BY_MODE[mode].
    take_profit_pct:   Flat take-profit fraction (legacy; used only when take_mult
                       is None). Defaults to TAKE_PROFIT_BY_MODE[mode].
    """

    def __init__(
        self,
        tickers: list[str],
        capital: float,
        mode: str = "Conservative",
        interval_seconds: int = AUTO_TRADER_INTERVAL_SECONDS,
        paper: bool = True,
        stop_loss_pct: float | None = None,
        take_profit_pct: float | None = None,
        trade_options: bool = False,
        option_budget: float | None = None,
        stop_mult: float | None = None,
        take_mult: float | None = None,
    ):
        self.tickers         = [t.upper() for t in tickers]
        self.capital         = capital
        self.mode            = mode
        self.interval_seconds = interval_seconds
        self.paper           = paper
        self.stop_loss_pct   = (
            stop_loss_pct if stop_loss_pct is not None
            else STOP_LOSS_BY_MODE.get(mode, 0.08)
        )
        self.take_profit_pct = (
            take_profit_pct if take_profit_pct is not None
            else TAKE_PROFIT_BY_MODE.get(mode, 0.15)
        )
        self.stop_mult       = stop_mult
        self.take_mult       = take_mult
        self.min_hold_confidence = MIN_HOLD_CONFIDENCE_BY_MODE.get(mode, 0.40)
        self.trade_options   = trade_options
        self.option_budget   = option_budget

        self._stop_requested = False
        self._thread: threading.Thread | None = None
        self._last_result: dict[str, Any] = {}
        self._last_orders: list[dict[str, Any]] = []
        self._error: str | None = None

        # Order lifecycle tracking
        # Keyed by Alpaca order_id → {submitted_at (UTC datetime), ticker, action, ...}
        self._pending_orders: dict[str, dict[str, Any]] = {}
        # Tickers currently with an open/pending order — prevents duplicates
        self._in_flight_tickers: set[str] = set()

    # ── Public interface ───────────────────────────────────────────────────────

    def start(self, dry_run: bool = True) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_requested = False
        self._error = None
        self._thread = threading.Thread(
            target=self._loop,
            kwargs={"dry_run": dry_run},
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested = True

    def exit_levels(self, ticker: str) -> tuple[float, float]:
        """(stop_pct, take_pct) for one stock: volatility-scaled when multipliers
        are set, otherwise the flat percentages."""
        if self.stop_mult is None or self.take_mult is None:
            return self.stop_loss_pct, self.take_profit_pct
        lv = risk_levels(ticker, self.stop_mult, self.take_mult)
        return lv["stop_pct"], lv["take_pct"]

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ── Core cycle ─────────────────────────────────────────────────────────────

    def run_once(self, dry_run: bool = True) -> dict[str, Any]:
        """Run one cycle: evaluate positions, reconcile pending orders, close/open."""
        exec_cfg = SETTINGS.execution

        client = get_broker_client(paper=self.paper)

        # ── 0. Reconcile pending orders from previous cycles ──────────────────
        # Must run before position snapshot so cancelled orders don't confuse P&L.
        fills = self._reconcile_pending_orders(client, exec_cfg, dry_run=dry_run)

        # ── 1. Fetch current open positions from Alpaca ───────────────────────
        all_positions = get_open_positions(client)
        # Option contracts (OCC symbols like T261231C00023000) are managed by
        # trader/options.py, never by the stock logic below.
        option_positions = [p for p in all_positions if is_option_symbol(p["ticker"])]
        open_positions = [p for p in all_positions if not is_option_symbol(p["ticker"])]
        position_map: dict[str, dict[str, Any]] = {p["ticker"]: p for p in open_positions}
        position_tickers = set(position_map)

        # ── 2. Run pipeline over requested tickers + all currently held ───────
        all_tickers = list(set(self.tickers) | position_tickers)
        result = run_pipeline(all_tickers, capital=self.capital, mode=self.mode)

        portfolio_df = result.get("portfolio")
        rec_map: dict[str, dict[str, Any]] = {}
        if portfolio_df is not None and not portfolio_df.empty:
            for _, row in portfolio_df.iterrows():
                tk = str(row["ticker"]).upper()
                rec = row.to_dict()
                if not rec.get("capital_allocation"):
                    rec["capital_allocation"] = (
                        float(rec.get("target_weight") or 0.0) * self.capital
                    )
                rec_map[tk] = rec

        executed: list[dict[str, Any]] = []

        # ── 3. Evaluate every open position ───────────────────────────────────
        for ticker, pos in position_map.items():
            side          = str(pos.get("side", "long")).lower()
            qty           = abs(float(pos.get("qty") or 0.0))
            avg_entry     = float(pos.get("avg_entry_price") or 0.0)
            unrealized_pl = float(pos.get("unrealized_pl") or 0.0)
            rec           = rec_map.get(ticker)
            new_action    = str(rec.get("action") or "Hold") if rec else "Hold"
            new_confidence = float(rec.get("confidence_score") or 0.0) if rec else 0.0

            cost_basis = avg_entry * qty if avg_entry > 0 and qty > 0 else None
            pnl_pct    = (unrealized_pl / cost_basis) if cost_basis else None

            close_reason: str | None = None
            stop_pct, take_pct = self.exit_levels(ticker)

            # Priority 1: Stop-loss
            if pnl_pct is not None and pnl_pct < -stop_pct:
                close_reason = (
                    f"stop-loss hit {pnl_pct:.1%} < −{stop_pct:.1%}"
                )

            # Priority 2: Take-profit
            elif pnl_pct is not None and pnl_pct > take_pct:
                close_reason = (
                    f"take-profit hit {pnl_pct:.1%} > +{take_pct:.1%}"
                )

            # Priority 3: Confidence drop (same direction, conviction fell)
            elif self.min_hold_confidence > 0 and new_confidence < self.min_hold_confidence:
                direction_still_matches = (
                    (side == "long"  and new_action == "Buy")
                    or (side == "short" and new_action == "Short")
                )
                if direction_still_matches:
                    close_reason = (
                        f"confidence_drop: {new_confidence:.0%} < "
                        f"min_hold {self.min_hold_confidence:.0%}"
                    )

            # Priority 4: Signal flip
            elif side == "long"  and new_action in ("Short", "Hold"):
                close_reason = f"model flipped to {new_action} — closing long"
            elif side == "short" and new_action in ("Buy",   "Hold"):
                close_reason = f"model flipped to {new_action} — covering short"

            if close_reason:
                _log.info(
                    "[auto-trader] closing %s %s: %s | stop=%.1f%% take=%.1f%%",
                    side, ticker, close_reason,
                    stop_pct * 100, take_pct * 100,
                )
                order = close_position(client, ticker, qty, side, dry_run=dry_run)
                log_trade(
                    ticker, "Close",
                    quantity=qty, price=avg_entry,
                    confidence_score=new_confidence,
                    portfolio_mode=self.mode,
                    broker_order_id=order.get("broker_order_id"),
                    notes=f"{close_reason} | {order.get('status')}",
                    payload=order,
                )
                executed.append({**order, "close_reason": close_reason})

        # ── 4. Portfolio daily loss stop ───────────────────────────────────────
        total_pnl_pct = _portfolio_pnl_pct(open_positions)
        max_daily_loss = -abs(exec_cfg.max_daily_loss_pct)
        opens_blocked  = total_pnl_pct < max_daily_loss
        if opens_blocked:
            _log.warning(
                "[auto-trader] Portfolio daily stop hit (%.1f%% unrealized < −%.0f%%) "
                "— skipping new opens this cycle.",
                total_pnl_pct * 100, exec_cfg.max_daily_loss_pct * 100,
            )

        # ── 5. Open new positions ──────────────────────────────────────────────
        for ticker, rec in rec_map.items():
            if ticker in position_map:
                continue  # already holding — handled in step 3, never double-buy

            action = str(rec.get("action") or "Hold")
            if action == "Hold" or opens_blocked:
                continue

            # Duplicate order prevention
            if ticker in self._in_flight_tickers:
                _log.info(
                    "[auto-trader] skipping %s %s — pending order already in flight",
                    action, ticker,
                )
                continue

            allocation = float(rec.get("capital_allocation") or 0.0)

            # Run all pre-submission execution safeguards
            decision = evaluate_order(
                ticker=ticker,
                action=action,
                recommendation=rec,
                allocation=allocation,
                trading_client=client,
                use_limit_orders=exec_cfg.use_limit_orders,
                max_spread_pct=exec_cfg.max_spread_pct,
                min_dollar_volume_k=exec_cfg.min_dollar_volume_k,
                max_slippage_pct=exec_cfg.max_slippage_pct,
                limit_buy_offset_pct=exec_cfg.limit_buy_offset_pct,
                limit_sell_offset_pct=exec_cfg.limit_sell_offset_pct,
                avoid_open_minutes=exec_cfg.avoid_first_minutes_after_open,
                avoid_close_minutes=exec_cfg.avoid_last_minutes_before_close,
            )

            log_entry = decision.as_log_dict()

            if not decision.approved:
                _log.info(
                    "[auto-trader] SKIPPED %s %s — %s",
                    action, ticker, decision.skip_reason,
                )
                log_trade(
                    ticker, f"Skipped_{action}",
                    quantity=0, price=0.0,
                    confidence_score=float(rec.get("confidence_score") or 0.0),
                    portfolio_mode=self.mode,
                    notes=f"execution_skip: {decision.skip_reason}",
                    payload=log_entry,
                )
                continue

            order = submit_recommendation(
                client, rec, dry_run=dry_run, decision=decision
            )

            # Track pending order for lifecycle management
            broker_id = order.get("broker_order_id")
            if broker_id:
                self._pending_orders[broker_id] = {
                    "submitted_at": datetime.now(timezone.utc),
                    "ticker": ticker,
                    "action": action,
                    "intended_qty": decision.intended_qty,
                    "intended_notional": decision.intended_notional,
                    "limit_price": decision.limit_price,
                    "order_type": decision.order_type,
                }
                self._in_flight_tickers.add(ticker)

            log_trade(
                ticker, action,
                quantity=decision.intended_qty or 1,
                price=float(rec.get("last_close") or 0.0),
                confidence_score=float(rec.get("confidence_score") or 0.0),
                portfolio_mode=self.mode,
                broker_order_id=broker_id,
                notes=order.get("status"),
                payload={**log_entry, **order},
            )
            _log.info(
                "[auto-trader] %s %s: type=%s limit=%s qty=%s status=%s",
                action, ticker, decision.order_type,
                f"{decision.limit_price:.4f}" if decision.limit_price else "—",
                decision.intended_qty, order.get("status"),
            )
            executed.append({**order, "execution_decision": log_entry})

        # ── 6. Options: ATM calls on Buy, puts on Short (own risk limits) ─────
        option_events: list[dict[str, Any]] = []
        if self.trade_options:
            window_ok, _ = is_within_trading_window(
                exec_cfg.avoid_first_minutes_after_open,
                exec_cfg.avoid_last_minutes_before_close,
            )
            try:
                option_events = run_options_cycle(
                    client, rec_map, option_positions,
                    mode=self.mode, dry_run=dry_run,
                    opens_blocked=opens_blocked, within_trading_window=window_ok,
                    per_trade_budget=self.option_budget,
                )
            except Exception as exc:
                _log.error("[auto-trader] options step failed: %s", exc, exc_info=True)
        executed.extend(option_events)

        result["orders"]          = executed + fills
        result["option_positions"] = option_positions
        result["open_positions"]  = open_positions
        result["pending_orders"]  = dict(self._pending_orders)
        result["in_flight"]       = sorted(self._in_flight_tickers)
        self._last_result  = result
        self._last_orders  = executed
        return result

    # ── Pending order reconciliation ───────────────────────────────────────────

    def _reconcile_pending_orders(
        self,
        client: Any,
        exec_cfg: Any,
        *,
        dry_run: bool = True,
    ) -> list[dict[str, Any]]:
        """Check every tracked pending order.  Cancel stale ones; collect fills.

        Stale = still open after cancel_unfilled_after_seconds.
        Partial fill below min_fill_pct → cancel residual.

        Returns a list of reconciliation event dicts for the run_once result.
        """
        if not self._pending_orders or client is None:
            return []

        events: list[dict[str, Any]] = []
        cancel_after_sec = exec_cfg.cancel_unfilled_after_seconds
        min_fill_pct     = exec_cfg.min_fill_pct
        now_utc          = datetime.now(timezone.utc)

        stale_ids:    list[str] = []
        resolved_ids: list[str] = []

        for order_id, meta in list(self._pending_orders.items()):
            ticker    = meta["ticker"]
            submitted = meta["submitted_at"]

            # Get current fill status
            status_info = get_order_status(client, order_id)
            status       = status_info.get("status", "unknown")
            filled_qty   = float(status_info.get("filled_qty") or 0.0)
            fill_price   = status_info.get("filled_avg_price")

            event = {
                "order_id": order_id, "ticker": ticker,
                "action": meta["action"],  "status": status,
                "filled_qty": filled_qty,  "fill_price": fill_price,
            }

            if status in ("filled",):
                _log.info(
                    "[auto-trader] order FILLED %s %s: %s shares @ $%s",
                    meta["action"], ticker, filled_qty, fill_price,
                )
                event["reconcile_action"] = "filled"
                resolved_ids.append(order_id)

            elif status in ("cancelled", "expired"):
                _log.info("[auto-trader] order %s for %s: %s", status, ticker, order_id)
                event["reconcile_action"] = status
                resolved_ids.append(order_id)

            elif status == "partially_filled":
                intended = float(meta.get("intended_qty") or 1)
                fill_pct = filled_qty / intended if intended > 0 else 0.0
                _log.info(
                    "[auto-trader] partial fill %s: %.0f%% (%s/%s shares) @ $%s",
                    ticker, fill_pct * 100, filled_qty, intended, fill_price,
                )
                event["fill_pct"] = round(fill_pct, 4)

                if fill_pct < min_fill_pct:
                    # Cancel the residual — too little filled to be useful
                    elapsed = (now_utc - submitted).total_seconds()
                    if elapsed > cancel_after_sec:
                        _log.warning(
                            "[auto-trader] cancelling partial fill %s (%.0f%% < %.0f%% min) "
                            "after %.0fs",
                            ticker, fill_pct * 100, min_fill_pct * 100, elapsed,
                        )
                        if not dry_run:
                            cancel_order(client, order_id)
                        event["reconcile_action"] = "cancelled_partial_fill"
                        resolved_ids.append(order_id)
                    else:
                        event["reconcile_action"] = "waiting_partial"
                else:
                    # Fill is good enough — treat as resolved
                    event["reconcile_action"] = "partial_fill_accepted"
                    resolved_ids.append(order_id)

            elif status in ("new", "accepted", "pending_new", "held"):
                # Still open — check for timeout
                elapsed = (now_utc - submitted).total_seconds()
                if elapsed > cancel_after_sec:
                    _log.warning(
                        "[auto-trader] cancelling stale unfilled order %s %s "
                        "(%.0fs > %ds timeout)",
                        meta["action"], ticker, elapsed, cancel_after_sec,
                    )
                    if not dry_run:
                        cancel_order(client, order_id)
                    event["reconcile_action"] = "cancelled_timeout"
                    stale_ids.append(order_id)
                else:
                    event["reconcile_action"] = "waiting"
            else:
                event["reconcile_action"] = f"unknown_status:{status}"
                resolved_ids.append(order_id)

            events.append(event)

        # Remove resolved and timed-out orders from tracking
        for order_id in set(resolved_ids + stale_ids):
            meta = self._pending_orders.pop(order_id, {})
            ticker = meta.get("ticker", "")
            if ticker:
                self._in_flight_tickers.discard(ticker)

        return events

    # ── Internal loop ──────────────────────────────────────────────────────────

    def _loop(self, dry_run: bool = True) -> None:
        while not self._stop_requested:
            try:
                self.run_once(dry_run=dry_run)
                self._error = None
            except Exception as exc:
                self._error = str(exc)
                _log.error("[auto-trader] cycle error: %s", exc, exc_info=True)
            for _ in range(self.interval_seconds):
                if self._stop_requested:
                    return
                time.sleep(1)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _portfolio_pnl_pct(open_positions: list[dict]) -> float:
    """Return total unrealized P&L as a fraction of total cost basis."""
    total_pl   = 0.0
    total_cost = 0.0
    for pos in open_positions:
        pl        = float(pos.get("unrealized_pl") or 0.0)
        avg_entry = float(pos.get("avg_entry_price") or 0.0)
        qty       = abs(float(pos.get("qty") or 0.0))
        cost      = avg_entry * qty
        total_pl   += pl
        total_cost += cost
    return total_pl / total_cost if total_cost > 0 else 0.0
