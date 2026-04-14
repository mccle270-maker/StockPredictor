"""Manually started auto-trader loop built on top of the refactored pipeline."""

from __future__ import annotations

import threading
import time
from typing import Any

from config import AUTO_TRADER_INTERVAL_SECONDS
from pipeline import run_pipeline
from trader.broker import get_broker_client, submit_recommendation
from trader.log import log_trade


class AutoTrader:
    def __init__(self, tickers: list[str], capital: float, mode: str = "Conservative", interval_seconds: int = AUTO_TRADER_INTERVAL_SECONDS):
        self.tickers = tickers
        self.capital = capital
        self.mode = mode
        self.interval_seconds = interval_seconds
        self._stop_requested = False
        self._thread: threading.Thread | None = None

    def start(self, dry_run: bool = True) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_requested = False
        self._thread = threading.Thread(target=self._loop, kwargs={"dry_run": dry_run}, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested = True

    def run_once(self, dry_run: bool = True) -> dict[str, Any]:
        result = run_pipeline(self.tickers, capital=self.capital, mode=self.mode)
        client = get_broker_client(paper=True)
        executed = []
        for _, row in result["portfolio"].iterrows():
            order = submit_recommendation(client, row.to_dict(), dry_run=dry_run)
            log_trade(
                row["ticker"],
                row["action"],
                quantity=1,
                price=float(row.get("predicted_price_target") or row.get("last_close") or 0.0),
                confidence_score=float(row.get("confidence_score") or 0.0),
                portfolio_mode=self.mode,
                broker_order_id=order.get("broker_order_id"),
                notes=order.get("status"),
                payload=order,
            )
            executed.append(order)
        result["orders"] = executed
        return result

    def _loop(self, dry_run: bool = True) -> None:
        while not self._stop_requested:
            self.run_once(dry_run=dry_run)
            for _ in range(self.interval_seconds):
                if self._stop_requested:
                    return
                time.sleep(1)
