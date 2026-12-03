"""Daily automation daemon for the Stock Predictor.

Schedule
--------
Every weekday at 16:30 ET (after market close):
  1. Refresh price + macro data for all trained tickers
  2. Run inference across all 3 horizons
  3. Score any past predictions whose horizon window has elapsed

Every Sunday at 20:00 ET:
  4. Retrain all ticker models on the latest 2y of data

Run with:  python scheduler.py
Stop with: Ctrl+C

Logs go to stdout (and optionally /tmp/scheduler.log if LOG_FILE is set).
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import schedule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("scheduler")

# Optional file log
_LOG_FILE = os.environ.get("LOG_FILE", "/tmp/scheduler.log")
if _LOG_FILE:
    fh = logging.FileHandler(_LOG_FILE)
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(message)s"))
    logging.getLogger().addHandler(fh)


def _get_all_trained_tickers() -> list[str]:
    """Return tickers that have at least one saved model file."""
    model_dir = _PROJECT_ROOT / "models" / "saved"
    tickers: set[str] = set()
    for pkl in model_dir.glob("*_h*.pkl"):
        ticker = pkl.stem.split("_h")[0]
        if ticker:
            tickers.add(ticker.upper())
    return sorted(tickers)


def daily_inference_and_scoring() -> None:
    """Refresh data → run inference → score past predictions."""
    tickers = _get_all_trained_tickers()
    if not tickers:
        log.warning("No trained models found — skipping daily run.")
        return

    log.info("Daily run starting for %d tickers: %s", len(tickers), ", ".join(tickers))

    # 1. Refresh price + macro
    try:
        from data.fetch import refresh_universe
        refresh_universe(tickers, period="1y")
        log.info("Data refresh complete.")
    except Exception as exc:
        log.error("Data refresh failed: %s", exc)

    # 1b. Refresh sector-level headlines (OPEC, Fed, semiconductor news, etc.)
    try:
        from data.fetch import refresh_all_sector_headlines
        sector_counts = refresh_all_sector_headlines()
        log.info("Sector headlines refreshed: %s", sector_counts)
    except Exception as exc:
        log.error("Sector headline refresh failed: %s", exc)

    # 2. Run inference for all 3 horizons
    try:
        from models.infer import run_multi_horizon_batch
        results = run_multi_horizon_batch(tickers, period="1y")
        total = sum(len(df) for df in results.values())
        log.info("Inference complete — %d predictions across horizons %s.", total, list(results.keys()))
    except Exception as exc:
        log.error("Inference failed: %s", exc)

    # 3. Score past predictions
    try:
        from models.score import score_past_predictions
        scored = score_past_predictions(tickers)
        newly_scored = sum(v.get("newly_scored", 0) for v in scored.values() if isinstance(v, dict))
        log.info("Scoring complete — %d predictions newly scored.", newly_scored)
    except Exception as exc:
        log.error("Scoring failed: %s", exc)

    log.info("Daily run finished.")


def weekly_retrain() -> None:
    """Retrain all ticker models on latest 2y of data (runs Sunday evening)."""
    tickers = _get_all_trained_tickers()
    if not tickers:
        log.warning("No tickers to retrain.")
        return

    log.info("Weekly retrain starting for %d tickers.", len(tickers))
    try:
        from models.train import train_ticker_model
        for ticker in tickers:
            for horizon in [1, 5, 10]:
                try:
                    result = train_ticker_model(ticker, period="2y", model_type="xgb", horizon=horizon)
                    acc = result.get("metrics", {}).get("direction_accuracy") or 0.0
                    log.info("  Retrained %s h=%d  accuracy=%.0f%%", ticker, horizon, acc * 100)
                except Exception as exc:
                    log.error("  Retrain failed %s h=%d: %s", ticker, horizon, exc)
    except Exception as exc:
        log.error("Weekly retrain aborted: %s", exc)

    log.info("Weekly retrain finished.")


def _setup_schedule() -> None:
    # Daily inference + scoring: Mon-Fri at 16:30 ET
    schedule.every().monday.at("16:30").do(daily_inference_and_scoring)
    schedule.every().tuesday.at("16:30").do(daily_inference_and_scoring)
    schedule.every().wednesday.at("16:30").do(daily_inference_and_scoring)
    schedule.every().thursday.at("16:30").do(daily_inference_and_scoring)
    schedule.every().friday.at("16:30").do(daily_inference_and_scoring)

    # Weekly retrain: Sunday at 20:00
    schedule.every().sunday.at("20:00").do(weekly_retrain)

    log.info("Schedule configured:")
    log.info("  Mon-Fri 16:30 — daily inference + scoring")
    log.info("  Sunday  20:00 — weekly retrain (all tickers, 2y, all horizons)")


if __name__ == "__main__":
    log.info("Stock Predictor scheduler starting. Logs → %s", _LOG_FILE)

    # Run inference once immediately on startup so results are fresh
    log.info("Running initial inference + scoring on startup...")
    daily_inference_and_scoring()

    _setup_schedule()
    log.info("Scheduler running. Press Ctrl+C to stop.")

    while True:
        schedule.run_pending()
        time.sleep(30)
