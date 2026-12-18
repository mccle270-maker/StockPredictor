"""Retrain all saved models across all horizons with the new vol-scaled target."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from models.train import train_ticker_model

TICKERS = [
    "AAPL", "AI", "AMZN", "AR", "BA", "CME", "COP", "COST", "CRC", "CVX",
    "DG", "EOG", "FANG", "GOOGL", "GS", "IREN", "JNJ", "JPM", "KO", "LLY",
    "LQDA", "MPC", "MS", "MSFT", "MTDR", "NFLX", "NOG", "NVDA", "OXY", "PBF",
    "PFE", "PSX", "RUN", "SLB", "SM", "STEM", "TJX", "TSLA", "UNH", "VLO",
    "WFRD", "WMT", "XLK", "XOM",
]

HORIZONS = [1, 5, 10]
PERIOD = "5y"
MODEL_TYPE = "xgb"

LOG_PATH = Path(__file__).parent / "retrain_all.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def main() -> None:
    total = sum(len(HORIZONS) if t != "PBF" else 1 for t in TICKERS)
    done = 0
    failed: list[str] = []

    log(f"Starting retrain: {len(TICKERS)} tickers × {HORIZONS} horizons = {total} jobs")
    log(f"VOL_SCALED_TARGET and sample decay weights active")

    for ticker in TICKERS:
        horizons = HORIZONS if ticker != "PBF" else [5]
        for h in horizons:
            label = f"{ticker} h={h}"
            try:
                result = train_ticker_model(ticker, period=PERIOD, model_type=MODEL_TYPE, horizon=h)
                metrics = result.get("metrics", {})
                acc = float(
                    metrics.get("direction_accuracy")
                    or metrics.get("accuracy")
                    or 0.0
                )
                done += 1
                log(f"[{done}/{total}] {label}: {acc:.0%} direction accuracy")
            except Exception as exc:
                done += 1
                failed.append(label)
                log(f"[{done}/{total}] {label}: FAILED — {exc}")

    log(f"\nDone. {total - len(failed)}/{total} succeeded.")
    if failed:
        log(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
