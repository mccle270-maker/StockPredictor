"""CLI entry point for walk-forward testing on the refactored model pipeline."""

from __future__ import annotations

import argparse
import json

from data.fetch import refresh_universe
from models.walk_forward import WalkForwardConfig, run_walk_forward_for_universe


def main() -> None:
    parser = argparse.ArgumentParser(description="Run walk-forward validation for refactored per-ticker models")
    parser.add_argument("--tickers", nargs="+", required=True, help="Ticker symbols to evaluate")
    parser.add_argument("--period", default="2y", help="History window to load from the data layer")
    parser.add_argument("--model-type", default="xgb", help="Model type")
    parser.add_argument("--horizon", type=int, default=5, help="Prediction horizon")
    parser.add_argument("--train-size", type=int, default=252, help="Rows in each training window")
    parser.add_argument("--test-size", type=int, default=63, help="Rows in each test window")
    parser.add_argument("--step-size", type=int, default=63, help="Rows to advance between folds")
    parser.add_argument("--refresh", action="store_true", help="Refresh layer-1 data before evaluation")
    parser.add_argument("--output", default="results/walk_forward_report.json", help="Report output path")
    args = parser.parse_args()

    tickers = [ticker.upper() for ticker in args.tickers]
    if args.refresh:
        refresh_universe(tickers, period=args.period)

    report = run_walk_forward_for_universe(
        tickers,
        period=args.period,
        model_type=args.model_type,
        horizon=args.horizon,
        config=WalkForwardConfig(
            train_size=args.train_size,
            test_size=args.test_size,
            step_size=args.step_size,
        ),
    )
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
