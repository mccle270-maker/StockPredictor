"""Manual training entry point for per-ticker models."""

from __future__ import annotations

import argparse
import json

from models.evaluate import generate_training_report
from models.train import train_universe


def main() -> None:
    parser = argparse.ArgumentParser(description="Train per-ticker models for Stock Predictor")
    parser.add_argument("--tickers", nargs="+", required=True, help="Ticker symbols to train")
    parser.add_argument("--period", default="5y", help="Training history period")
    parser.add_argument("--model-type", default="xgb", help="Model type")
    parser.add_argument("--horizon", type=int, default=5, help="Prediction horizon")
    parser.add_argument("--output", default="training_report.json", help="Report output path")
    args = parser.parse_args()

    results = train_universe(
        [ticker.upper() for ticker in args.tickers],
        period=args.period,
        model_type=args.model_type,
        horizon=args.horizon,
    )
    report = generate_training_report([
        row["comparison"] | {
            "ticker": row["ticker"],
            "asset_type": row.get("asset_type"),
            "top_features": row["top_features"],
            "feature_selection": row.get("feature_selection", {}),
            "data_quality": row.get("data_quality", {}),
        }
        for row in results
    ])
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
