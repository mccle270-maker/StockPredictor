"""Model evaluation and promotion checks for newly trained artifacts."""

from __future__ import annotations

from typing import Any

from src.data.database import get_best_model_for_ticker


def compare_model_to_baseline(ticker: str, candidate_metrics: dict[str, Any], horizon: int = 5) -> dict[str, Any]:
    baseline = get_best_model_for_ticker(ticker, horizon=horizon) or {}
    baseline_sharpe = float(baseline.get("sharpe_ratio") or 0.0)
    baseline_accuracy = float(baseline.get("accuracy") or 0.0)
    candidate_accuracy = float(candidate_metrics.get("direction_accuracy") or candidate_metrics.get("accuracy") or 0.0)

    improved = candidate_accuracy >= baseline_accuracy
    recommendation = "overwrite_saved_model" if improved else "keep_existing_model"

    return {
        "ticker": ticker.upper(),
        "baseline": baseline,
        "candidate_metrics": candidate_metrics,
        "improved": improved,
        "recommendation": recommendation,
        "notes": (
            f"Candidate accuracy {candidate_accuracy:.2%} vs baseline {baseline_accuracy:.2%}; "
            f"baseline Sharpe {baseline_sharpe:.2f}"
        ),
    }


def generate_training_report(results: list[dict[str, Any]]) -> dict[str, Any]:
    degrading = [row["ticker"] for row in results if not row.get("improved")]
    return {
        "tickers_evaluated": len(results),
        "tickers_degrading": degrading,
        "results": results,
    }
