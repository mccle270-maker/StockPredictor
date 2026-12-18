"""Walk-forward evaluation on the refactored per-ticker feature pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from features.engineer import build_training_dataset, detect_asset_type
from config import FeatureSelectionConfig
from models.train import _select_ticker_features
from src.core.metrics import compute_sharpe, compute_max_drawdown
from src.core.models import predict_with_uncertainty, train_on_full_data


@dataclass(slots=True)
class WalkForwardConfig:
    train_size: int = 252
    test_size: int = 42    # ~2 months per fold; was 63
    step_size: int = 21    # monthly steps → 10-12 folds on 2y data; was 63
    min_features: int = 12


def run_walk_forward_for_ticker(
    ticker: str,
    *,
    period: str = "2y",
    model_type: str = "xgb",
    horizon: int = 5,
    config: WalkForwardConfig | None = None,
) -> dict[str, Any]:
    config = config or WalkForwardConfig()
    feature_frame, target, raw_target, _target_meta = build_training_dataset(ticker, period=period, horizon=horizon)
    dataset = feature_frame.copy()
    dataset["target"] = target.reindex(feature_frame.index)
    # raw_target is kept as a separate Series — never added to the feature matrix
    # to avoid leaking future returns into training.
    raw_target_series = raw_target.reindex(feature_frame.index)
    dataset = dataset.dropna()
    if len(dataset) < config.train_size + config.test_size:
        raise ValueError(f"Not enough rows for walk-forward evaluation on {ticker}")

    fold_results: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []

    start = config.train_size
    while start + config.test_size <= len(dataset):
        train_df = dataset.iloc[:start].copy()
        test_df = dataset.iloc[start:start + config.test_size].copy()

        selected_train, selection = _select_ticker_features(
            train_df.drop(columns=["target"]),
            train_df["target"],
            model_type=model_type,
            ticker=ticker.upper(),
            fs_config=FeatureSelectionConfig(min_features=config.min_features),
        )
        selected_columns = list(selected_train.columns)
        selected_test = test_df.reindex(columns=selected_columns, fill_value=0.0)

        model = train_on_full_data(
            selected_train.values,
            train_df["target"].reindex(selected_train.index).values,
            model_type=model_type,
            task="reg",
        )
        point_pred, lower_bound, upper_bound = predict_with_uncertainty(model, selected_test.values)
        confidence = _compute_confidence_scores(point_pred, lower_bound, upper_bound)

        actual = test_df["target"].values.astype(float)
        actual_raw = raw_target_series.reindex(test_df.index).fillna(0.0).values.astype(float)
        pred = np.asarray(point_pred, dtype=float)
        direction = np.sign(pred)
        actual_direction = np.sign(actual)  # sign preserved under vol-scaling
        correct = direction == actual_direction

        # Use raw (dollar) returns for Sharpe so it reflects real trading P&L,
        # not z-scores which would make Sharpe incomparable across vol regimes.
        signal_returns = direction * actual_raw
        confidence_weighted_returns = signal_returns * confidence

        fold_frame = pd.DataFrame(
            {
                "date": test_df.index,
                "actual_return": actual,
                "predicted_return": pred,
                "confidence": confidence,
                "pred_direction": direction,
                "actual_direction": actual_direction,
                "correct": correct.astype(int),
                "signal_return": signal_returns,
                "confidence_weighted_return": confidence_weighted_returns,
                "fold_start": test_df.index.min(),
                "fold_end": test_df.index.max(),
            }
        )
        all_predictions.append(fold_frame)

        high_conf_mask = confidence >= 0.60
        fold_results.append(
            {
                "train_end": str(train_df.index.max()),
                "test_start": str(test_df.index.min()),
                "test_end": str(test_df.index.max()),
                "rows": int(len(test_df)),
                "approved_features": selection.get("approved_features", []),
                "top_edge_features": selection.get("permutation_ranking", [])[:5],
                "accuracy": float(correct.mean()),
                "sharpe": float(compute_sharpe(pd.Series(signal_returns)) or 0.0),
                "confidence_weighted_sharpe": float(compute_sharpe(pd.Series(confidence_weighted_returns)) or 0.0),
                "avg_confidence": float(np.mean(confidence)),
                "high_confidence_rate": float(high_conf_mask.mean()) if len(high_conf_mask) else 0.0,
                "high_confidence_accuracy": float(correct[high_conf_mask].mean()) if high_conf_mask.any() else None,
            }
        )
        start += config.step_size

    predictions = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
    return _summarize_walk_forward(
        ticker=ticker,
        asset_type=detect_asset_type(ticker),
        model_type=model_type,
        period=period,
        horizon=horizon,
        fold_results=fold_results,
        predictions=predictions,
        config=config,
    )


def run_walk_forward_for_universe(
    tickers: list[str],
    *,
    period: str = "2y",
    model_type: str = "xgb",
    horizon: int = 5,
    config: WalkForwardConfig | None = None,
) -> dict[str, Any]:
    config = config or WalkForwardConfig()
    results = [
        run_walk_forward_for_ticker(
            ticker,
            period=period,
            model_type=model_type,
            horizon=horizon,
            config=config,
        )
        for ticker in tickers
    ]
    return {
        "tickers_evaluated": len(results),
        "model_type": model_type,
        "period": period,
        "horizon": horizon,
        "train_size": config.train_size,
        "test_size": config.test_size,
        "step_size": config.step_size,
        "results": results,
    }


def _compute_confidence_scores(
    point_pred: np.ndarray,
    lower_bound: np.ndarray | None,
    upper_bound: np.ndarray | None,
) -> np.ndarray:
    pred = np.asarray(point_pred, dtype=float)
    if lower_bound is None or upper_bound is None:
        return np.clip(np.abs(pred) / np.maximum(np.abs(pred).max(initial=0.01), 0.01), 0.0, 1.0)

    width = np.abs(np.asarray(upper_bound, dtype=float) - np.asarray(lower_bound, dtype=float))
    denom = np.maximum(np.abs(pred) + 1e-6, 0.01)
    confidence = 1.0 - np.minimum(1.0, width / denom)
    return np.clip(confidence, 0.0, 1.0)


def _summarize_walk_forward(
    *,
    ticker: str,
    asset_type: str,
    model_type: str,
    period: str,
    horizon: int,
    fold_results: list[dict[str, Any]],
    predictions: pd.DataFrame,
    config: WalkForwardConfig,
) -> dict[str, Any]:
    if predictions.empty:
        raise ValueError(f"No walk-forward predictions generated for {ticker}")

    accuracy = float(predictions["correct"].mean())
    signal_returns = predictions["signal_return"].astype(float)
    confidence_returns = predictions["confidence_weighted_return"].astype(float)
    confidence = predictions["confidence"].astype(float)
    high_conf_mask = confidence >= 0.60

    # Combined OOS Sharpe uses all fold test rows concatenated — far more
    # statistically stable than averaging per-fold Sharpe estimates.
    combined_oos_sharpe = float(compute_sharpe(signal_returns) or 0.0)
    per_fold_sharpe_avg = float(np.mean([f["sharpe"] for f in fold_results])) if fold_results else 0.0

    return {
        "ticker": ticker.upper(),
        "asset_type": asset_type,
        "model_type": model_type,
        "period": period,
        "horizon": horizon,
        "train_size": config.train_size,
        "test_size": config.test_size,
        "step_size": config.step_size,
        "fold_count": len(fold_results),
        "accuracy": accuracy,
        "sharpe": combined_oos_sharpe,
        "per_fold_sharpe_avg": per_fold_sharpe_avg,
        "confidence_weighted_sharpe": float(compute_sharpe(confidence_returns) or 0.0),
        "avg_confidence": float(confidence.mean()),
        "median_confidence": float(confidence.median()),
        "high_confidence_rate": float(high_conf_mask.mean()),
        "high_confidence_accuracy": float(predictions.loc[high_conf_mask, "correct"].mean()) if high_conf_mask.any() else None,
        # Accuracy on the strongest quarter of signals (|prediction| at or above its 75th
        # percentile). Unlike high_confidence_accuracy, this doesn't depend on the
        # XGBoost uncertainty band, which made confidence a constant.
        "strong_signal_accuracy": float(
            predictions.loc[
                predictions["predicted_return"].abs() >= predictions["predicted_return"].abs().quantile(0.75),
                "correct",
            ].mean()
        ),
        "max_drawdown": float(compute_max_drawdown(signal_returns) or 0.0),
        "confidence_weighted_max_drawdown": float(compute_max_drawdown(confidence_returns) or 0.0),
        "latest_top_edge_features": fold_results[-1].get("top_edge_features", []),
        "folds": fold_results,
        # Per-prediction out-of-sample records, used to calibrate confidence
        # (models/calibration.py) and for CSV export.
        "predictions": [
            {
                "date": str(r.date)[:10],
                "predicted_return": float(r.predicted_return),
                "actual_return": float(r.actual_return),
                "correct": int(r.correct),
            }
            for r in predictions.itertuples()
        ],
    }
