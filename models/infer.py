"""Inference helpers for the refactored Stock Predictor model layer."""

from __future__ import annotations

import json
import pickle
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from config import MODEL_DIR
from data.cache import load_price_history
from data.db import connect, initialize_schema
from features.engineer import build_latest_feature_vector
from src.core.models import predict_with_uncertainty
from src.data.database import get_accuracy_stats, save_prediction


def load_saved_model(ticker: str) -> Any | None:
    model_path = MODEL_DIR / f"{ticker.upper()}.pkl"
    if not model_path.exists():
        return None
    with open(model_path, "rb") as handle:
        return pickle.load(handle)


def run_inference_for_ticker(
    ticker: str,
    *,
    period: str = "1y",
    model_type: str = "xgb",
    horizon: int = 5,
) -> dict[str, Any]:
    frame, metadata = build_latest_feature_vector(ticker, period=period)
    bundle = load_saved_model(ticker)
    if bundle is None:
        raise FileNotFoundError(f"No saved model found for {ticker}. Run manual training first.")

    feature_columns = bundle.get("approved_feature_columns") or bundle.get("feature_columns", [])
    model = bundle.get("model")
    if model is None:
        raise ValueError(f"Saved model bundle for {ticker} is missing the model object.")

    latest_row = frame.ffill().bfill().iloc[-1]
    X = np.array([[float(latest_row.get(column, 0.0)) for column in feature_columns]], dtype=float)
    point_pred, lower_bound, upper_bound = predict_with_uncertainty(model, X)
    predicted_return = float(point_pred[0])
    uncertainty_width = float(abs(upper_bound[0] - lower_bound[0])) if lower_bound is not None and upper_bound is not None else abs(predicted_return)
    confidence_score = max(0.0, min(1.0, 1.0 - min(1.0, uncertainty_width / max(abs(predicted_return) + 1e-6, 0.01))))
    price_history = load_price_history(ticker)
    last_close = load_last_close(price_history)
    prediction = {
        "ticker": ticker.upper(),
        "model_type": bundle.get("model_type", model_type),
        "pred_next_ret": predicted_return,
        "pred_next_price": last_close * (1.0 + predicted_return),
        "prob_up": max(0.0, min(1.0, 0.5 + (predicted_return * 10))),
        "prob_down": max(0.0, min(1.0, 0.5 - (predicted_return * 10))),
        "last_close": last_close,
        "confidence_score": confidence_score,
        "rsi14": latest_row.get("rsi14"),
        "macd": latest_row.get("macd"),
        "vol_20d": latest_row.get("vol_20d"),
        "asset_type": bundle.get("asset_type"),
        "approved_feature_count": len(feature_columns),
        "feature_selection": bundle.get("feature_selection", {}),
    }
    accuracy_stats = get_accuracy_stats(ticker=ticker, model_type=model_type, days_back=90)
    payload = _normalize_prediction_payload(ticker, prediction, metadata, accuracy_stats)
    _store_inference_result(payload)
    save_prediction(
        ticker=ticker.upper(),
        period=period,
        model_type=payload["model_name"],
        horizon=horizon,
        prediction=payload["payload"],
    )
    return payload


def run_batch_inference(
    tickers: list[str],
    *,
    period: str = "1y",
    model_type: str = "xgb",
    horizon: int = 5,
) -> pd.DataFrame:
    rows = [run_inference_for_ticker(ticker, period=period, model_type=model_type, horizon=horizon) for ticker in tickers]
    return pd.DataFrame(rows)


def load_latest_inference_results(tickers: list[str] | None = None) -> pd.DataFrame:
    initialize_schema()
    query = """
        SELECT ir.*
        FROM inference_results ir
        JOIN (
            SELECT ticker, MAX(as_of_timestamp) AS max_ts
            FROM inference_results
            GROUP BY ticker
        ) latest
          ON latest.ticker = ir.ticker
         AND latest.max_ts = ir.as_of_timestamp
    """
    params: list[Any] = []
    if tickers:
        placeholders = ",".join(["?"] * len(tickers))
        query += f" WHERE ir.ticker IN ({placeholders})"
        params.extend([ticker.upper() for ticker in tickers])
    with connect() as conn:
        frame = pd.read_sql_query(query, conn, params=params)
    return frame.sort_values("ticker") if not frame.empty else frame


def _normalize_prediction_payload(
    ticker: str,
    prediction: dict[str, Any],
    metadata: dict[str, Any],
    accuracy_stats: dict[str, Any],
) -> dict[str, Any]:
    last_close = float(prediction.get("last_close") or 0.0)
    target_price = float(prediction.get("pred_next_price") or last_close)
    prob_up = float(prediction.get("prob_up") or 0.0)
    confidence_score = float(prediction.get("confidence_score") or max(prob_up, 1 - prob_up))
    predicted_direction = "up" if target_price >= last_close else "down"
    model_path = str(MODEL_DIR / f"{ticker.upper()}.pkl")

    return {
        "ticker": ticker.upper(),
        "as_of_timestamp": datetime.utcnow().isoformat(),
        "model_name": prediction.get("model_type") or "xgb",
        "model_path": model_path,
        "predicted_direction": predicted_direction,
        "predicted_price_target": target_price,
        "confidence_score": confidence_score,
        "accuracy_score": accuracy_stats.get("accuracy"),
        "last_close": last_close,
        "feature_metadata": metadata,
        "payload": prediction,
    }


def _store_inference_result(payload: dict[str, Any]) -> None:
    initialize_schema()
    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO inference_results
            (ticker, as_of_timestamp, model_name, model_path, predicted_direction,
             predicted_price_target, confidence_score, accuracy_score, last_close, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["ticker"],
                payload["as_of_timestamp"],
                payload["model_name"],
                payload["model_path"],
                payload["predicted_direction"],
                payload["predicted_price_target"],
                payload["confidence_score"],
                payload["accuracy_score"],
                payload["last_close"],
                json.dumps(payload["payload"], default=str),
            ),
        )


def load_last_close(frame: pd.DataFrame) -> float:
    close_series = pd.to_numeric(frame.get("Close"), errors="coerce") if "Close" in frame.columns else None
    if close_series is None or close_series.dropna().empty:
        return 0.0
    return float(close_series.dropna().iloc[-1])
