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
from features.targets import unscale_prediction
from src.core.models import predict_with_uncertainty
from src.data.database import get_accuracy_stats, save_prediction

_SUPPORTED_HORIZONS = [1, 5, 10]


def load_saved_model(ticker: str, horizon: int = 5) -> Any | None:
    """Load the model bundle for a ticker/horizon pair.

    Tries the horizon-specific file first ({TICKER}_h{horizon}.pkl).
    Falls back to the legacy {TICKER}.pkl ONLY for h=5 (the historical default),
    so h=1 and h=10 never silently reuse a 5-day model and produce wrong predictions.
    """
    specific = MODEL_DIR / f"{ticker.upper()}_h{horizon}.pkl"
    if specific.exists():
        with open(specific, "rb") as handle:
            return pickle.load(handle)

    # Legacy fallback only for the primary horizon
    if horizon == 5:
        legacy = MODEL_DIR / f"{ticker.upper()}.pkl"
        if legacy.exists():
            with open(legacy, "rb") as handle:
                return pickle.load(handle)

    return None


def run_inference_for_ticker(
    ticker: str,
    *,
    period: str = "1y",
    model_type: str = "xgb",
    horizon: int = 5,
) -> dict[str, Any]:
    frame, metadata = build_latest_feature_vector(ticker, period=period)
    bundle = load_saved_model(ticker, horizon=horizon)
    if bundle is None:
        raise FileNotFoundError(
            f"No saved model for {ticker} (horizon={horizon}). Run training first."
        )

    feature_columns = bundle.get("approved_feature_columns") or bundle.get("feature_columns", [])
    model = bundle.get("model")
    if model is None:
        raise ValueError(f"Saved model bundle for {ticker} is missing the model object.")

    latest_row = frame.ffill().bfill().iloc[-1]
    X = np.array([[float(latest_row.get(col, 0.0)) for col in feature_columns]], dtype=float)
    point_pred, lower_bound, upper_bound = predict_with_uncertainty(model, X)
    predicted_return = float(point_pred[0])
    uncertainty_width = (
        float(abs(upper_bound[0] - lower_bound[0]))
        if lower_bound is not None and upper_bound is not None
        else abs(predicted_return)
    )
    # Confidence = calibrated out-of-sample hit rate for a signal this strong
    # (models/calibration.py). The old band-width formula is kept only as a diagnostic:
    # for XGBoost the band is a fixed % of the prediction, so it was constant (0.463).
    band_confidence = max(
        0.0, min(1.0, 1.0 - min(1.0, uncertainty_width / max(abs(predicted_return) + 1e-6, 0.01)))
    )
    from models.calibration import calibrated_confidence, is_calibrated

    confidence_score = calibrated_confidence(predicted_return, ticker=ticker)
    confidence_method = "calibrated_oos_hit_rate" if is_calibrated() else "uncalibrated_default"
    price_history = load_price_history(ticker)
    last_close = load_last_close(price_history)

    # Resolve target type from bundle metadata (new bundles use target_metadata,
    # old bundles use the legacy vol_scaled_target bool).
    vol_20d = float(latest_row.get("vol_20d") or 0.0)
    pred_z_score = predicted_return
    target_metadata = bundle.get("target_metadata") or {}
    target_type = target_metadata.get("target_type")
    if not target_type:
        target_type = "vol_scaled_forward_return" if bundle.get("vol_scaled_target") else "raw_forward_return"
    unscaled = unscale_prediction(
        predicted_return,
        target_type,
        vol_20d=vol_20d if vol_20d > 0 else None,
    )
    raw_return_for_display = unscaled["pred_return"]

    # Out-of-range guard. A vol-scaled target is the h-day return divided by daily
    # vol, so its natural spread is about sqrt(h). Regression outputs past 3·sqrt(h)
    # are the model extrapolating (e.g. a freshly trained model on a $3 stock said
    # z=13, i.e. +208% in 5 days). Flag them; the portfolio engine won't trade them.
    z_limit = 3.0 * float(np.sqrt(horizon)) if target_type == "vol_scaled_forward_return" else None
    prediction_out_of_range = bool(z_limit is not None and abs(pred_z_score) > z_limit)

    prediction = {
        "ticker": ticker.upper(),
        "model_type": bundle.get("model_type", model_type),
        "horizon": horizon,
        "pred_next_ret": raw_return_for_display,
        "pred_z_score": pred_z_score,
        "pred_next_price": last_close * (1.0 + raw_return_for_display),
        "prob_up": max(0.0, min(1.0, 0.5 + (raw_return_for_display * 10))),
        "prob_down": max(0.0, min(1.0, 0.5 - (raw_return_for_display * 10))),
        "last_close": last_close,
        "confidence_score": confidence_score,
        "confidence_method": confidence_method,
        "band_confidence": band_confidence,
        "rsi14": latest_row.get("rsi14"),
        "macd": latest_row.get("macd"),
        "vol_20d": vol_20d,
        "asset_type": bundle.get("asset_type"),
        "approved_feature_count": len(feature_columns),
        "feature_selection": bundle.get("feature_selection", {}),
        "target_type": target_type,
        "target_metadata": target_metadata,
        "prediction_out_of_range": prediction_out_of_range,
        "z_limit": z_limit,
    }
    accuracy_stats = get_accuracy_stats(ticker=ticker, model_type=model_type, days_back=90)
    payload = _normalize_prediction_payload(ticker, prediction, metadata, accuracy_stats, horizon=horizon)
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
    """Run inference for one horizon across all tickers. Returns one row per ticker."""
    rows = []
    for ticker in tickers:
        try:
            rows.append(
                run_inference_for_ticker(ticker, period=period, model_type=model_type, horizon=horizon)
            )
        except Exception as exc:
            # Don't let one bad ticker kill the whole batch
            rows.append({"ticker": ticker.upper(), "error": str(exc)})
    return pd.DataFrame(rows)


def run_multi_horizon_batch(
    tickers: list[str],
    *,
    period: str = "1y",
    model_type: str = "xgb",
    horizons: list[int] | None = None,
) -> dict[int, pd.DataFrame]:
    """Run inference for each horizon. Returns {horizon: DataFrame}."""
    horizons = horizons or _SUPPORTED_HORIZONS
    return {
        h: run_batch_inference(tickers, period=period, model_type=model_type, horizon=h)
        for h in horizons
    }


def load_latest_inference_results(
    tickers: list[str] | None = None,
    primary_horizon: int = 5,
) -> pd.DataFrame:
    """Load the most recent inference result per ticker.

    Prefers the horizon-specific model name (e.g. 'xgb_h5').  If no
    horizon-specific row exists for a ticker, falls back to any legacy row
    (model_name without a '_h' suffix) so old data is never silently dropped.
    """
    initialize_schema()
    horizon_pattern = f"%_h{primary_horizon}"
    base_query = """
        WITH latest_ts AS (
            SELECT ticker, MAX(as_of_timestamp) AS max_ts
            FROM inference_results
            GROUP BY ticker
        )
        SELECT ir.*
        FROM inference_results ir
        JOIN latest_ts ON latest_ts.ticker = ir.ticker AND latest_ts.max_ts = ir.as_of_timestamp
        WHERE (
            ir.model_name LIKE :hpat
            OR (
                ir.model_name NOT LIKE '%_h%'
                AND NOT EXISTS (
                    SELECT 1 FROM inference_results ir2
                    WHERE ir2.ticker = ir.ticker
                      AND ir2.as_of_timestamp = ir.as_of_timestamp
                      AND ir2.model_name LIKE :hpat
                )
            )
        )
    """
    params: dict[str, Any] = {"hpat": horizon_pattern}
    if tickers:
        placeholders = ",".join([f":t{i}" for i in range(len(tickers))])
        base_query += f" AND ir.ticker IN ({placeholders})"
        for i, t in enumerate(tickers):
            params[f"t{i}"] = t.upper()

    with connect() as conn:
        frame = pd.read_sql_query(base_query, conn, params=params)
    return frame.sort_values("ticker") if not frame.empty else frame


def load_multi_horizon_results(ticker: str) -> dict[int, dict[str, Any]]:
    """Load the latest inference result for each supported horizon for one ticker.

    Returns {horizon: payload_dict}.  Missing horizons have value None.
    """
    initialize_schema()
    ticker = ticker.upper()
    results: dict[int, dict[str, Any]] = {h: None for h in _SUPPORTED_HORIZONS}

    for horizon in _SUPPORTED_HORIZONS:
        horizon_pattern = f"%_h{horizon}"
        with connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM inference_results
                WHERE ticker = ?
                  AND (model_name LIKE ? OR (model_name NOT LIKE '%_h%' AND ? = 5))
                ORDER BY as_of_timestamp DESC
                LIMIT 1
                """,
                (ticker, horizon_pattern, horizon),
            ).fetchone()
        if row:
            results[horizon] = dict(row)
            try:
                results[horizon]["payload"] = json.loads(row["payload_json"])
            except Exception:
                results[horizon]["payload"] = {}
    return results


def _normalize_prediction_payload(
    ticker: str,
    prediction: dict[str, Any],
    metadata: dict[str, Any],
    accuracy_stats: dict[str, Any],
    horizon: int = 5,
) -> dict[str, Any]:
    last_close = float(prediction.get("last_close") or 0.0)
    target_price = float(prediction.get("pred_next_price") or last_close)
    prob_up = float(prediction.get("prob_up") or 0.0)
    confidence_score = float(prediction.get("confidence_score") or max(prob_up, 1 - prob_up))
    predicted_direction = "up" if target_price >= last_close else "down"
    model_type = prediction.get("model_type") or "xgb"
    # Encode horizon in model_name so rows for different horizons coexist in the DB
    model_name = f"{model_type}_h{horizon}"
    model_path = str(MODEL_DIR / f"{ticker.upper()}_h{horizon}.pkl")

    return {
        "ticker": ticker.upper(),
        "as_of_timestamp": datetime.utcnow().isoformat(),
        "model_name": model_name,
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
