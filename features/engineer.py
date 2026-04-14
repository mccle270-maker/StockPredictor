"""Build feature vectors from cached market, fundamentals, and headline data."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from data.cache import (
    load_historical_fundamentals,
    load_latest_data_quality_snapshot,
    load_latest_fundamentals,
    load_macro_history,
    load_price_history,
    load_scored_headlines,
    store_data_quality_snapshot,
    store_feature_snapshot,
)
from features.filter import drop_low_quality_features
from src.config import FEATURE_COLUMNS
from src.core.features import add_gbm_features, build_all_features, build_target
from src.data.market import get_spx


KNOWN_ETF_TICKERS = {
    "SPY", "VOO", "IVV", "QQQ", "DIA", "IWM", "VTI", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY",
    "XLB", "XLU", "XLC", "VNQ", "ARKK", "SMH", "SOXX", "KRE", "XBI", "TLT", "GLD", "SLV", "USO",
}


def build_feature_frame(ticker: str, period: str = "1y") -> pd.DataFrame:
    price_history = load_price_history(ticker)
    if price_history.empty:
        raise ValueError(f"No cached price history found for {ticker}")

    try:
        spx_df = get_spx(price_history.index.min(), price_history.index.max())
    except Exception:
        spx_df = None

    macro_df = load_macro_history()
    vix_series = macro_df["vix"] if "vix" in macro_df.columns else None

    frame = build_all_features(
        price_history.copy(),
        spx_df=spx_df,
        vix_series=vix_series,
        macro_df=macro_df if not macro_df.empty else None,
    )
    frame = add_gbm_features(frame, horizons=(1, 5))

    asset_type = detect_asset_type(ticker)
    if asset_type == "stock":
        frame = _attach_fundamental_features(ticker, frame)
    frame = _attach_headline_features(ticker, frame)
    configured_columns = [column for column in FEATURE_COLUMNS if column in frame.columns]
    extra_fundamental_columns = [
        column
        for column in frame.columns
        if column.startswith("fund_") and column not in configured_columns
    ]
    extra_headline_columns = [
        column
        for column in frame.columns
        if column.startswith("headline_") and column not in configured_columns
    ]
    available_columns = configured_columns + extra_fundamental_columns + extra_headline_columns
    protected_columns = tuple(extra_fundamental_columns + extra_headline_columns + [
        column for column in configured_columns if column.startswith("fund_")
    ])
    return drop_low_quality_features(frame[available_columns], protected_columns=protected_columns)


def build_latest_feature_vector(ticker: str, period: str = "1y") -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = build_feature_frame(ticker, period=period)
    if frame.empty:
        raise ValueError(f"Feature frame is empty for {ticker}")

    latest = frame.ffill().bfill().iloc[-1].to_dict()
    as_of_timestamp = datetime.utcnow().isoformat()
    metadata = {
        "ticker": ticker.upper(),
        "asset_type": detect_asset_type(ticker),
        "generated_at": as_of_timestamp,
        "rows": int(len(frame)),
        "columns": list(frame.columns),
    }
    store_feature_snapshot(ticker, as_of_timestamp, latest, metadata)
    _store_layer2_quality_snapshot(ticker, frame, as_of_timestamp)
    return frame, metadata


def build_training_dataset(ticker: str, period: str = "1y", horizon: int = 5) -> tuple[pd.DataFrame, pd.Series]:
    frame = build_feature_frame(ticker, period=period)
    asset_type = detect_asset_type(ticker)
    source_prices = load_price_history(ticker)
    working = source_prices.copy()
    working.index = pd.to_datetime(working.index)
    target = build_target(working, horizon=horizon)
    dataset = frame.copy()
    dataset["target"] = target.reindex(dataset.index)
    dataset = dataset.dropna()
    if dataset.empty:
        raise ValueError(f"No training dataset available for {ticker}")
    feature_only = dataset.drop(columns=["target"], errors="ignore")
    if asset_type == "etf":
        feature_only = feature_only[[column for column in feature_only.columns if not column.startswith("fund_")]].copy()
    feature_only = _drop_dead_training_features(feature_only)
    _store_layer2_quality_snapshot(ticker, feature_only, datetime.utcnow().isoformat())
    dataset = feature_only.copy()
    dataset["target"] = target.reindex(feature_only.index)
    dataset = dataset.dropna()
    y = dataset.pop("target")
    return dataset, y


def _attach_fundamental_features(ticker: str, frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    history = load_historical_fundamentals(ticker)
    if not history.empty:
        hist = history.copy()
        hist.index = pd.to_datetime(hist.index)
        if hist.index.tz is not None:
            hist.index = hist.index.tz_localize(None)
        hist = hist.sort_index()
        usable_cols = [column for column in hist.columns if str(column).startswith("fund_")]
        if usable_cols:
            hist = hist[usable_cols].apply(pd.to_numeric, errors="coerce")
            enriched_index = pd.to_datetime(enriched.index)
            if enriched_index.tz is not None:
                enriched_index = enriched_index.tz_localize(None)
            enriched = enriched.copy()
            enriched.index = enriched_index
            hist = hist.reindex(enriched.index, method="ffill")
            for column in usable_cols:
                enriched[column] = hist[column]

    payload = load_latest_fundamentals(ticker)
    if not payload:
        return enriched
    for key, value in payload.items():
        if isinstance(value, (int, float)) and key not in enriched.columns:
            enriched[key] = float(value)
        elif isinstance(value, dict):
            _flatten_numeric_dict(enriched, key, value)
    return enriched


def _attach_headline_features(ticker: str, frame: pd.DataFrame) -> pd.DataFrame:
    headlines = load_scored_headlines(ticker, limit=100)
    if headlines.empty:
        return frame

    headlines = headlines.copy()
    headlines["published_at"] = pd.to_datetime(headlines["published_at"], errors="coerce")
    if getattr(headlines["published_at"].dt, "tz", None) is not None:
        headlines["published_at"] = headlines["published_at"].dt.tz_localize(None)
    headlines["published_date"] = headlines["published_at"].dt.normalize()
    daily = (
        headlines.groupby("published_date")
        .agg(
            headline_risk_mean=("risk_score", "mean"),
            headline_risk_max=("risk_score", "max"),
            headline_count=("headline", "count"),
            headline_positive_count=("direction", lambda s: int((s == "positive").sum())),
            headline_negative_count=("direction", lambda s: int((s == "negative").sum())),
        )
    )
    enriched = frame.copy()
    enriched.index = pd.to_datetime(enriched.index)
    if enriched.index.tz is not None:
        enriched.index = enriched.index.tz_localize(None)
    enriched.index = enriched.index.normalize()
    enriched = enriched.join(daily, how="left")
    headline_columns = [column for column in enriched.columns if column.startswith("headline_")]
    if headline_columns:
        enriched[headline_columns] = enriched[headline_columns].fillna(0.0)
    return enriched


def _flatten_numeric_dict(frame: pd.DataFrame, prefix: str, payload: dict[str, Any]) -> None:
    for nested_key, nested_value in payload.items():
        key_str = str(nested_key)
        if isinstance(nested_value, (int, float)):
            col_name = _normalize_nested_feature_name(prefix, key_str)
            if col_name not in frame.columns:
                frame[col_name] = float(nested_value)
        elif isinstance(nested_value, dict):
            _flatten_numeric_dict(frame, f"{prefix}_{key_str}", nested_value)


def _normalize_nested_feature_name(prefix: str, nested_key: str) -> str:
    sanitized_prefix = str(prefix).replace(".", "_")
    sanitized_key = str(nested_key).replace(".", "_")
    if sanitized_prefix.startswith("fund_") or sanitized_prefix.startswith("headline_"):
        return f"{sanitized_prefix}_{sanitized_key}"
    return f"fund_{sanitized_prefix}_{sanitized_key}"


def _drop_dead_training_features(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    keep_columns = [column for column in frame.columns if frame[column].nunique(dropna=False) > 1]
    return frame[keep_columns].copy()


def detect_asset_type(ticker: str) -> str:
    ticker = str(ticker).upper().strip()
    if ticker in KNOWN_ETF_TICKERS:
        return "etf"

    history = load_historical_fundamentals(ticker)
    if history is not None and not history.empty:
        return "stock"

    latest = load_latest_fundamentals(ticker)
    numeric_funds = [
        key for key, value in latest.items()
        if key.startswith("fund_") and isinstance(value, (int, float)) and value not in (None, 0, 0.0)
    ]
    # If the ticker only has bare snapshot metrics and no filing history, treat it as ETF-like.
    if len(numeric_funds) <= 3:
        return "etf"
    return "stock"


def _store_layer2_quality_snapshot(ticker: str, frame: pd.DataFrame, as_of_timestamp: str) -> None:
    missing_pct = float(frame.isna().mean().mean()) if not frame.empty else 1.0
    zero_variance_features = int((frame.nunique(dropna=False) <= 1).sum()) if not frame.empty else 0
    fundamental_columns = [column for column in frame.columns if column.startswith("fund_")]
    headline_columns = [column for column in frame.columns if column.startswith("headline_")]
    source_quality = load_latest_data_quality_snapshot(ticker, stage="layer1")

    metrics = {
        "feature_rows": int(len(frame)),
        "feature_columns": int(len(frame.columns)),
        "feature_missing_pct": missing_pct,
        "zero_variance_features": zero_variance_features,
        "fundamental_feature_columns": len(fundamental_columns),
        "headline_feature_columns": len(headline_columns),
    }
    completeness_parts = [
        min(metrics["feature_columns"] / 30.0, 1.0),
        1.0 - min(metrics["feature_missing_pct"], 1.0),
        1.0 - min(zero_variance_features / max(len(frame.columns), 1), 1.0),
    ]
    completeness_score = round(sum(completeness_parts) / len(completeness_parts), 4)
    store_data_quality_snapshot(
        ticker=ticker,
        as_of_timestamp=as_of_timestamp,
        stage="layer2_features",
        metrics=metrics,
        source_summary=source_quality.get("source_summary", {}),
        completeness_score=completeness_score,
    )
