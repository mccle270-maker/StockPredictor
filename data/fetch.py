"""Data collection entry points for prices, fundamentals, and headlines."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from data.cache import (
    store_historical_fundamentals,
    store_data_quality_snapshot,
    store_fundamentals,
    store_macro_history,
    store_price_history,
    store_scored_headlines,
)
from data.score_headlines import score_headlines
from src.data.aggregator import fetch_earnings_warning, fetch_fundamentals, fetch_historical_fundamentals, fetch_news, fetch_prices, fetch_sentiment
from src.data.fundamentals import get_fundamental_features
from src.data.macro import get_macro_df
from src.data.news import get_news_for_ticker


def fetch_price_data(ticker: str, period: str = "1y"):
    history = fetch_prices(ticker, period=period, interval="1d", use_cache=False)
    if history is not None and not history.empty and not getattr(history, "attrs", {}).get("source"):
        history.attrs["source"] = "provider_chain"
    if history is not None and not history.empty:
        store_price_history(ticker, history)
    return history


def fetch_fundamentals_data(ticker: str) -> dict[str, Any]:
    price_history = fetch_prices(ticker, period="2y", interval="1d", use_cache=False)
    payload = {}
    provider_payload = fetch_fundamentals(ticker, price_history=price_history, use_cache=False) or {}
    legacy_payload = get_fundamental_features(ticker) or {}
    for source in (provider_payload, legacy_payload):
        for key, value in source.items():
            if key not in payload or payload.get(key) in (None, 0, 0.0, ""):
                payload[key] = value
    earnings_warning = fetch_earnings_warning(ticker)
    if earnings_warning:
        payload["earnings_warning"] = earnings_warning
    sentiment = fetch_sentiment(ticker)
    if sentiment:
        payload["sentiment_snapshot"] = sentiment
    as_of_date = datetime.utcnow().date().isoformat()
    earnings_date = payload.get("earnings_date")
    store_fundamentals(ticker, payload, as_of_date=as_of_date, earnings_date=earnings_date)
    return payload


def fetch_historical_fundamentals_data(ticker: str) -> int:
    rows = fetch_historical_fundamentals(ticker)
    return store_historical_fundamentals(ticker, rows)


def fetch_headline_data(ticker: str, limit: int = 25) -> list[dict[str, Any]]:
    articles = fetch_news(ticker, days=14, limit=limit, use_cache=False) or []
    if not articles:
        articles = get_news_for_ticker(ticker, limit=limit) or []
        for article in articles:
            article.setdefault("provider", "legacy_news")
    scored = score_headlines(ticker, articles)
    sentiment = fetch_sentiment(ticker)
    if sentiment:
        for article in scored:
            if article.get("sentiment") in (None, ""):
                article["sentiment"] = sentiment.get("sentiment_score") or sentiment.get("buzz") or sentiment.get("companyNewsScore")
    store_scored_headlines(ticker, scored)
    return scored


def fetch_macro_data(period: str = "1y"):
    macro = get_macro_df(period=period)
    if macro is not None and not macro.empty:
        store_macro_history(macro)
    return macro


def refresh_ticker_dataset(ticker: str, period: str = "1y", headline_limit: int = 25) -> dict[str, Any]:
    dataset = {
        "ticker": ticker.upper(),
        "prices": fetch_price_data(ticker, period=period),
        "fundamentals": fetch_fundamentals_data(ticker),
        "historical_fundamentals_rows": fetch_historical_fundamentals_data(ticker),
        "headlines": fetch_headline_data(ticker, limit=headline_limit),
    }
    _store_layer1_quality_snapshot(dataset)
    return dataset


def refresh_universe(tickers: list[str], period: str = "1y", headline_limit: int = 25) -> list[dict[str, Any]]:
    fetch_macro_data(period=period)
    return [refresh_ticker_dataset(ticker, period=period, headline_limit=headline_limit) for ticker in tickers]


def _store_layer1_quality_snapshot(dataset: dict[str, Any]) -> None:
    ticker = dataset["ticker"]
    prices = dataset.get("prices")
    fundamentals = dataset.get("fundamentals") or {}
    headlines = dataset.get("headlines") or []
    as_of_timestamp = datetime.utcnow().isoformat()

    numeric_fundamentals = {
        key: value for key, value in fundamentals.items()
        if key.startswith("fund_") and isinstance(value, (int, float)) and value not in (0, 0.0)
    }
    headline_providers = sorted({str(item.get("provider") or item.get("source") or "unknown") for item in headlines})
    price_source = None
    if prices is not None:
        price_source = getattr(prices, "attrs", {}).get("source")

    metrics = {
        "price_rows": int(0 if prices is None else len(prices)),
        "price_start": None if prices is None or prices.empty else str(prices.index.min()),
        "price_end": None if prices is None or prices.empty else str(prices.index.max()),
        "fundamental_numeric_fields": len(numeric_fundamentals),
        "fundamental_total_fields": len([key for key in fundamentals.keys() if key.startswith("fund_")]),
        "headline_count": len(headlines),
        "headline_provider_count": len(headline_providers),
        "headline_with_sentiment": sum(1 for item in headlines if item.get("sentiment") not in (None, "")),
    }
    completeness_parts = [
        min(metrics["price_rows"] / 400.0, 1.0),
        min(metrics["fundamental_numeric_fields"] / 8.0, 1.0),
        min(metrics["headline_count"] / 10.0, 1.0),
    ]
    completeness_score = round(sum(completeness_parts) / len(completeness_parts), 4)
    source_summary = {
        "price_source": price_source or "unknown",
        "fundamental_sources": fundamentals.get("_sources", []),
        "headline_sources": headline_providers,
    }
    store_data_quality_snapshot(
        ticker=ticker,
        as_of_timestamp=as_of_timestamp,
        stage="layer1",
        metrics=metrics,
        source_summary=source_summary,
        completeness_score=completeness_score,
    )
