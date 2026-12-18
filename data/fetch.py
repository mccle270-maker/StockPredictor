"""Data collection entry points for prices, fundamentals, and headlines."""

from __future__ import annotations

import logging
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
from data.sectors import SECTOR_MAP, TICKER_TO_SECTOR, get_all_required_etfs
from src.data.aggregator import fetch_earnings_warning, fetch_fundamentals, fetch_historical_fundamentals, fetch_news, fetch_prices, fetch_sentiment
from src.data.fundamentals import get_fundamental_features
from src.data.macro import get_macro_df
from src.data.news import get_news_for_ticker

_log = logging.getLogger(__name__)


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
    try:
        from data.classify_headlines import enrich_scored_articles
        scored = enrich_scored_articles(scored)
    except Exception as exc:
        _log.debug("Claude headline enrichment skipped: %s", exc)
    store_scored_headlines(ticker, scored)
    return scored


# SECTOR_MAP and TICKER_TO_SECTOR are now imported from data.sectors — the
# single source of truth for all ticker→sector mappings.


def fetch_sector_headlines(sector: str, limit: int = 30) -> list[dict[str, Any]]:
    """Fetch and score headlines for a sector via its ETF proxies.

    Articles are tagged with the sector and stored under a pseudo-ticker
    ``_SECTOR_{SECTOR}`` so they can be loaded in bulk for any ticker
    belonging to that sector.
    """
    cfg = SECTOR_MAP.get(sector)
    if not cfg:
        return []

    pseudo_ticker = f"_SECTOR_{sector.upper()}"
    all_articles: list[dict[str, Any]] = []

    for etf in cfg.get("etfs", []):
        articles = fetch_news(etf, days=14, limit=limit, use_cache=False) or []
        for a in articles:
            a.setdefault("sector", sector)
            a.setdefault("sector_etf", etf)
        all_articles.extend(articles)

    scored = score_headlines(pseudo_ticker, all_articles)
    try:
        from data.classify_headlines import enrich_scored_articles
        scored = enrich_scored_articles(scored)
    except Exception as exc:
        _log.debug("Claude sector headline enrichment skipped: %s", exc)
    # Only keep significant articles (major events or high risk score)
    from data.score_headlines import MIN_SIGNAL_RISK_SCORE
    significant = [
        a for a in scored
        if int(a.get("risk_score") or 0) >= MIN_SIGNAL_RISK_SCORE or a.get("is_major")
    ]
    if significant:
        store_scored_headlines(pseudo_ticker, significant)
    return significant


def refresh_all_sector_headlines() -> dict[str, int]:
    """Refresh sector headlines for all defined sectors. Called by the scheduler."""
    results = {}
    for sector in SECTOR_MAP:
        articles = fetch_sector_headlines(sector)
        results[sector] = len(articles)
    return results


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
        "quarterly_fundamentals_rows": fetch_quarterly_fundamentals(ticker, quarters=8),
        "headlines": fetch_headline_data(ticker, limit=headline_limit),
    }
    _store_layer1_quality_snapshot(dataset)
    return dataset


REFRESH_WORKERS = 5


def refresh_universe(tickers: list[str], period: str = "1y", headline_limit: int = 25) -> list[dict[str, Any]]:
    fetch_macro_data(period=period)
    # Pre-fetch all sector and industry ETF price histories so they are in the
    # DB before feature engineering reads them for beta / relative-return features.
    required_etfs = get_all_required_etfs(tickers)
    wanted = {t.upper() for t in tickers}
    etfs = [e for e in required_etfs if e.upper() not in wanted]

    def _etf(etf: str) -> None:
        try:
            fetch_price_data(etf, period=period)
        except Exception as exc:
            _log.warning("ETF pre-fetch failed for %s: %s", etf, exc)

    # Downloads are mostly network waits, so a few at a time is much faster. Kept
    # small so Yahoo / Finnhub / FMP don't rate-limit us.
    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, min(REFRESH_WORKERS, len(tickers) + len(etfs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_etf, etfs))
        datasets = list(pool.map(
            lambda t: refresh_ticker_dataset(t, period=period, headline_limit=headline_limit), tickers
        ))

    # Short-selling + analyst data (features/alt_features.py). A failure here must
    # never block the price refresh; features fall back to the last stored values.
    try:
        from features.alt_features import alt_features_enabled

        if alt_features_enabled():
            from data.alt_data import refresh_alt_data

            refresh_alt_data(tickers)
    except Exception as exc:
        _log.warning("Alt data refresh failed: %s", exc)
    return datasets


def fetch_quarterly_fundamentals(ticker: str, quarters: int = 8) -> int:
    """Fetch quarterly income statement + earnings data from FMP and store as
    time-series rows in historical_fundamentals.

    Each row is dated to its fiscal quarter end and carries:
      fund_eps_surprise       — (actual - estimate) / |estimate|
      fund_revenue_growth_yoy — revenue YoY growth rate
      fund_gross_margin       — gross profit / revenue
      fund_fcf_yield          — free cash flow / market cap (rough)
      fund_net_margin         — net income / revenue

    These are forward-filled into the daily price frame by _attach_fundamental_features,
    so the model sees the most recent quarterly value at each training date.
    """
    try:
        from config import SETTINGS
        api_key = SETTINGS.broker.alpaca_key  # not used — use FMP key below
    except Exception:
        pass

    try:
        from src.config import FMP_API_KEY
        api_key = FMP_API_KEY
    except Exception:
        api_key = ""

    if not api_key:
        _log.warning("fetch_quarterly_fundamentals: no FMP_API_KEY, skipping %s", ticker)
        return 0

    import requests
    session = requests.Session()
    base = "https://financialmodelingprep.com/stable"
    params = {"symbol": ticker.upper(), "apikey": api_key, "period": "quarter", "limit": quarters}
    rows: list[dict[str, Any]] = []

    try:
        # Income statement — revenue, gross profit, net income, FCF
        inc_resp = session.get(f"{base}/income-statement", params=params, timeout=20)
        inc_data = inc_resp.json() if inc_resp.status_code == 200 else []
        if not isinstance(inc_data, list):
            inc_data = []

        # Earnings surprises
        surp_resp = session.get(f"{base}/earnings-surprises",
                                params={"symbol": ticker.upper(), "apikey": api_key, "limit": quarters},
                                timeout=20)
        surp_data = surp_resp.json() if surp_resp.status_code == 200 else []
        if not isinstance(surp_data, list):
            surp_data = []
        surp_map = {s.get("date") or s.get("fiscalDateEnding", ""): s for s in surp_data}

        # Key metrics for market cap / FCF yield
        km_resp = session.get(f"{base}/key-metrics", params=params, timeout=20)
        km_data = km_resp.json() if km_resp.status_code == 200 else []
        if not isinstance(km_data, list):
            km_data = []
        km_map = {m.get("date", ""): m for m in km_data}

        for i, stmt in enumerate(inc_data):
            date_str = stmt.get("date") or stmt.get("fiscalDateEnding", "")
            if not date_str:
                continue

            revenue = float(stmt.get("revenue") or 0)
            gross_profit = float(stmt.get("grossProfit") or 0)
            net_income = float(stmt.get("netIncome") or 0)
            operating_cf = float(stmt.get("operatingCashFlow") or stmt.get("cashFlowFromOperations") or 0)
            capex = abs(float(stmt.get("capitalExpenditure") or stmt.get("capitalExpenditures") or 0))
            fcf = operating_cf - capex

            # YoY revenue growth — compare to same quarter 1 year ago (4 periods back)
            rev_growth = None
            if i + 4 < len(inc_data):
                prev_rev = float(inc_data[i + 4].get("revenue") or 0)
                if prev_rev != 0:
                    rev_growth = (revenue - prev_rev) / abs(prev_rev)

            # Earnings surprise
            eps_surprise = None
            surp = surp_map.get(date_str)
            if surp:
                actual = float(surp.get("actualEarningResult") or surp.get("actual") or 0)
                est = float(surp.get("estimatedEarning") or surp.get("estimate") or 0)
                if est and est != 0:
                    eps_surprise = (actual - est) / abs(est)

            # FCF yield from key metrics
            km = km_map.get(date_str, {})
            fcf_yield = float(km.get("freeCashFlowYield") or 0) or None
            mktcap = float(km.get("marketCap") or 0)
            if fcf_yield is None and mktcap > 0:
                fcf_yield = fcf / mktcap

            row: dict[str, Any] = {"effective_date": date_str}
            if revenue > 0:
                row["fund_gross_margin"] = gross_profit / revenue
                row["fund_net_margin"] = net_income / revenue
            if rev_growth is not None:
                row["fund_revenue_growth_yoy"] = rev_growth
            if eps_surprise is not None:
                row["fund_eps_surprise"] = eps_surprise
            if fcf_yield is not None:
                row["fund_fcf_yield"] = fcf_yield

            rows.append(row)

    except Exception as exc:
        _log.warning("fetch_quarterly_fundamentals failed for %s: %s", ticker, exc)
        return 0

    if not rows:
        return 0

    stored = store_historical_fundamentals(ticker, rows)
    _log.info("fetch_quarterly_fundamentals: stored %d quarters for %s", stored, ticker)
    return stored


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
