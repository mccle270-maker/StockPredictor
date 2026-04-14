"""Headline scoring utilities for news risk and direction tagging."""

from __future__ import annotations

from typing import Any


POSITIVE_KEYWORDS = {
    "upgrade", "beats", "surge", "growth", "buyback", "record", "bullish", "expands", "wins",
}
NEGATIVE_KEYWORDS = {
    "downgrade", "misses", "lawsuit", "fraud", "probe", "cuts", "layoffs", "recall", "bankruptcy",
}
HIGH_RISK_KEYWORDS = {
    "earnings", "guidance", "merger", "acquisition", "investigation", "sec", "ceo", "recall", "tariff",
}


def score_headline(article: dict[str, Any]) -> dict[str, Any]:
    title = str(article.get("title") or article.get("headline") or "").strip()
    lowered = title.lower()
    sentiment = article.get("sentiment")

    positive_hits = sum(1 for keyword in POSITIVE_KEYWORDS if keyword in lowered)
    negative_hits = sum(1 for keyword in NEGATIVE_KEYWORDS if keyword in lowered)
    high_risk_hits = sum(1 for keyword in HIGH_RISK_KEYWORDS if keyword in lowered)

    if negative_hits > positive_hits:
        direction = "negative"
    elif positive_hits > negative_hits:
        direction = "positive"
    else:
        direction = "neutral"

    if sentiment is not None:
        try:
            sentiment_value = float(sentiment)
            if sentiment_value > 0.15:
                direction = "positive"
            elif sentiment_value < -0.15:
                direction = "negative"
        except Exception:
            sentiment_value = None
    else:
        sentiment_value = None

    base_risk = 3 + high_risk_hits * 2 + negative_hits
    if sentiment_value is not None:
        base_risk += int(min(3, abs(sentiment_value) * 4))

    scored = dict(article)
    scored["headline"] = title
    scored["direction"] = direction
    scored["risk_score"] = max(1, min(10, base_risk))
    return scored


def score_headlines(ticker: str, articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(score_headline(article), ticker=ticker.upper()) for article in articles]
