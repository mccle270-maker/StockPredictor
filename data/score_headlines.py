"""Headline scoring utilities for news risk, direction, and significance tagging."""

from __future__ import annotations

from typing import Any


POSITIVE_KEYWORDS = {
    "upgrade", "beats", "surge", "growth", "buyback", "record", "bullish", "expands", "wins",
    "raised", "outperform", "beat", "raised guidance", "dividend increase", "strong demand",
}
NEGATIVE_KEYWORDS = {
    "downgrade", "misses", "lawsuit", "fraud", "probe", "cuts", "layoffs", "recall", "bankruptcy",
    "missed", "below expectations", "warning", "loss", "defaulted", "subpoena", "fine", "penalty",
}
HIGH_RISK_KEYWORDS = {
    "earnings", "guidance", "merger", "acquisition", "investigation", "sec", "ceo", "recall", "tariff",
}

# Keywords that mark a headline as a major market-moving event.
# Articles matching at least one of these are flagged is_major=True and
# given a minimum risk_score of 6 regardless of other scoring.
MAJOR_EVENT_KEYWORDS = {
    # Corporate actions
    "merger", "acquisition", "acquires", "takeover", "buyout", "spac",
    "ipo", "bankruptcy", "chapter 11", "default", "delisted",
    "ceo resign", "ceo fired", "ceo departure", "leadership change",
    # Financial events
    "earnings miss", "earnings beat", "guidance cut", "guidance raise",
    "dividend cut", "dividend raise", "dividend suspended", "buyback",
    "restatement", "accounting fraud", "sec charges", "doj",
    "shareholder lawsuit", "class action",
    # Regulatory / macro catalysts
    "fda approval", "fda reject", "fda warning", "regulatory approval",
    "antitrust", "sanctions", "tariff", "export ban", "trade war",
    "recall", "plant shutdown", "force majeure",
    # Deal / contract events
    "billion dollar", "multi-billion", "major contract", "strategic partnership",
    "joint venture", "licensing deal",
    # Market-moving macro
    "opec", "fed rate", "interest rate decision", "inflation data",
    "jobs report", "gdp", "recession", "rate cut", "rate hike",
}

# Reputable sources get a +1 risk score bonus — their stories are more likely
# to be market-moving than random financial blogs.
TIER_1_SOURCES = {
    "bloomberg", "reuters", "wsj", "wall street journal", "financial times",
    "ft", "cnbc", "barrons", "barron's", "marketwatch", "seeking alpha",
    "the motley fool", "ap", "associated press",
}

# Minimum risk_score for a headline to be used as a model feature.
# Articles below this are stored in the DB but filtered out during feature
# engineering so routine noise doesn't dilute the signal.
MIN_SIGNAL_RISK_SCORE = 5


def score_headline(article: dict[str, Any]) -> dict[str, Any]:
    title = str(article.get("title") or article.get("headline") or "").strip()
    lowered = title.lower()
    source = str(article.get("source") or article.get("provider") or "").lower()
    sentiment = article.get("sentiment")

    positive_hits = sum(1 for kw in POSITIVE_KEYWORDS if kw in lowered)
    negative_hits = sum(1 for kw in NEGATIVE_KEYWORDS if kw in lowered)
    high_risk_hits = sum(1 for kw in HIGH_RISK_KEYWORDS if kw in lowered)

    # Check if headline matches any major-event keyword
    is_major = any(kw in lowered for kw in MAJOR_EVENT_KEYWORDS)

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
    if any(s in source for s in TIER_1_SOURCES):
        base_risk += 1
    if is_major:
        base_risk = max(base_risk, 6)  # major events floor at 6/10

    scored = dict(article)
    scored["headline"] = title
    scored["direction"] = direction
    scored["risk_score"] = max(1, min(10, base_risk))
    scored["is_major"] = is_major
    return scored


def score_headlines(ticker: str, articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(score_headline(article), ticker=ticker.upper()) for article in articles]


def filter_significant_headlines(
    headlines: list[dict[str, Any]],
    min_risk_score: int = MIN_SIGNAL_RISK_SCORE,
) -> list[dict[str, Any]]:
    """Return only headlines significant enough to use as model features."""
    return [h for h in headlines if float(h.get("risk_score") or 0) >= min_risk_score or h.get("is_major")]
