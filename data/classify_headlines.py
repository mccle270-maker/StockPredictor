"""Claude-powered headline classification with DB caching.

Each headline is classified into one of five tiers:
  major_corporate  — earnings surprises, M&A, CEO changes, SEC, FDA
  major_macro      — Fed, inflation, trade war, OPEC, geopolitical
  sector_relevant  — sector-wide news but not single-company
  routine          — analyst upgrades, minor contract wins, normal filings
  noise            — press releases, fluff, irrelevant content

Results are cached by SHA-256 of the lowercase headline text so the same
headline is never sent to the API twice.  If ANTHROPIC_API_KEY is not set,
the module silently skips classification and returns None.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

from data.db import connect, initialize_schema

_log = logging.getLogger(__name__)

VALID_CLASSIFICATIONS = {
    "major_corporate",
    "major_macro",
    "sector_relevant",
    "routine",
    "noise",
}

_BATCH_PROMPT = """\
You are a financial news classifier. For each headline below, return exactly one classification label:

  major_corporate  — earnings beats/misses, M&A announcements, CEO changes, SEC charges,
                     FDA approvals/rejections, dividends cuts/raises, stock buybacks,
                     bankruptcy, restatements, major lawsuits, product recalls
  major_macro      — Federal Reserve decisions, inflation/CPI/PPI data, jobs reports,
                     GDP releases, OPEC supply decisions, geopolitical crises,
                     trade war escalations, sanctions, Treasury auctions
  sector_relevant  — news that moves an entire industry sector but not one company
                     (e.g. "chip demand recovering across the board", "oil prices surge")
  routine          — analyst price-target changes, minor contract wins, normal product
                     launches, quarterly outlooks, routine filings, small partnerships
  noise            — press releases, sponsored content, market recaps, opinion pieces,
                     unrelated news accidentally tagged to a ticker

Return ONLY valid JSON in this exact format (no markdown, no extra text):
{"results": [{"headline": "<headline text>", "type": "<label>", "reason": "<10-20 words why>"}]}

Headlines to classify:
"""

_RISK_OVERRIDE: dict[str, int] = {
    "major_corporate": 8,
    "major_macro": 7,
    "sector_relevant": 6,
    "routine": 4,
    "noise": 2,
}


def _headline_hash(headline: str) -> str:
    return hashlib.sha256(headline.strip().lower().encode()).hexdigest()


def _load_cached_classification(headline_hash: str) -> dict[str, Any] | None:
    initialize_schema()
    with connect() as conn:
        row = conn.execute(
            "SELECT classification, reason FROM headline_classifications WHERE headline_hash = ?",
            (headline_hash,),
        ).fetchone()
    if row:
        return {"classification": row["classification"], "reason": row["reason"]}
    return None


def _store_classification(headline: str, headline_hash: str, classification: str, reason: str, model: str) -> None:
    initialize_schema()
    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO headline_classifications
            (headline_hash, headline, classification, reason, model_used)
            VALUES (?, ?, ?, ?, ?)
            """,
            (headline_hash, headline[:500], classification, reason[:300], model),
        )


def classify_headlines_batch(headlines: list[str]) -> dict[str, dict[str, str]]:
    """Classify a batch of headline strings, using DB cache where available.

    Returns a dict mapping headline text → {"classification": ..., "reason": ...}.
    Headlines with cached results skip the API call.  If the API is unavailable,
    uncached headlines are returned with classification=None.
    """
    if not headlines:
        return {}

    results: dict[str, dict[str, str]] = {}
    uncached: list[str] = []

    for h in headlines:
        cached = _load_cached_classification(_headline_hash(h))
        if cached:
            results[h] = cached
        else:
            uncached.append(h)

    if not uncached:
        return results

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        try:
            from src.config import get_api_key
            api_key = get_api_key("ANTHROPIC_API_KEY")
        except Exception:
            pass

    if not api_key:
        _log.debug("ANTHROPIC_API_KEY not set — skipping Claude classification for %d headlines", len(uncached))
        for h in uncached:
            results[h] = {"classification": None, "reason": None}
        return results

    try:
        import anthropic
    except ImportError:
        _log.warning("anthropic SDK not installed — skipping Claude classification")
        for h in uncached:
            results[h] = {"classification": None, "reason": None}
        return results

    # Process in chunks of 20 to stay within token limits
    chunk_size = 20
    model_id = "claude-haiku-4-5-20251001"

    client = anthropic.Anthropic(api_key=api_key)

    for chunk_start in range(0, len(uncached), chunk_size):
        chunk = uncached[chunk_start:chunk_start + chunk_size]
        numbered = "\n".join(f"{i+1}. {h}" for i, h in enumerate(chunk))
        prompt = _BATCH_PROMPT + numbered

        try:
            response = client.messages.create(
                model=model_id,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
            parsed = json.loads(raw)
            api_results = parsed.get("results", [])

            for item in api_results:
                headline_text = item.get("headline", "")
                classification = item.get("type", "routine")
                reason = item.get("reason", "")

                if classification not in VALID_CLASSIFICATIONS:
                    classification = "routine"

                # Match back to original headline text (Claude may truncate or rephrase)
                matched = _best_match(headline_text, chunk)
                if matched:
                    h_hash = _headline_hash(matched)
                    _store_classification(matched, h_hash, classification, reason, model_id)
                    results[matched] = {"classification": classification, "reason": reason}

            # Any in the chunk that weren't matched get default
            for h in chunk:
                if h not in results:
                    results[h] = {"classification": "routine", "reason": "unmatched"}

        except Exception as exc:
            _log.warning("Claude classification failed for batch: %s", exc)
            for h in chunk:
                if h not in results:
                    results[h] = {"classification": None, "reason": None}

    return results


def _best_match(candidate: str, options: list[str]) -> str | None:
    """Find the closest match for a candidate string in options (case-insensitive prefix)."""
    candidate_lower = candidate.lower().strip()
    for opt in options:
        if opt.lower().strip().startswith(candidate_lower[:40]) or candidate_lower.startswith(opt.lower().strip()[:40]):
            return opt
    # Fallback: match by longest common prefix length
    best, best_score = None, 0
    for opt in options:
        common = sum(a == b for a, b in zip(candidate_lower, opt.lower()))
        if common > best_score:
            best_score = common
            best = opt
    return best if best_score > 10 else None


def enrich_scored_articles(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add claude_classification field and adjust risk_score/is_major for a batch of articles.

    Safe to call when ANTHROPIC_API_KEY is absent — returns articles unchanged in that case.
    """
    headlines = [
        str(a.get("headline") or a.get("title") or "")
        for a in articles
    ]
    classifications = classify_headlines_batch([h for h in headlines if h])

    enriched = []
    for article, headline in zip(articles, headlines):
        row = dict(article)
        result = classifications.get(headline, {})
        classification = result.get("classification")
        row["claude_classification"] = classification

        if classification:
            override_risk = _RISK_OVERRIDE.get(classification)
            if override_risk is not None:
                # Only upgrade risk score, never downgrade below keyword score
                # Exception: noise classification caps at its floor
                if classification == "noise":
                    row["risk_score"] = min(int(row.get("risk_score", 5)), _RISK_OVERRIDE["noise"])
                    row["is_major"] = False
                else:
                    row["risk_score"] = max(int(row.get("risk_score", 3)), override_risk)
                    if classification in ("major_corporate", "major_macro"):
                        row["is_major"] = True

        enriched.append(row)
    return enriched
