"""Feature selection utilities: family classification, caps, stability, and reports.

This module contains the pure-logic parts of feature selection (no model training).
The model-fitting steps (permutation importance, incremental OOS gate) live in
models/train.py where they have access to the training infrastructure.

Public API
----------
  classify_feature(name)           -> family string (one of KNOWN_FAMILIES)
  apply_family_caps(ranked, caps)  -> (kept, rejected_with_reasons)
  compute_stability(curr, prev)    -> stability dict
  FeatureSelectionReport           dataclass for reporting
  DEFAULT_FAMILY_CAPS              default per-family feature count limits
  KNOWN_FAMILIES                   frozenset of valid family names
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

_log = logging.getLogger(__name__)


# ── Family definitions ────────────────────────────────────────────────────────

DEFAULT_FAMILY_CAPS: dict[str, int] = {
    "momentum":         3,
    "mean_reversion":   2,
    "volatility":       3,
    "volume_liquidity": 3,
    "relative_strength": 4,
    "fundamentals":     4,
    "macro":            4,
    "news_events":      4,
    "regime":           4,
    "sector_specific":  5,
    "positioning":      2,   # short volume / short interest (features/alt_features.py)
    "analyst":          2,   # upgrades, downgrades, price-target changes
}

KNOWN_FAMILIES: frozenset[str] = frozenset(DEFAULT_FAMILY_CAPS)


# ── Feature → family classifier ───────────────────────────────────────────────

def classify_feature(name: str) -> str:
    """Map a feature column name to one of the 10 canonical families.

    Rules are applied in priority order (most specific first).  The function
    never raises — unknown features fall back to "momentum" since most
    price-derived features are momentum-flavoured.
    """
    n = name.lower()

    # ── Explicit prefix families ──────────────────────────────────────────────
    if n.startswith("fund_"):
        return "fundamentals"
    if n.startswith("headline_"):
        return "news_events"
    if n.startswith("alt_sv_") or n.startswith("alt_si_"):
        return "positioning"
    if n.startswith("alt_an_"):
        return "analyst"
    # GBM features are probabilistic regime signals derived from a GBM model
    if n.startswith("gbm_") or n.startswith("hmm_") or n.startswith("regime_"):
        return "regime"

    # ── Sector ETF-relative (must precede SPY-relative) ───────────────────────
    _sector_keys = (
        "minus_sector", "beta_to_sector", "corr_to_sector",
        "vs_sector", "sector_ret", "sector_momentum",
    )
    if any(k in n for k in _sector_keys):
        return "sector_specific"

    # ── SPY / broad-market relative ───────────────────────────────────────────
    _rel_keys = (
        "minus_spy", "beta_to_spy", "corr_to_spy", "vs_spy",
        "beta_60_spx", "corr_20_spx", "rel_momentum", "rel_strength",
    )
    if any(k in n for k in _rel_keys):
        return "relative_strength"

    # ── Macro / FRED series ───────────────────────────────────────────────────
    _macro_exact = {
        "vix", "t10y", "unrate", "cpi", "oas", "fed_funds",
        "term_spread", "term_spread_2s10s", "vix_term_structure",
    }
    if n in _macro_exact or n.startswith("macro_"):
        return "macro"

    # ── Volume / liquidity (before volatility — vol_spike is volume, not vol) ─
    _vol_liq_keys = ("vol_spike", "vol_zscore", "dollar_volume", "obv")
    if any(k in n for k in _vol_liq_keys) or n in ("mfi", "mfi14"):
        return "volume_liquidity"

    # ── Price volatility ──────────────────────────────────────────────────────
    _volatility_keys = (
        "vol_10d", "vol_20d", "vol_60d", "vol_ratio_",
        "atr", "bb_width", "daily_range", "high_low_ratio",
    )
    if any(k in n for k in _volatility_keys):
        return "volatility"

    # ── Mean reversion ────────────────────────────────────────────────────────
    _mr_keys = (
        "rsi", "bb_pctb", "bb_upper", "bb_lower", "bb_middle",
        "stoch", "williams_r", "cci", "ichimoku", "close_position",
        "willr",
    )
    if any(k in n for k in _mr_keys):
        return "mean_reversion"

    # ── Momentum / trend / price patterns ────────────────────────────────────
    _mom_keys = (
        "ret_", "cumret", "macd", "psar", "adx",
        "bear_streak", "bull_streak", "body_to_range", "momentum",
    )
    if any(k in n for k in _mom_keys):
        return "momentum"

    # Default: most unclassified features are price-derived momentum-ish signals
    return "momentum"


# ── Family caps ───────────────────────────────────────────────────────────────

def apply_family_caps(
    features_ranked: list[str],
    caps: dict[str, int],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Apply per-family caps to an already-ranked feature list.

    Parameters
    ----------
    features_ranked : features in descending importance order.
    caps : max allowed per family (falls back to DEFAULT_FAMILY_CAPS for missing keys).

    Returns
    -------
    kept   : features that pass all caps (order preserved).
    rejected : list of {feature, reason, family, cap} dicts for capped features.
    """
    effective_caps = {**DEFAULT_FAMILY_CAPS, **caps}
    family_counts: dict[str, int] = {}
    kept: list[str] = []
    rejected: list[dict[str, Any]] = []

    for feat in features_ranked:
        family = classify_feature(feat)
        cap = effective_caps.get(family, 999)
        count = family_counts.get(family, 0)
        if count < cap:
            kept.append(feat)
            family_counts[family] = count + 1
        else:
            rejected.append({
                "feature": feat,
                "reason": "family_cap",
                "family": family,
                "cap": cap,
            })

    return kept, rejected


# ── Week-over-week stability ──────────────────────────────────────────────────

def compute_stability(
    selected: list[str],
    previous_selected: list[str] | None,
) -> dict[str, Any]:
    """Compare current feature set to a prior model's feature set.

    Returns a dict with stability metrics, or ``{"previous_available": False}``
    when no prior model exists.
    """
    if not previous_selected:
        return {"previous_available": False}

    curr_set = set(selected)
    prev_set = set(previous_selected)
    retained = sorted(curr_set & prev_set)
    added    = sorted(curr_set - prev_set)
    removed  = sorted(prev_set - curr_set)
    n_prev = max(len(prev_set), 1)

    return {
        "previous_available": True,
        "stability_pct": round(len(retained) / n_prev, 4),
        "n_retained": len(retained),
        "n_added": len(added),
        "n_removed": len(removed),
        "retained": retained,
        "added": added,
        "removed": removed,
    }


# ── Feature selection report ──────────────────────────────────────────────────

@dataclass
class FeatureSelectionReport:
    """Comprehensive per-ticker feature selection outcome."""

    ticker: str
    selected_features: list[str]
    rejected_features: list[dict[str, Any]]   # [{feature, reason, ...}]
    family_counts: dict[str, int]
    family_caps_applied: dict[str, int]
    score_by_feature_count: list[dict[str, Any]]  # [{n_features, score, improvement}]
    stability: dict[str, Any]

    # Pipeline stage dropout counts
    n_correlation_pruned: int = 0
    n_low_gain_pruned: int = 0
    n_cap_pruned: int = 0
    n_oos_pruned: int = 0

    final_feature_count: int = 0
    warning: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for storage in the model bundle."""
        return {
            "ticker": self.ticker,
            "approved_features": self.selected_features,
            "rejected_features": self.rejected_features,
            "family_counts": self.family_counts,
            "family_caps_applied": self.family_caps_applied,
            "score_by_feature_count": self.score_by_feature_count,
            "stability": self.stability,
            "n_correlation_pruned": self.n_correlation_pruned,
            "n_low_gain_pruned": self.n_low_gain_pruned,
            "n_cap_pruned": self.n_cap_pruned,
            "n_oos_pruned": self.n_oos_pruned,
            "final_feature_count": self.final_feature_count,
            "warning": self.warning,
        }


def build_report(
    *,
    ticker: str,
    selected: list[str],
    rejected: list[dict[str, Any]],
    score_trace: list[dict[str, Any]],
    stability: dict[str, Any],
    n_correlation_pruned: int = 0,
    n_low_gain_pruned: int = 0,
    n_cap_pruned: int = 0,
    n_oos_pruned: int = 0,
    caps: dict[str, int] | None = None,
    min_features: int = 6,
) -> FeatureSelectionReport:
    """Assemble a FeatureSelectionReport from the selection pipeline outputs."""
    effective_caps = {**DEFAULT_FAMILY_CAPS, **(caps or {})}
    family_counts: dict[str, int] = {}
    for feat in selected:
        fam = classify_feature(feat)
        family_counts[fam] = family_counts.get(fam, 0) + 1

    n_final = len(selected)
    warning: str | None = None
    if n_final < min_features:
        warning = (
            f"Only {n_final} features survived selection (min_features={min_features}). "
            "Consider relaxing family caps or OOS improvement threshold."
        )
        _log.warning("[%s] %s", ticker, warning)

    return FeatureSelectionReport(
        ticker=ticker,
        selected_features=selected,
        rejected_features=rejected,
        family_counts=family_counts,
        family_caps_applied=effective_caps,
        score_by_feature_count=score_trace,
        stability=stability,
        n_correlation_pruned=n_correlation_pruned,
        n_low_gain_pruned=n_low_gain_pruned,
        n_cap_pruned=n_cap_pruned,
        n_oos_pruned=n_oos_pruned,
        final_feature_count=n_final,
        warning=warning,
    )
