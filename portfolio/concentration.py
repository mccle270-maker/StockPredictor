"""Portfolio-level sector concentration controls.

Entry point
-----------
    adjusted_frame, report = apply_concentration_controls(frame, capital, ...)

Gates (applied in this order)
------------------------------
1. max_names_per_sector    — drop weakest names when a sector has too many positions
2. correlation_dedup       — within correlated ticker clusters, keep highest-conviction per side
3. max_single_position_pct — cap any individual position
4. max_sector_exposure_pct — scale down positions in over-weight sectors
5. max_net_beta            — scale portfolio if directional beta exceeds limit
6. max_gross_exposure      — scale portfolio if gross leverage exceeds limit

Every adjustment is recorded in ConcentrationReport.adjustments and logged.
Weights (target_weight) and capital_allocation are recomputed at the end.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

_log = logging.getLogger(__name__)


# ── Sector lookup helper ───────────────────────────────────────────────────────

def _sector_of(ticker: str) -> str:
    try:
        from data.sectors import TICKER_TO_SECTOR
        return TICKER_TO_SECTOR.get(str(ticker).upper(), "unknown")
    except Exception:
        return "unknown"


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class SectorExposure:
    sector: str
    long_weight: float
    short_weight: float
    gross_weight: float
    net_weight: float
    n_longs: int
    n_shorts: int
    tickers_long: list[str]
    tickers_short: list[str]


@dataclass
class PortfolioMetrics:
    long_exposure: float
    short_exposure: float
    gross_exposure: float
    net_exposure: float
    net_beta: float
    sectors: dict[str, SectorExposure]
    correlation_clusters: list[list[str]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "long_exposure": round(self.long_exposure, 4),
            "short_exposure": round(self.short_exposure, 4),
            "gross_exposure": round(self.gross_exposure, 4),
            "net_exposure": round(self.net_exposure, 4),
            "net_beta": round(self.net_beta, 4),
            "sectors": {
                s: {
                    "long_weight": round(e.long_weight, 4),
                    "short_weight": round(e.short_weight, 4),
                    "gross_weight": round(e.gross_weight, 4),
                    "net_weight": round(e.net_weight, 4),
                    "n_longs": e.n_longs,
                    "n_shorts": e.n_shorts,
                    "tickers_long": e.tickers_long,
                    "tickers_short": e.tickers_short,
                }
                for s, e in self.sectors.items()
            },
            "correlation_clusters": self.correlation_clusters,
        }


@dataclass
class ConcentrationAdjustment:
    ticker: str
    gate: str
    reason: str
    old_weight: float
    new_weight: float
    old_action: str
    new_action: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "gate": self.gate,
            "reason": self.reason,
            "old_weight": round(self.old_weight, 4),
            "new_weight": round(self.new_weight, 4),
            "old_action": self.old_action,
            "new_action": self.new_action,
        }


@dataclass
class ConcentrationReport:
    metrics_before: PortfolioMetrics
    metrics_after: PortfolioMetrics
    adjustments: list[ConcentrationAdjustment] = field(default_factory=list)
    tickers_dropped: list[str] = field(default_factory=list)
    tickers_scaled: list[str] = field(default_factory=list)
    gates_triggered: list[str] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "before": self.metrics_before.as_dict(),
            "after": self.metrics_after.as_dict(),
            "gates_triggered": self.gates_triggered,
            "n_adjustments": len(self.adjustments),
            "tickers_dropped": self.tickers_dropped,
            "tickers_scaled": self.tickers_scaled,
            "adjustments": [a.as_dict() for a in self.adjustments],
        }


# ── Metrics computation ────────────────────────────────────────────────────────

def compute_portfolio_metrics(
    frame: pd.DataFrame,
    correlation_clusters: list[list[str]] | None = None,
) -> PortfolioMetrics:
    """Compute full portfolio exposure metrics from the current frame."""
    active = frame[frame["action"].isin({"Buy", "Short"})].copy()

    long_rows  = active[active["action"] == "Buy"]
    short_rows = active[active["action"] == "Short"]
    long_exp  = float(long_rows["target_weight"].abs().sum())
    short_exp = float(short_rows["target_weight"].abs().sum())

    # Net beta: sum(weight * sign * beta) — beta defaults to 1.0 if not available
    net_beta = 0.0
    for _, row in active.iterrows():
        beta = _extract_beta(row)
        sign = 1.0 if row["action"] == "Buy" else -1.0
        net_beta += float(row.get("target_weight") or 0.0) * sign * beta

    # Per-sector breakdown
    sectors: dict[str, SectorExposure] = {}
    for _, row in active.iterrows():
        ticker = str(row["ticker"]).upper()
        sector = _sector_of(ticker)
        w = float(row.get("target_weight") or 0.0)
        is_long = row["action"] == "Buy"

        if sector not in sectors:
            sectors[sector] = SectorExposure(
                sector=sector,
                long_weight=0.0, short_weight=0.0,
                gross_weight=0.0, net_weight=0.0,
                n_longs=0, n_shorts=0,
                tickers_long=[], tickers_short=[],
            )
        exp = sectors[sector]
        if is_long:
            exp.long_weight += w
            exp.n_longs += 1
            exp.tickers_long.append(ticker)
        else:
            exp.short_weight += abs(w)
            exp.n_shorts += 1
            exp.tickers_short.append(ticker)

    for exp in sectors.values():
        exp.gross_weight = exp.long_weight + exp.short_weight
        exp.net_weight   = exp.long_weight - exp.short_weight

    return PortfolioMetrics(
        long_exposure=long_exp,
        short_exposure=short_exp,
        gross_exposure=long_exp + short_exp,
        net_exposure=long_exp - short_exp,
        net_beta=net_beta,
        sectors=sectors,
        correlation_clusters=correlation_clusters or [],
    )


def build_correlation_clusters(
    tickers: list[str],
    threshold: float = 0.80,
    lookback_days: int = 60,
) -> list[list[str]]:
    """Group tickers that have pairwise return correlation above threshold.

    Loads price history from the local cache.  Falls back to [] on any error.
    Returns a list of clusters; each cluster is a list of correlated tickers.
    Singletons (no highly-correlated pair) are omitted.
    """
    if len(tickers) < 2:
        return []
    try:
        from data.cache import load_price_history
        series: dict[str, pd.Series] = {}
        for t in tickers:
            df = load_price_history(t)
            if df.empty or "Close" not in df.columns:
                continue
            close = pd.to_numeric(df["Close"], errors="coerce").dropna()
            close.index = pd.to_datetime(close.index)
            series[t] = close.pct_change().dropna().iloc[-lookback_days:]

        if len(series) < 2:
            return []

        aligned = pd.DataFrame(series).dropna(how="all")
        if aligned.shape[0] < 10 or aligned.shape[1] < 2:
            return []

        corr = aligned.corr()
        cols = list(corr.columns)

        # Greedy cluster building: for each ticker, group with all tickers
        # that exceed the threshold (Union-Find style)
        parent: dict[str, str] = {t: t for t in cols}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: str, y: str) -> None:
            parent[find(x)] = find(y)

        for i, t1 in enumerate(cols):
            for t2 in cols[i + 1:]:
                if abs(corr.loc[t1, t2]) >= threshold:
                    union(t1, t2)

        cluster_map: dict[str, list[str]] = {}
        for t in cols:
            root = find(t)
            cluster_map.setdefault(root, []).append(t)

        # Only return clusters with 2+ members
        return [sorted(members) for members in cluster_map.values() if len(members) >= 2]

    except Exception as exc:
        _log.debug("Correlation cluster build failed: %s", exc)
        return []


# ── Main entry point ──────────────────────────────────────────────────────────

def apply_concentration_controls(
    frame: pd.DataFrame,
    capital: float,
    *,
    max_sector_exposure_pct: float = 0.40,
    max_names_per_sector: int = 5,
    max_single_position_pct: float = 0.35,
    max_gross_exposure: float = 1.0,
    max_net_beta: float = 0.80,
    correlation_threshold: float = 0.80,
    enable_correlation_filter: bool = True,
) -> tuple[pd.DataFrame, ConcentrationReport]:
    """Apply all concentration gates. Returns adjusted frame and report."""
    frame = frame.copy()
    adjustments: list[ConcentrationAdjustment] = []
    gates_triggered: list[str] = []

    # Build correlation clusters upfront (optional — skipped if cache unavailable)
    active_tickers = frame[frame["action"].isin({"Buy", "Short"})]["ticker"].tolist()
    clusters = (
        build_correlation_clusters(active_tickers, threshold=correlation_threshold)
        if enable_correlation_filter and len(active_tickers) >= 2
        else []
    )

    metrics_before = compute_portfolio_metrics(frame, clusters)

    # ── Gate 1: max names per sector ─────────────────────────────────────────
    for sector, exp in metrics_before.sectors.items():
        for side, tickers in (("long", exp.tickers_long), ("short", exp.tickers_short)):
            limit = max_names_per_sector
            if len(tickers) <= limit:
                continue
            gates_triggered.append(f"max_names_per_sector:{sector}:{side}")
            # Sort by confidence ascending — drop the weakest names
            side_rows = frame[
                frame["ticker"].isin(tickers) & (frame["action"] == ("Buy" if side == "long" else "Short"))
            ].sort_values("confidence_score", ascending=True)
            to_drop = side_rows.iloc[: len(tickers) - limit]["ticker"].tolist()
            for ticker in to_drop:
                mask = frame["ticker"] == ticker
                old_w = float(frame.loc[mask, "target_weight"].values[0])
                old_a = frame.loc[mask, "action"].values[0]
                frame.loc[mask, "action"] = "Hold"
                frame.loc[mask, "conviction"] = 0.0
                adj = ConcentrationAdjustment(
                    ticker=ticker, gate="max_names_per_sector",
                    reason=f"sector={sector} side={side} has {len(tickers)} names > limit {limit}",
                    old_weight=old_w, new_weight=0.0,
                    old_action=old_a, new_action="Hold",
                )
                adjustments.append(adj)
                _log.info("[concentration] %s → Hold: %s", ticker, adj.reason)

    _renormalize(frame)

    # ── Gate 2: correlation deduplication ────────────────────────────────────
    if clusters:
        for cluster in clusters:
            for side_action in ("Buy", "Short"):
                cluster_rows = frame[
                    frame["ticker"].isin(cluster) & (frame["action"] == side_action)
                ].sort_values("conviction", ascending=False)
                if len(cluster_rows) < 2:
                    continue
                gates_triggered.append(f"correlation_dedup:{':'.join(sorted(cluster))}:{side_action}")
                # Keep highest conviction, downgrade the rest
                keeper = cluster_rows.iloc[0]["ticker"]
                for ticker in cluster_rows.iloc[1:]["ticker"].tolist():
                    mask = frame["ticker"] == ticker
                    old_w = float(frame.loc[mask, "target_weight"].values[0])
                    old_a = frame.loc[mask, "action"].values[0]
                    frame.loc[mask, "action"] = "Hold"
                    frame.loc[mask, "conviction"] = 0.0
                    adj = ConcentrationAdjustment(
                        ticker=ticker, gate="correlation_dedup",
                        reason=f"correlated >{correlation_threshold:.0%} with {keeper} (same {side_action} side)",
                        old_weight=old_w, new_weight=0.0,
                        old_action=old_a, new_action="Hold",
                    )
                    adjustments.append(adj)
                    _log.info("[concentration] %s → Hold: %s", ticker, adj.reason)

    _renormalize(frame)

    # ── Gate 3: max single position ───────────────────────────────────────────
    # Iterate up to 5 times — with multiple simultaneous violators, one pass
    # may not converge.
    for _sp_pass in range(5):
        active_mask = frame["action"].isin({"Buy", "Short"})
        over_single = frame[active_mask & (frame["target_weight"] > max_single_position_pct)]
        if over_single.empty:
            break
        if _sp_pass == 0:
            gates_triggered.append("max_single_position_pct")
        for _, row in over_single.iterrows():
            ticker = row["ticker"]
            old_w = float(row["target_weight"])
            mask = frame["ticker"] == ticker
            # After renorm, weight_A = conviction_A / total_conviction.
            # We want weight_A = cap, so conviction_A = cap * other_sum / (1 - cap)
            # where other_sum = sum of all other active convictions.
            other_sum = float(
                frame.loc[active_mask & (frame["ticker"] != ticker), "conviction"].sum()
            )
            denom = 1.0 - max_single_position_pct
            new_conviction = (
                max_single_position_pct * other_sum / denom
                if denom > 1e-9 and other_sum > 1e-9
                else max_single_position_pct
            )
            frame.loc[mask, "conviction"] = new_conviction
            adj = ConcentrationAdjustment(
                ticker=ticker, gate="max_single_position_pct",
                reason=f"weight {old_w:.1%} > single-position cap {max_single_position_pct:.1%}",
                old_weight=old_w, new_weight=max_single_position_pct,
                old_action=row["action"], new_action=row["action"],
            )
            adjustments.append(adj)
            _log.info("[concentration] scaled %s: %s", ticker, adj.reason)
        _renormalize(frame)

    # ── Gate 4: max sector gross exposure ─────────────────────────────────────
    # Iterate up to 3 times to handle cascading effects when multiple sectors
    # are simultaneously over limit.
    for _pass in range(3):
        interim_metrics = compute_portfolio_metrics(frame)
        sector_violated = {
            s: exp for s, exp in interim_metrics.sectors.items()
            if exp.gross_weight > max_sector_exposure_pct + 1e-6
        }
        if not sector_violated:
            break

        for sector, exp in sorted(sector_violated.items(), key=lambda x: -x[1].gross_weight):
            gates_triggered.append(f"max_sector_exposure:{sector}")
            gross = exp.gross_weight
            scale = max_sector_exposure_pct / gross
            non_sector_weight = 1.0 - gross

            # Scale sector positions down
            sector_tickers = exp.tickers_long + exp.tickers_short
            for ticker in sector_tickers:
                mask = frame["ticker"] == ticker
                if frame.loc[mask, "action"].values[0] not in {"Buy", "Short"}:
                    continue
                old_w = float(frame.loc[mask, "target_weight"].values[0])
                new_w = old_w * scale
                frame.loc[mask, "conviction"] *= scale
                adj = ConcentrationAdjustment(
                    ticker=ticker, gate="max_sector_exposure",
                    reason=f"sector={sector} gross={gross:.1%} > cap {max_sector_exposure_pct:.1%}",
                    old_weight=old_w, new_weight=new_w,
                    old_action=frame.loc[mask, "action"].values[0],
                    new_action=frame.loc[mask, "action"].values[0],
                )
                adjustments.append(adj)
                _log.info("[concentration] scaled %s: %s", ticker, adj.reason)

            # Scale non-sector positions up so weights still sum to 1.0
            if non_sector_weight > 1e-6:
                non_sector_scale = (1.0 - max_sector_exposure_pct) / non_sector_weight
                non_sector_mask = (
                    ~frame["ticker"].isin(sector_tickers)
                    & frame["action"].isin({"Buy", "Short"})
                )
                frame.loc[non_sector_mask, "conviction"] *= non_sector_scale

        _renormalize(frame)

    # ── Gate 5: max net beta ──────────────────────────────────────────────────
    # Reduces total portfolio leverage — scale target_weight directly without
    # renormalizing (renorm would push weights back to 1.0 and undo the reduction).
    interim_metrics = compute_portfolio_metrics(frame)
    net_beta = interim_metrics.net_beta
    if abs(net_beta) > max_net_beta + 1e-6 and net_beta != 0.0:
        gates_triggered.append("max_net_beta")
        scale = max_net_beta / abs(net_beta)
        _log.info("[concentration] net_beta=%.3f > limit %.3f — scaling portfolio by %.3f",
                  net_beta, max_net_beta, scale)
        active_mask = frame["action"].isin({"Buy", "Short"})
        for idx, row in frame[active_mask].iterrows():
            ticker = row["ticker"]
            old_w = float(row["target_weight"])
            new_w = old_w * scale
            frame.loc[frame["ticker"] == ticker, "target_weight"] = new_w
            frame.loc[frame["ticker"] == ticker, "conviction"] = new_w
            adjustments.append(ConcentrationAdjustment(
                ticker=ticker, gate="max_net_beta",
                reason=f"portfolio net_beta={net_beta:.3f} > limit {max_net_beta:.3f}",
                old_weight=old_w, new_weight=new_w,
                old_action=row["action"], new_action=row["action"],
            ))

    # ── Gate 6: max gross exposure ────────────────────────────────────────────
    # Reduces total portfolio leverage — same direct-scale approach as gate 5.
    interim_metrics = compute_portfolio_metrics(frame)
    gross = interim_metrics.gross_exposure
    if gross > max_gross_exposure + 1e-6:
        gates_triggered.append("max_gross_exposure")
        scale = max_gross_exposure / gross
        _log.info("[concentration] gross_exposure=%.3f > limit %.3f — scaling by %.3f",
                  gross, max_gross_exposure, scale)
        active_mask = frame["action"].isin({"Buy", "Short"})
        for idx, row in frame[active_mask].iterrows():
            ticker = row["ticker"]
            old_w = float(row["target_weight"])
            new_w = old_w * scale
            frame.loc[frame["ticker"] == ticker, "target_weight"] = new_w
            frame.loc[frame["ticker"] == ticker, "conviction"] = new_w
            adjustments.append(ConcentrationAdjustment(
                ticker=ticker, gate="max_gross_exposure",
                reason=f"gross_exposure={gross:.3f} > limit {max_gross_exposure:.3f}",
                old_weight=old_w, new_weight=new_w,
                old_action=row["action"], new_action=row["action"],
            ))

    # ── Final weight sync ─────────────────────────────────────────────────────
    frame["capital_allocation"] = frame["target_weight"] * float(capital)

    metrics_after = compute_portfolio_metrics(frame)
    tickers_dropped = sorted({a.ticker for a in adjustments if a.new_action == "Hold"})
    tickers_scaled  = sorted({a.ticker for a in adjustments if a.new_action != "Hold"} - set(tickers_dropped))

    report = ConcentrationReport(
        metrics_before=metrics_before,
        metrics_after=metrics_after,
        adjustments=adjustments,
        tickers_dropped=tickers_dropped,
        tickers_scaled=tickers_scaled,
        gates_triggered=sorted(set(gates_triggered)),
    )

    if adjustments:
        _log.info(
            "[concentration] %d adjustment(s): %d dropped, %d scaled. Gates: %s",
            len(adjustments), len(tickers_dropped), len(tickers_scaled),
            ", ".join(report.gates_triggered) or "none",
        )

    return frame, report


# ── Private helpers ───────────────────────────────────────────────────────────

def _renormalize(frame: pd.DataFrame) -> None:
    """Recompute target_weight from conviction in-place. Hold positions get 0."""
    frame.loc[frame["action"] == "Hold", "conviction"] = 0.0
    total = frame["conviction"].sum()
    if total > 0:
        frame["target_weight"] = frame["conviction"] / total
    else:
        frame["target_weight"] = 0.0
    frame.loc[frame["action"] == "Hold", "target_weight"] = 0.0


def _extract_beta(row: pd.Series) -> float:
    """Try to read beta_to_spy_60d from the row or its payload. Default 1.0."""
    # Direct column (from feature vector flattening)
    val = row.get("beta_to_spy_60d")
    if val is not None:
        try:
            return float(val)
        except (TypeError, ValueError):
            pass
    # From nested payload dict
    payload = row.get("payload")
    if isinstance(payload, dict):
        val = payload.get("beta_to_spy_60d")
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return 1.0  # conservative default: treat every position as 1.0 beta
