"""Portfolio recommendation engine built from model inference output."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from config import BASE_DIR
from data.cache import store_strategy_scorecard
from data.db import connect, initialize_schema
from portfolio.concentration import apply_concentration_controls
from portfolio.modes import get_mode_rules

_log = logging.getLogger(__name__)


def generate_portfolio_plan(
    inference_df: pd.DataFrame,
    capital: float,
    mode: str = "Conservative",
    all_horizon_dfs: dict[int, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    if inference_df is None or inference_df.empty:
        return pd.DataFrame(columns=["ticker", "action", "target_weight", "capital_allocation", "rationale"])

    rules = get_mode_rules(mode)
    frame = inference_df.copy()
    frame["confidence_score"] = pd.to_numeric(frame["confidence_score"], errors="coerce").fillna(0.0)
    # Below the mode's confidence bar → Hold (kept, not dropped), so every run is
    # stored and the Portfolio tab shows today's "all cash" instead of an old run.
    _below_bar = frame["confidence_score"] < rules["min_confidence"]

    frame["action"] = frame["predicted_direction"].map({"up": "Buy", "down": "Short"}).fillna("Hold")
    if _below_bar.any():
        frame.loc[_below_bar, "action"] = "Hold"
        frame.loc[_below_bar, "filter_reason"] = f"below_min_confidence_{rules['min_confidence']:.0%}"
    if not rules["allow_shorts"]:
        frame.loc[frame["action"] == "Short", "action"] = "Hold"

    # ── Minimum share price: no positions in sub-$N (penny) stocks ────────────
    # Low-priced stocks swing wildly (e.g. +136% in 3 days), so one can dominate
    # portfolio risk; their options are also thin. Same floor as the peer screen.
    try:
        from config import MIN_PORTFOLIO_PRICE
    except Exception:
        MIN_PORTFOLIO_PRICE = 3.0
    _px = pd.to_numeric(frame.get("last_close"), errors="coerce")
    _penny = frame["ticker"][(_px > 0) & (_px < MIN_PORTFOLIO_PRICE)].tolist()
    if _penny:
        frame.loc[frame["ticker"].isin(_penny), "action"] = "Hold"
        frame.loc[frame["ticker"].isin(_penny), "filter_reason"] = f"price_below_${MIN_PORTFOLIO_PRICE:g}"

    # ── Prediction outside the model's believable range (models/infer.py) ─────
    def _out_of_range(row: pd.Series) -> bool:
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        flag = row.get("prediction_out_of_range")
        if flag is None or flag != flag:
            flag = payload.get("prediction_out_of_range")
        return bool(flag)

    _oor = frame[frame.apply(_out_of_range, axis=1)]["ticker"].tolist()
    if _oor:
        frame.loc[frame["ticker"].isin(_oor), "action"] = "Hold"
        frame.loc[frame["ticker"].isin(_oor), "filter_reason"] = "prediction_out_of_range"

    # ── Exclude tickers where model has demonstrated below-random accuracy ─────
    # Only applied when ≥ 30 scored predictions exist (enough to be statistically meaningful).
    _no_edge = _below_random_tickers(frame["ticker"].tolist())
    if _no_edge:
        frame.loc[frame["ticker"].isin(_no_edge), "action"] = "Hold"
        frame.loc[frame["ticker"].isin(_no_edge), "no_edge_flag"] = True
    else:
        frame["no_edge_flag"] = False

    # ── Earnings blackout: skip tickers with earnings within ±3 calendar days ─
    _blackout = _earnings_blackout_tickers(frame["ticker"].tolist())
    if _blackout:
        frame.loc[frame["ticker"].isin(_blackout), "action"] = "Hold"

    # ── Signal conviction filter: Z-score OR RSI extreme ─────────────────────
    # Backed by tested metrics in src/config.py TRADING_STRATEGIES["combined_or"]:
    # accuracy 54.5% → 58.0%, Sharpe 1.55 → 1.94 on 512 holdout days.
    # Tickers that fail both thresholds are downgraded to Hold.
    try:
        from config import SIGNAL_FILTER_ENABLED
        _filter_on = SIGNAL_FILTER_ENABLED
    except Exception:
        _filter_on = True
    if _filter_on:
        def _passes_conviction(row: pd.Series) -> bool:
            # pred_z_score / rsi14 live inside the nested inference payload, not as
            # top-level columns; reading only the columns made every ticker look like
            # z=0, RSI=50 and fail. Prefer a column if present, else the payload.
            # pred_z_score is set by infer.py for vol-scaled models;
            # fall back to pred_next_ret for legacy raw-return models.
            payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}

            def _get(key: str):
                value = row.get(key)
                return value if value is not None and value == value else payload.get(key)

            z = abs(float(_get("pred_z_score") or _get("pred_next_ret") or 0.0))
            rsi = float(_get("rsi14") or 50.0)
            return z >= 1.5 or rsi < 30 or rsi > 70
        _low_conviction = frame[~frame.apply(_passes_conviction, axis=1)]["ticker"].tolist()
        if _low_conviction:
            frame.loc[frame["ticker"].isin(_low_conviction), "action"] = "Hold"
            frame.loc[frame["ticker"].isin(_low_conviction), "filter_reason"] = "low_conviction"

    # ── Multi-horizon agreement gate ──────────────────────────────────────────
    # Count how many of the 3 horizon models agree with the primary direction.
    # Tickers where 0 or 1 other horizons agree are downweighted or excluded.
    h_agreement = _compute_horizon_agreement(frame, all_horizon_dfs or {})
    frame["horizon_agreement"] = frame["ticker"].map(h_agreement).fillna(1.0)
    # Require at least 2 of 3 horizons to agree — exclude trades where only 1 agrees
    frame = frame[frame["horizon_agreement"] >= (2 / 3)].copy()
    if frame.empty:
        return frame

    # ── VIX-gated sizing: reduce exposure in high-volatility regimes ──────────
    vix_scalar = _vix_size_scalar()

    # ── Kelly-based position sizing ───────────────────────────────────────────
    # Half-Kelly fraction = max(0, 2*accuracy - 1) / 2 per ticker.
    # Falls back to confidence_score when no scored history exists.
    frame["kelly_fraction"] = frame.apply(_kelly_fraction, axis=1)

    # Final weight = kelly * horizon_agreement_boost * vix_scalar, then normalize
    frame["conviction"] = (
        frame["kelly_fraction"]
        * frame["horizon_agreement"]   # boosts tickers where all 3 horizons agree
        * rules["weight_multiplier"]
        * vix_scalar
    )
    # Only size non-Hold positions
    frame.loc[frame["action"] == "Hold", "conviction"] = 0.0
    total_conviction = frame["conviction"].sum() or 1.0
    frame["target_weight"] = frame["conviction"] / total_conviction
    frame["capital_allocation"] = frame["target_weight"] * float(capital)

    # ── Sector concentration controls ─────────────────────────────────────────
    try:
        from config import PortfolioRiskConfig
        _risk_cfg = PortfolioRiskConfig()
    except Exception:
        _risk_cfg = None

    _cc_kwargs = {}
    if _risk_cfg is not None:
        _cc_kwargs = dict(
            max_sector_exposure_pct=_risk_cfg.max_sector_exposure_pct,
            max_names_per_sector=_risk_cfg.max_names_per_sector,
            max_single_position_pct=_risk_cfg.max_single_position_pct,
            max_gross_exposure=_risk_cfg.max_gross_exposure,
            max_net_beta=_risk_cfg.max_net_beta,
            correlation_threshold=_risk_cfg.correlation_dedup_threshold,
            enable_correlation_filter=_risk_cfg.enable_correlation_filter,
        )

    frame, concentration_report = apply_concentration_controls(frame, capital, **_cc_kwargs)
    frame.attrs["concentration_report"] = concentration_report.summary_dict()

    if concentration_report.gates_triggered:
        _log.info(
            "Concentration controls triggered [%s]: %d dropped, %d scaled",
            ", ".join(concentration_report.gates_triggered),
            len(concentration_report.tickers_dropped),
            len(concentration_report.tickers_scaled),
        )

    strategy_rows = frame.apply(lambda row: pd.Series(build_single_stock_strategy(row, mode=mode)), axis=1)
    frame = pd.concat([frame, strategy_rows], axis=1)
    frame["options_hedge"] = frame.apply(_suggest_hedge, axis=1)
    frame["pair_trade"] = _build_pair_trade_map(frame)
    frame["rationale"] = frame.apply(
        lambda row: (
            f"{mode} mode — {row['confidence_score']:.0%} confidence, "
            f"{row['horizon_agreement']:.0%} horizon agreement, "
            f"VIX scalar {vix_scalar:.0%}. {row['strategy_summary']}"
        ),
        axis=1,
    )
    _store_recommendations(frame, mode)
    return frame


# ── Helpers for the new gates ─────────────────────────────────────────────────

def _below_random_tickers(tickers: list[str], min_samples: int = 30, threshold: float = 0.50) -> set[str]:
    """Return tickers whose scored direction accuracy is below threshold with enough samples."""
    below: set[str] = set()
    try:
        from models.score import get_prediction_scorecard
        for ticker in tickers:
            sc = get_prediction_scorecard(ticker)
            total = sc.get("total_scored") or 0
            acc = sc.get("direction_accuracy")
            if total >= min_samples and acc is not None and acc < threshold:
                below.add(ticker.upper())
    except Exception:
        pass
    return below


def _earnings_blackout_tickers(tickers: list[str], window_days: int = 3) -> set[str]:
    """Return tickers with earnings within ±window_days calendar days of today."""
    today = date.today()
    cutoff_low = (today - timedelta(days=window_days)).isoformat()
    cutoff_high = (today + timedelta(days=window_days)).isoformat()
    blackout: set[str] = set()
    try:
        initialize_schema()
        with connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT ticker FROM cached_fundamentals
                WHERE ticker IN ({})
                  AND earnings_date IS NOT NULL
                  AND earnings_date >= ? AND earnings_date <= ?
                """.format(",".join("?" * len(tickers))),
                [*[t.upper() for t in tickers], cutoff_low, cutoff_high],
            ).fetchall()
        blackout = {r["ticker"] for r in rows}
    except Exception:
        pass
    return blackout


def _compute_horizon_agreement(
    primary_frame: pd.DataFrame,
    all_horizon_dfs: dict[int, pd.DataFrame],
) -> dict[str, float]:
    """Return fraction of horizons that agree with the primary direction per ticker."""
    if not all_horizon_dfs:
        return {}
    result: dict[str, float] = {}
    primary_dirs = primary_frame.set_index("ticker")["predicted_direction"].to_dict()
    for ticker, primary_dir in primary_dirs.items():
        agrees = 0
        total = 0
        for h_df in all_horizon_dfs.values():
            if h_df.empty or "ticker" not in h_df.columns:
                continue
            row = h_df[h_df["ticker"] == ticker]
            if row.empty:
                continue
            total += 1
            if str(row.iloc[0].get("predicted_direction", "")) == primary_dir:
                agrees += 1
        result[ticker] = agrees / total if total > 0 else 1.0
    return result


def _vix_size_scalar() -> float:
    """Return a position-size multiplier based on current VIX level."""
    try:
        from data.cache import load_macro_history
        macro_df = load_macro_history()
        if macro_df.empty or "vix" not in macro_df.columns:
            return 1.0
        vix = float(macro_df["vix"].dropna().iloc[-1])
        if vix >= 35:
            return 0.40   # extreme fear — very small positions
        if vix >= 25:
            return 0.65   # elevated vol — reduce exposure
        if vix >= 20:
            return 0.85   # slightly above normal
        return 1.0        # calm market — full sizing
    except Exception:
        return 1.0


def _kelly_fraction(row: pd.Series) -> float:
    """Half-Kelly fraction based on historical direction accuracy."""
    # Try to load scored accuracy from payload if present
    accuracy: float | None = None
    payload = row.get("payload") if hasattr(row, "get") else None
    if isinstance(payload, dict):
        psc = payload.get("prediction_scorecard") or {}
        accuracy = psc.get("direction_accuracy")
    if accuracy is None:
        accuracy = float(row.get("accuracy_score") or 0.0)

    if accuracy >= 0.50:
        # Half-Kelly: edge = 2p - 1, kelly = edge/1 (equal win/loss), half = edge/2
        half_kelly = max(0.0, (2 * accuracy - 1) / 2)
        # Blend with confidence so low-accuracy high-confidence doesn't over-allocate
        return half_kelly * float(row.get("confidence_score") or 0.5)
    # Below 50% accuracy — fall back to pure confidence as sizing basis
    return float(row.get("confidence_score") or 0.0) * 0.5


def load_latest_portfolio_recommendations(limit: int | None = None) -> pd.DataFrame:
    """Rows from the most recent pipeline run of each portfolio mode.

    `limit` is accepted for backward compatibility but no longer caps the result:
    it used to be a total across all modes, so with 86 tickers × 3 modes it cut
    off tickers late in the alphabet and silently dropped their positions.

    Every run stamps all of its rows with one as_of_timestamp, so matching on the
    latest timestamp per mode returns exactly that run. (Taking the latest row per
    *ticker* instead would mix in positions from older runs that the newest run
    dropped, producing stale portfolios whose weights sum past 100%.)
    """
    initialize_schema()
    with connect() as conn:
        frame = pd.read_sql_query(
            """
            SELECT pr.*
            FROM portfolio_recommendations pr
            JOIN (
                SELECT portfolio_mode, MAX(as_of_timestamp) AS max_ts
                FROM portfolio_recommendations
                GROUP BY portfolio_mode
            ) latest
              ON latest.portfolio_mode = pr.portfolio_mode
             AND latest.max_ts = pr.as_of_timestamp
            ORDER BY pr.portfolio_mode, pr.ticker
            """,
            conn,
        )
    return frame


def build_single_stock_strategy(prediction_row: pd.Series | dict[str, Any], mode: str = "Model-Driven") -> dict[str, Any]:
    rules = get_mode_rules(mode)
    row = dict(prediction_row)
    direction = str(row.get("predicted_direction") or "hold").lower()
    confidence = _to_float(row.get("confidence_score"))
    expected_return = _to_float(row.get("pred_next_ret"))
    expected_move = abs(expected_return)
    allow_shorts = bool(rules.get("allow_shorts"))

    equity_strategy = "Hold cash"
    options_strategy = "No options setup"
    hedge_strategy = "No hedge needed"
    volatility_strategy = "No volatility trade"
    summary = "Low-conviction setup."
    strategy_bucket = "neutral"

    if direction == "up":
        strategy_bucket = "bullish"
        if confidence >= 0.75 and expected_move >= 0.035:
            equity_strategy = "Buy shares"
            hedge_strategy = "Trail risk with shares, not overwritten calls"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Buy standalone call",
                candidate_structures=["Buy standalone call", "Call spread", "Covered call"],
            )
            summary = f"Strong bullish move setup. Preferred structure: {options_strategy}."
        elif confidence >= 0.60 and expected_move >= 0.02:
            equity_strategy = "Buy shares"
            hedge_strategy = "Keep upside open but define premium outlay"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Call spread",
                candidate_structures=["Call spread", "Buy standalone call", "Covered call"],
            )
            summary = f"Moderate bullish move setup. Preferred structure: {options_strategy}."
        elif confidence >= 0.60:
            equity_strategy = "Buy shares"
            hedge_strategy = "Use covered calls only when upside target is modest"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Covered call",
                candidate_structures=["Covered call", "Call spread", "Buy standalone call"],
            )
            summary = f"Bullish but smaller-move setup. Preferred structure: {options_strategy}."
        elif confidence >= 0.45:
            equity_strategy = "Starter long"
            hedge_strategy = "Keep risk defined with limited premium"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Call spread",
                candidate_structures=["Call spread", "Covered call", "Buy standalone call"],
            )
            summary = f"Moderate upside, better with defined-risk options. Preferred structure: {options_strategy}."
        elif expected_move >= 0.02:
            equity_strategy = "Wait / light long"
            hedge_strategy = "Only if you expect a move but not the direction"
            volatility_strategy = "Straddle / strangle candidate"
            strategy_bucket = "volatility"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Long straddle or strangle candidate",
                candidate_structures=["Long straddle or strangle candidate", "Call spread", "Buy standalone call"],
            )
            summary = f"Move expected, direction not clean enough for size. Preferred structure: {options_strategy}."
    elif direction == "down":
        strategy_bucket = "bearish"
        if confidence >= 0.70 and expected_move >= 0.03:
            equity_strategy = "Reduce longs / tactical short"
            hedge_strategy = "Use puts when downside move is large and convexity matters"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Buy standalone put",
                candidate_structures=["Buy standalone put", "Covered put", "Long straddle or strangle candidate"],
            )
            summary = f"Strong bearish move setup. Preferred structure: {options_strategy}."
        elif allow_shorts and confidence >= 0.60 and expected_move >= 0.02:
            equity_strategy = "Short shares"
            hedge_strategy = "Short stock and buy call to cap squeeze risk"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Buy standalone put",
                candidate_structures=["Buy standalone put", "Covered put"],
            )
            summary = f"Bearish move setup. Preferred structure: {options_strategy}."
        elif allow_shorts and confidence >= 0.60:
            equity_strategy = "Short shares"
            hedge_strategy = "Short stock and use calls as tail-risk hedge"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Covered put",
                candidate_structures=["Covered put", "Buy standalone put"],
            )
            summary = f"Moderate bearish setup with carry-style overlay. Preferred structure: {options_strategy}."
        elif confidence >= 0.55:
            equity_strategy = "Reduce longs / avoid entry"
            hedge_strategy = "Protect downside without naked short exposure"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Buy standalone put",
                candidate_structures=["Buy standalone put", "Covered put"],
            )
            summary = f"Bearish setup better expressed through puts. Preferred structure: {options_strategy}."
        elif expected_move >= 0.02:
            equity_strategy = "Wait / tactical short"
            hedge_strategy = "Use options if direction is weak but volatility is likely"
            volatility_strategy = "Straddle / strangle candidate"
            strategy_bucket = "volatility"
            options_strategy = _select_structure_with_scorecard(
                ticker=str(row.get("ticker") or ""),
                default_structure="Long straddle or strangle candidate",
                candidate_structures=["Long straddle or strangle candidate", "Buy standalone put", "Covered put"],
            )
            summary = f"Move expected, but downside conviction is not clean. Preferred structure: {options_strategy}."

    return {
        "strategy_bucket": strategy_bucket,
        "equity_strategy": equity_strategy,
        "options_strategy": options_strategy,
        "hedge_strategy": hedge_strategy,
        "volatility_strategy": volatility_strategy,
        "strategy_summary": summary,
    }


def _suggest_hedge(row: pd.Series) -> str:
    hedge_strategy = str(row.get("hedge_strategy") or "")
    if hedge_strategy:
        return hedge_strategy
    if row.get("action") == "Short":
        return "Consider protective call spread"
    if row.get("action") == "Buy":
        return "Consider covered call after entry"
    return "No options hedge suggested"


def _build_pair_trade_map(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=object)

    pair_notes = pd.Series("", index=frame.index, dtype=object)
    longs = frame[frame["action"] == "Buy"].sort_values("conviction", ascending=False)
    shorts = frame[frame["action"] == "Short"].sort_values("conviction", ascending=False)
    if longs.empty or shorts.empty:
        return pair_notes

    top_long = longs.iloc[0]["ticker"]
    top_short = shorts.iloc[0]["ticker"]
    for idx, row in frame.iterrows():
        if row["action"] == "Short":
            pair_notes.loc[idx] = f"Pair trade: short {row['ticker']} to fund more {top_long}"
        elif row["action"] == "Buy":
            pair_notes.loc[idx] = f"Pair trade: fund {row['ticker']} partly with short {top_short}"
    return pair_notes


def _to_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except Exception:
        return 0.0


def _select_structure_with_scorecard(
    *,
    ticker: str,
    default_structure: str,
    candidate_structures: list[str],
) -> str:
    scored: list[tuple[float, str]] = []
    for structure in candidate_structures:
        history = _load_recent_structure_history(ticker, structure)
        if not history:
            continue
        returns = [float(item.get("structure_return") or 0.0) for item in history]
        hit_rate = sum(1 for value in returns if value > 0) / len(returns)
        avg_return = sum(returns) / len(returns)
        score = (hit_rate * 2.0) + avg_return
        scored.append((score, structure))
    if not scored:
        return default_structure
    scored.sort(reverse=True)
    return scored[0][1]


def _store_recommendations(frame: pd.DataFrame, mode: str) -> None:
    initialize_schema()
    as_of_timestamp = datetime.utcnow().isoformat()
    rows = []
    for _, row in frame.iterrows():
        payload = row.to_dict()
        scorecard = _build_strategy_scorecard(row, mode=mode, as_of_timestamp=as_of_timestamp)
        store_strategy_scorecard(
            ticker=row["ticker"],
            as_of_timestamp=as_of_timestamp,
            portfolio_mode=mode,
            recommended_structure=str(row.get("options_strategy") or row.get("equity_strategy") or "Hold"),
            strategy_bucket=str(row.get("strategy_bucket") or "neutral"),
            rationale=str(row.get("strategy_summary") or row.get("rationale") or ""),
            recent_hit_rate=scorecard.get("recent_hit_rate"),
            recent_avg_return=scorecard.get("recent_avg_return"),
            payload=scorecard,
        )
        rows.append(
            (
                row["ticker"],
                as_of_timestamp,
                mode,
                row["action"],
                float(row["target_weight"]),
                float(row["confidence_score"]),
                row["rationale"],
                json.dumps(payload, default=str),
            )
        )
    with connect() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO portfolio_recommendations
            (ticker, as_of_timestamp, portfolio_mode, action, target_weight, confidence_score, rationale, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def _build_strategy_scorecard(row: pd.Series, mode: str, as_of_timestamp: str) -> dict[str, Any]:
    recommended_structure = str(row.get("options_strategy") or row.get("equity_strategy") or "Hold")
    history = _load_recent_structure_history(str(row.get("ticker") or ""), recommended_structure)
    structure_returns = [float(item.get("structure_return") or 0.0) for item in history]
    hit_rate = None
    avg_return = None
    if structure_returns:
        hit_rate = sum(1 for value in structure_returns if value > 0) / len(structure_returns)
        avg_return = sum(structure_returns) / len(structure_returns)
    return {
        "ticker": str(row.get("ticker") or "").upper(),
        "portfolio_mode": mode,
        "as_of_timestamp": as_of_timestamp,
        "recommended_structure": recommended_structure,
        "strategy_bucket": str(row.get("strategy_bucket") or "neutral"),
        "rationale": str(row.get("strategy_summary") or ""),
        "equity_strategy": str(row.get("equity_strategy") or ""),
        "options_strategy": str(row.get("options_strategy") or ""),
        "hedge_strategy": str(row.get("hedge_strategy") or ""),
        "pair_trade": str(row.get("pair_trade") or ""),
        "recent_hit_rate": hit_rate,
        "recent_avg_return": avg_return,
        "recent_samples": history,
    }


def _load_recent_structure_history(ticker: str, recommended_structure: str) -> list[dict[str, Any]]:
    results_dir = Path(BASE_DIR) / "results"
    candidate_files = [
        results_dir / "recent_option_strategy_check_broad_multisector_5y.json",
        results_dir / "recent_option_strategy_check.json",
    ]
    structure_map = {
        "Buy standalone call": "buy_call",
        "Buy standalone put": "buy_put",
        "Covered call": "covered_call",
        "Covered put": "covered_put",
        "Call spread": "call_spread",
        "Long straddle or strangle candidate": "long_straddle",
        "No options setup": None,
    }
    scenario_key = structure_map.get(recommended_structure)
    if not scenario_key:
        return []

    samples: list[dict[str, Any]] = []
    for path in candidate_files:
        if not path.exists():
            continue
        try:
            with open(path) as handle:
                payload = json.load(handle)
        except Exception:
            continue
        for snap_data in payload.values():
            for mode_payload in snap_data.get("modes", {}).values():
                for item in mode_payload.get("rows", []):
                    if str(item.get("ticker") or "").upper() != ticker.upper():
                        continue
                    scenarios = item.get("scenario_returns", {})
                    if scenario_key not in scenarios:
                        continue
                    samples.append(
                        {
                            "cutoff_date": snap_data.get("cutoff_date"),
                            "mode": item.get("action"),
                            "structure_return": float(scenarios.get(scenario_key) or 0.0),
                            "actual_return": float(item.get("actual_return") or 0.0),
                        }
                    )
    return samples[-6:]
