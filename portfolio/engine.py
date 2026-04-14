"""Portfolio recommendation engine built from model inference output."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import BASE_DIR
from data.cache import store_strategy_scorecard
from data.db import connect, initialize_schema
from portfolio.modes import get_mode_rules


def generate_portfolio_plan(inference_df: pd.DataFrame, capital: float, mode: str = "Conservative") -> pd.DataFrame:
    if inference_df is None or inference_df.empty:
        return pd.DataFrame(columns=["ticker", "action", "target_weight", "capital_allocation", "rationale"])

    rules = get_mode_rules(mode)
    frame = inference_df.copy()
    frame["confidence_score"] = pd.to_numeric(frame["confidence_score"], errors="coerce").fillna(0.0)
    frame = frame[frame["confidence_score"] >= rules["min_confidence"]].copy()
    if frame.empty:
        return frame

    frame["conviction"] = frame["confidence_score"] * rules["weight_multiplier"]
    total_conviction = frame["conviction"].sum() or 1.0
    frame["target_weight"] = frame["conviction"] / total_conviction
    frame["capital_allocation"] = frame["target_weight"] * float(capital)
    frame["action"] = frame["predicted_direction"].map({"up": "Buy", "down": "Short"}).fillna("Hold")

    if not rules["allow_shorts"]:
        frame.loc[frame["action"] == "Short", "action"] = "Hold"

    strategy_rows = frame.apply(lambda row: pd.Series(build_single_stock_strategy(row, mode=mode)), axis=1)
    frame = pd.concat([frame, strategy_rows], axis=1)
    frame["options_hedge"] = frame.apply(_suggest_hedge, axis=1)
    frame["pair_trade"] = _build_pair_trade_map(frame)
    frame["rationale"] = frame.apply(
        lambda row: (
            f"{mode} mode with {row['confidence_score']:.0%} confidence and {row['predicted_direction']} bias. "
            f"{row['strategy_summary']}"
        ),
        axis=1,
    )
    _store_recommendations(frame, mode)
    return frame


def load_latest_portfolio_recommendations(limit: int = 100) -> pd.DataFrame:
    initialize_schema()
    with connect() as conn:
        frame = pd.read_sql_query(
            """
            SELECT pr.*
            FROM portfolio_recommendations pr
            JOIN (
                SELECT ticker, portfolio_mode, MAX(as_of_timestamp) AS max_ts
                FROM portfolio_recommendations
                GROUP BY ticker, portfolio_mode
            ) latest
              ON latest.ticker = pr.ticker
             AND latest.portfolio_mode = pr.portfolio_mode
             AND latest.max_ts = pr.as_of_timestamp
            ORDER BY pr.ticker
            LIMIT ?
            """,
            conn,
            params=[limit],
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
