from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features.engineer import build_feature_frame
from data.cache import load_price_history
from models.infer import load_saved_model
from option_pricing import OptionSpec, price_option
from portfolio.engine import generate_portfolio_plan
from src.core.models import predict_with_uncertainty


def annualized_volatility(price_history: pd.DataFrame, as_of_index: int, lookback: int = 20) -> float:
    closes = pd.to_numeric(price_history["Close"], errors="coerce").dropna()
    closes = closes.iloc[max(0, as_of_index - lookback): as_of_index + 1]
    rets = closes.pct_change().dropna()
    if rets.empty:
        return 0.25
    vol = float(rets.std() * np.sqrt(252))
    return min(max(vol, 0.10), 1.00)


def option_premiums(spot: float, valuation_date, horizon_days: int, vol: float, rate: float = 0.04) -> dict[str, float]:
    maturity_date = valuation_date + timedelta(days=max(horizon_days * 2, 7))
    atm_call = price_option(
        OptionSpec(
            spot=spot,
            strike=spot,
            maturity_date=maturity_date,
            valuation_date=valuation_date,
            rate=rate,
            div_yield=0.0,
            vol=vol,
            is_call=True,
        )
    )
    atm_put = price_option(
        OptionSpec(
            spot=spot,
            strike=spot,
            maturity_date=maturity_date,
            valuation_date=valuation_date,
            rate=rate,
            div_yield=0.0,
            vol=vol,
            is_call=False,
        )
    )
    otm_call = price_option(
        OptionSpec(
            spot=spot,
            strike=spot * 1.05,
            maturity_date=maturity_date,
            valuation_date=valuation_date,
            rate=rate,
            div_yield=0.0,
            vol=vol,
            is_call=True,
        )
    )
    return {
        "atm_call": float(atm_call),
        "atm_put": float(atm_put),
        "otm_call": float(otm_call),
    }


def strike_selection(spot: float, expected_return: float, confidence: float) -> dict[str, float]:
    expected_move = min(max(abs(expected_return), 0.01), 0.12)
    confidence_move = min(max(confidence * 0.04, 0.01), 0.05)
    bullish_target = spot * (1.0 + expected_move)
    bearish_target = spot * (1.0 - expected_move)
    call_spread_short = spot * (1.0 + max(expected_move, confidence_move))
    put_spread_short = spot * (1.0 - max(expected_move, confidence_move))
    covered_call_strike = spot * (1.0 + max(expected_move * 0.75, 0.02))
    covered_put_strike = spot * (1.0 - max(expected_move * 0.75, 0.02))
    return {
        "call_long": spot,
        "call_short": call_spread_short,
        "put_long": spot,
        "put_short": put_spread_short,
        "covered_call": covered_call_strike,
        "covered_put": covered_put_strike,
        "target_up": bullish_target,
        "target_down": bearish_target,
    }


def option_price_for_strike(
    spot: float,
    strike: float,
    valuation_date,
    horizon_days: int,
    vol: float,
    *,
    is_call: bool,
    rate: float = 0.04,
) -> float:
    maturity_date = valuation_date + timedelta(days=max(horizon_days * 2, 7))
    return float(
        price_option(
            OptionSpec(
                spot=spot,
                strike=strike,
                maturity_date=maturity_date,
                valuation_date=valuation_date,
                rate=rate,
                div_yield=0.0,
                vol=vol,
                is_call=is_call,
            )
        )
    )


def realized_strategy_returns(
    spot: float,
    final_spot: float,
    valuation_date,
    horizon_days: int,
    vol: float,
    expected_return: float,
    confidence: float,
) -> dict[str, object]:
    stock_return = (final_spot / spot) - 1.0
    strikes = strike_selection(spot, expected_return, confidence)
    premiums = {
        "call_long": max(option_price_for_strike(spot, strikes["call_long"], valuation_date, horizon_days, vol, is_call=True), 0.01),
        "call_short": max(option_price_for_strike(spot, strikes["call_short"], valuation_date, horizon_days, vol, is_call=True), 0.01),
        "put_long": max(option_price_for_strike(spot, strikes["put_long"], valuation_date, horizon_days, vol, is_call=False), 0.01),
        "put_short": max(option_price_for_strike(spot, strikes["put_short"], valuation_date, horizon_days, vol, is_call=False), 0.01),
        "covered_call": max(option_price_for_strike(spot, strikes["covered_call"], valuation_date, horizon_days, vol, is_call=True), 0.01),
        "covered_put": max(option_price_for_strike(spot, strikes["covered_put"], valuation_date, horizon_days, vol, is_call=False), 0.01),
    }

    call_payoff = max(final_spot - strikes["call_long"], 0.0)
    short_call_payoff = max(final_spot - strikes["call_short"], 0.0)
    put_payoff = max(strikes["put_long"] - final_spot, 0.0)
    short_put_payoff = max(strikes["put_short"] - final_spot, 0.0)
    covered_call_payoff = max(final_spot - strikes["covered_call"], 0.0)
    covered_put_payoff = max(strikes["covered_put"] - final_spot, 0.0)

    call_cost = premiums["call_long"]
    put_cost = premiums["put_long"]
    call_spread_cost = max(premiums["call_long"] - premiums["call_short"], 0.01)
    long_straddle_cost = max(premiums["call_long"] + premiums["put_long"], 0.01)

    scenario_returns = {
        "buy_shares": stock_return,
        "short_shares": -stock_return,
        "buy_call": (call_payoff - call_cost) / call_cost,
        "buy_put": (put_payoff - put_cost) / put_cost,
        "covered_call": stock_return + (premiums["covered_call"] - covered_call_payoff) / spot,
        "covered_put": (-stock_return) + (premiums["covered_put"] - short_put_payoff) / spot,
        "call_spread": ((call_payoff - short_call_payoff) - call_spread_cost) / call_spread_cost,
        "short_stock_plus_call_hedge": (-stock_return) + ((call_payoff - call_cost) / spot),
        "long_straddle": ((call_payoff + put_payoff) - long_straddle_cost) / long_straddle_cost,
    }
    return {
        "strikes": strikes,
        "premiums": premiums,
        "scenario_returns": scenario_returns,
    }


def snapshot_predictions(tickers: list[str], period: str, cutoff: pd.Timestamp, horizon_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    inference_rows: list[dict] = []
    realized_rows: list[dict] = []

    for ticker in tickers:
        bundle = load_saved_model(ticker)
        if not bundle:
            continue

        feature_columns = bundle.get("approved_feature_columns") or bundle.get("feature_columns", [])
        model = bundle["model"]

        frame = build_feature_frame(ticker, period=period)
        frame.index = pd.to_datetime(frame.index)
        frame = frame.sort_index()

        hist = load_price_history(ticker).copy()
        hist.index = pd.to_datetime(hist.index)
        hist = hist.sort_index()

        frame_cut = frame.loc[frame.index <= cutoff]
        hist_cut = hist.loc[hist.index <= cutoff]
        if frame_cut.empty or hist_cut.empty:
            continue

        latest_row = frame_cut.ffill().bfill().iloc[-1]
        X = np.array([[float(latest_row.get(col, 0.0)) for col in feature_columns]], dtype=float)
        point_pred, lower_bound, upper_bound = predict_with_uncertainty(model, X)
        predicted_return = float(point_pred[0])
        uncertainty_width = float(abs(upper_bound[0] - lower_bound[0])) if lower_bound is not None and upper_bound is not None else abs(predicted_return)
        confidence_score = max(0.0, min(1.0, 1.0 - min(1.0, uncertainty_width / max(abs(predicted_return) + 1e-6, 0.01))))

        entry_idx = hist.index.get_indexer([hist_cut.index[-1]])[0]
        end_idx = min(entry_idx + horizon_days, len(hist) - 1)
        entry_price = float(hist.iloc[entry_idx]["Close"])
        end_price = float(hist.iloc[end_idx]["Close"])
        realized_return = (end_price / entry_price) - 1.0
        vol = annualized_volatility(hist, entry_idx, lookback=20)
        scenario_analysis = realized_strategy_returns(
            entry_price,
            end_price,
            hist.index[entry_idx].date(),
            horizon_days,
            vol,
            predicted_return,
            confidence_score,
        )

        inference_rows.append(
            {
                "ticker": ticker,
                "predicted_direction": "up" if predicted_return >= 0 else "down",
                "confidence_score": confidence_score,
                "pred_next_ret": predicted_return,
                "last_close": entry_price,
                "predicted_price_target": entry_price * (1.0 + predicted_return),
            }
        )
        realized_rows.append(
            {
                "ticker": ticker,
                "entry_date": str(hist.index[entry_idx].date()),
                "end_date": str(hist.index[end_idx].date()),
                "entry_price": entry_price,
                "end_price": end_price,
                "actual_return": realized_return,
                "assumed_vol": vol,
                "premiums": scenario_analysis["premiums"],
                "strikes": scenario_analysis["strikes"],
                "scenario_returns": scenario_analysis["scenario_returns"],
            }
        )

    return pd.DataFrame(inference_rows), pd.DataFrame(realized_rows)


def evaluate_recent_snapshots(tickers: list[str], period: str, capital: float) -> dict:
    ref = load_price_history(tickers[0]).copy()
    ref.index = pd.to_datetime(ref.index)
    ref = ref.sort_index()
    snapshots = [("1w", ref.index[-6], 5), ("2w", ref.index[-11], 10)]
    modes = ["Conservative", "Risky", "Model-Driven"]

    results: dict[str, dict] = {}
    for snap_label, cutoff, horizon_days in snapshots:
        inference_df, realized_df = snapshot_predictions(tickers, period, cutoff, horizon_days)
        mode_results: dict[str, dict] = {}
        for mode in modes:
            portfolio = generate_portfolio_plan(inference_df, capital=capital, mode=mode).copy()
            merged = portfolio.merge(realized_df, on="ticker", how="left")
            if merged.empty:
                mode_results[mode] = {"portfolio_return": 0.0, "rows": []}
                continue
            merged["strategy_return"] = merged.apply(
                lambda row: row["actual_return"] if row["action"] == "Buy" else (-row["actual_return"] if row["action"] == "Short" else 0.0),
                axis=1,
            )
            merged["weighted_return"] = merged["target_weight"] * merged["strategy_return"]

            rows = []
            for _, row in merged.sort_values("target_weight", ascending=False).iterrows():
                scenarios = row["scenario_returns"]
                rows.append(
                    {
                        "ticker": row["ticker"],
                        "action": row["action"],
                        "target_weight": float(row["target_weight"]),
                        "confidence_score": float(row["confidence_score"]),
                        "equity_strategy": row.get("equity_strategy"),
                        "options_strategy": row.get("options_strategy"),
                        "hedge_strategy": row.get("hedge_strategy"),
                        "pair_trade": row.get("pair_trade"),
                        "actual_return": float(row["actual_return"]),
                        "weighted_return": float(row["weighted_return"]),
                        "scenario_returns": scenarios,
                        "best_realized_strategy": max(scenarios.items(), key=lambda item: item[1]),
                    }
                )
            mode_results[mode] = {
                "portfolio_return": float(merged["weighted_return"].sum()),
                "rows": rows,
            }

        results[snap_label] = {
            "cutoff_date": str(cutoff.date()),
            "horizon_days": horizon_days,
            "modes": mode_results,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Recent stock/options strategy check from saved model snapshots.")
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--period", default="10y")
    parser.add_argument("--capital", type=float, default=100000.0)
    parser.add_argument("--output", default="results/recent_option_strategy_check.json")
    args = parser.parse_args()

    results = evaluate_recent_snapshots([ticker.upper() for ticker in args.tickers], args.period, args.capital)
    with open(args.output, "w") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
