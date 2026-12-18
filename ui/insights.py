"""Analytics + chart builders for the Overview heatmap, chart indicators,
options payoff and portfolio risk X-ray.

All computations use the cached daily prices in the project database (no network),
except the option inputs, which come from the Cheaper peers screen.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data.cache import load_latest_fundamentals, load_price_history
from data.db import connect, initialize_schema

_GREEN = "#00a65a"
_RED = "#e0413a"
_BLUE = "#4a7bd0"


# ══════════════════════════════════════════════════════════════════════════════
# Market overview heatmap
# ══════════════════════════════════════════════════════════════════════════════

def _latest_inference_by_ticker() -> dict[str, dict[str, Any]]:
    initialize_schema()
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT ir.ticker, ir.predicted_direction, ir.confidence_score,
                   ir.predicted_price_target, ir.last_close
            FROM inference_results ir
            JOIN (SELECT ticker, MAX(as_of_timestamp) ts FROM inference_results GROUP BY ticker) m
              ON m.ticker = ir.ticker AND m.ts = ir.as_of_timestamp
            """
        ).fetchall()
    return {r["ticker"]: dict(r) for r in rows}


def load_market_overview() -> pd.DataFrame:
    """One row per tracked ticker: price moves, size, industry and the model's latest call."""
    inference = _latest_inference_by_ticker()
    rows = []
    for ticker, inf in sorted(inference.items()):
        prices = load_price_history(ticker)
        if prices.empty or "Close" not in prices:
            continue
        close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
        if len(close) < 2:
            continue
        fund = load_latest_fundamentals(ticker) or {}
        last = float(close.iloc[-1])
        target = float(inf.get("predicted_price_target") or 0.0)
        rows.append(
            {
                "ticker": ticker,
                "industry": str(fund.get("industry") or "Other"),
                "market_cap": float(fund.get("fund_marketcap") or 0.0),
                "price": last,
                "as_of": pd.to_datetime(close.index[-1]).date().isoformat(),
                "chg_1d": last / float(close.iloc[-2]) - 1,
                "chg_5d": last / float(close.iloc[-6]) - 1 if len(close) > 5 else float("nan"),
                "chg_1m": last / float(close.iloc[-22]) - 1 if len(close) > 21 else float("nan"),
                "model_dir": str(inf.get("predicted_direction") or "—"),
                "model_conf": float(inf.get("confidence_score") or 0.0),
                "model_move_5d": (target / last - 1) if last > 0 and target > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def build_market_heatmap(overview: pd.DataFrame, color_by: str = "chg_1d") -> go.Figure:
    """Treemap grouped by industry, tiles sized by market cap, coloured by % move."""
    if overview.empty:
        return go.Figure()
    df = overview.copy()
    # Equal-ish sizing fallback when market cap is unknown, plus a floor so tiny caps stay visible.
    caps = df["market_cap"].where(df["market_cap"] > 0)
    floor = caps.median() * 0.15 if caps.notna().any() else 1.0
    df["size"] = caps.fillna(caps.median() if caps.notna().any() else 1.0).clip(lower=floor)
    color = df[color_by].fillna(0.0)
    limit = {"chg_1d": 0.04, "chg_5d": 0.08, "chg_1m": 0.15, "model_move_5d": 0.05}.get(color_by, 0.05)

    industries = sorted(df["industry"].unique())
    ids = [f"ind::{i}" for i in industries] + [f"tkr::{t}" for t in df["ticker"]]
    labels = industries + df["ticker"].tolist()
    parents = [""] * len(industries) + [f"ind::{i}" for i in df["industry"]]
    values = [float(df.loc[df["industry"] == i, "size"].sum()) for i in industries] + df["size"].tolist()
    colors = [0.0] * len(industries) + color.tolist()
    text = [""] * len(industries) + [f"{v:+.1%}" for v in color]
    hover = [f"<b>{i}</b>" for i in industries] + [
        f"<b>{r.ticker}</b> · ${r.price:,.2f} (close {r.as_of})<br>"
        f"1D {r.chg_1d:+.2%} · 5D {r.chg_5d:+.2%} · 1M {r.chg_1m:+.2%}<br>"
        f"Model: {r.model_dir} · {r.model_conf:.0%} confidence · 5D target {r.model_move_5d:+.2%}"
        for r in df.itertuples()
    ]
    fig = go.Figure(
        go.Treemap(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            text=text,
            texttemplate="<b>%{label}</b><br>%{text}",
            hovertext=hover,
            hovertemplate="%{hovertext}<extra></extra>",
            marker=dict(
                colors=colors,
                colorscale=[[0, _RED], [0.5, "#f2f2f2"], [1, _GREEN]],
                cmin=-limit,
                cmax=limit,
                cmid=0,
                line=dict(width=1, color="rgba(255,255,255,0.9)"),
            ),
            tiling=dict(pad=2),
        )
    )
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Price-chart indicators
# ══════════════════════════════════════════════════════════════════════════════

INDICATOR_OPTIONS = ["SMA 20", "SMA 50", "SMA 200", "Bollinger (20, 2σ)"]
_SMA_COLORS = {20: "#f39c12", 50: "#8e44ad", 200: "#16a085"}


def add_indicator_overlays(fig: go.Figure, prices: pd.DataFrame, indicators: list[str], window: int = 90) -> go.Figure:
    """Overlay moving averages / Bollinger bands computed on full history, shown for the chart window."""
    if prices.empty or "Close" not in prices or not indicators:
        return fig
    close = pd.to_numeric(prices["Close"], errors="coerce")
    shown = close.index[-window:]

    for name in indicators:
        if name.startswith("SMA"):
            n = int(name.split()[1])
            sma = close.rolling(n).mean().reindex(shown)
            if sma.notna().any():
                fig.add_trace(go.Scatter(
                    x=shown, y=sma, mode="lines", name=name,
                    line=dict(color=_SMA_COLORS.get(n, "#999"), width=1.4),
                    hovertemplate=f"{name}: $%{{y:,.2f}}<extra></extra>",
                ))
        elif name.startswith("Bollinger"):
            mid = close.rolling(20).mean()
            sd = close.rolling(20).std()
            upper, lower = (mid + 2 * sd).reindex(shown), (mid - 2 * sd).reindex(shown)
            fig.add_trace(go.Scatter(x=shown, y=upper, mode="lines", line=dict(width=0.8, color="rgba(74,123,208,0.6)"),
                                     name="BB upper", hovertemplate="BB upper: $%{y:,.2f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=shown, y=lower, mode="lines", line=dict(width=0.8, color="rgba(74,123,208,0.6)"),
                                     fill="tonexty", fillcolor="rgba(74,123,208,0.07)",
                                     name="BB lower", hovertemplate="BB lower: $%{y:,.2f}<extra></extra>"))
    fig.update_layout(showlegend=True)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Options payoff / breakeven
# ══════════════════════════════════════════════════════════════════════════════

def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def long_call_analysis(price: float, strike: float, cost_per_contract: float, iv: float, dte: int) -> dict[str, float]:
    """Breakeven, required move, IV-implied 1σ move and lognormal P(finish above breakeven)."""
    premium = cost_per_contract / 100.0
    breakeven = strike + premium
    t = max(dte, 1) / 365.0
    sigma = iv if iv and iv > 0 else float("nan")
    one_sigma = sigma * math.sqrt(t) if math.isfinite(sigma) else float("nan")
    prob = float("nan")
    if math.isfinite(sigma) and price > 0 and breakeven > 0:
        d2 = (math.log(price / breakeven) - 0.5 * sigma ** 2 * t) / (sigma * math.sqrt(t))
        prob = _norm_cdf(d2)
    return {
        "premium": premium,
        "breakeven": breakeven,
        "required_move": breakeven / price - 1 if price > 0 else float("nan"),
        "one_sigma_move": one_sigma,
        "prob_above_breakeven": prob,
        "max_loss": cost_per_contract,
    }


def build_call_payoff_chart(price: float, strike: float, cost_per_contract: float, iv: float, dte: int) -> go.Figure:
    a = long_call_analysis(price, strike, cost_per_contract, iv, dte)
    span = max(a["one_sigma_move"] * 2.2 if math.isfinite(a["one_sigma_move"]) else 0.25, abs(a["required_move"]) * 1.5, 0.1)
    xs = np.linspace(price * (1 - span), price * (1 + span), 200)
    pnl = (np.maximum(xs - strike, 0) - a["premium"]) * 100

    fig = go.Figure()
    if math.isfinite(a["one_sigma_move"]):
        fig.add_vrect(x0=price * (1 - a["one_sigma_move"]), x1=price * (1 + a["one_sigma_move"]),
                      fillcolor="rgba(74,123,208,0.08)", line_width=0,
                      annotation_text="±1σ expected move", annotation_position="top left")
    fig.add_trace(go.Scatter(x=xs, y=np.where(pnl >= 0, pnl, np.nan), mode="lines",
                             line=dict(color=_GREEN, width=2.5), name="Profit",
                             hovertemplate="At $%{x:,.2f}: %{y:+$,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=np.where(pnl < 0, pnl, np.nan), mode="lines",
                             line=dict(color=_RED, width=2.5), name="Loss",
                             hovertemplate="At $%{x:,.2f}: %{y:+$,.0f}<extra></extra>"))
    fig.add_hline(y=0, line_color="rgba(128,128,128,0.6)", line_width=1)
    fig.add_vline(x=price, line_dash="dot", line_color="rgba(128,128,128,0.8)",
                  annotation_text=f"Now ${price:,.2f}", annotation_position="bottom right")
    fig.add_vline(x=a["breakeven"], line_dash="dash", line_color=_BLUE,
                  annotation_text=f"Breakeven ${a['breakeven']:,.2f}", annotation_position="top right")
    fig.update_layout(
        height=300, margin=dict(l=0, r=0, t=30, b=0), showlegend=False,
        xaxis=dict(title="Stock price at expiry", tickprefix="$"),
        yaxis=dict(title="Profit / loss per contract", tickprefix="$"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Portfolio risk X-ray
# ══════════════════════════════════════════════════════════════════════════════

def _daily_returns(tickers: list[str], lookback: int = 252) -> pd.DataFrame:
    series = {}
    for t in tickers:
        p = load_price_history(t)
        if p.empty or "Close" not in p:
            continue
        close = pd.to_numeric(p["Close"], errors="coerce").dropna()
        close.index = pd.to_datetime(close.index)
        series[t] = close.pct_change()
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).dropna(how="all").tail(lookback)


def compute_risk_xray(recommendations: pd.DataFrame, capital: float, lookback: int = 252) -> dict[str, Any]:
    """Historical-simulation risk for the recommended weights (shorts count as negative weight)."""
    if recommendations.empty:
        return {}
    recs = recommendations.copy()
    sign = np.where(recs["action"].astype(str).str.lower() == "short", -1.0, 1.0)
    recs["w"] = recs["target_weight"].astype(float) * sign
    recs = recs[recs["w"].abs() > 1e-9]
    if recs.empty:
        return {}
    weights = recs.groupby("ticker")["w"].sum()

    rets = _daily_returns(weights.index.tolist(), lookback).dropna()
    weights = weights.reindex(rets.columns).dropna()
    if rets.empty or len(rets) < 30 or weights.empty:
        return {"error": "Not enough overlapping price history for these holdings."}
    rets = rets[weights.index]

    port = rets.to_numpy() @ weights.to_numpy()
    port = pd.Series(port, index=rets.index)
    cov = rets.cov().to_numpy() * 252
    w = weights.to_numpy()
    port_var = float(w @ cov @ w)
    contrib = (w * (cov @ w)) / port_var if port_var > 0 else np.zeros_like(w)

    var95 = float(-np.percentile(port, 5))
    es95 = float(-port[port <= np.percentile(port, 5)].mean())
    equity = (1 + port).cumprod()
    dd = equity / equity.cummax() - 1
    trough = dd.idxmin()
    peak = equity.loc[:trough].idxmax()
    recovered = equity.loc[trough:][equity.loc[trough:] >= equity.loc[peak]]

    corr = rets.corr()
    n = len(corr)
    avg_corr = float((corr.to_numpy().sum() - n) / (n * (n - 1))) if n > 1 else float("nan")

    return {
        "days": int(len(port)),
        "ann_vol": float(math.sqrt(port_var)) if port_var > 0 else 0.0,
        "var95_pct": var95,
        "var95_usd": var95 * capital,
        "es95_pct": es95,
        "es95_usd": es95 * capital,
        "max_drawdown": float(dd.min()),
        "dd_peak": peak.date().isoformat(),
        "dd_trough": trough.date().isoformat(),
        "dd_recovered": recovered.index[0].date().isoformat() if not recovered.empty else None,
        "avg_corr": avg_corr,
        "corr": corr,
        "risk_contrib": pd.DataFrame({
            "ticker": weights.index,
            "weight": weights.to_numpy(),
            "risk_share": contrib,
        }).sort_values("risk_share", ascending=False),
        "drawdown": dd,
    }


def build_correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=corr.columns, y=corr.index,
        zmin=-1, zmax=1, colorscale=[[0, _BLUE], [0.5, "#f7f7f7"], [1, _RED]],
        text=np.round(corr.to_numpy(), 2), texttemplate="%{text}" if len(corr) <= 12 else None,
        hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
        colorbar=dict(title="Corr", thickness=10),
    ))
    fig.update_layout(height=max(280, 28 * len(corr) + 80), margin=dict(l=0, r=0, t=10, b=0),
                      yaxis=dict(autorange="reversed"))
    return fig


def build_risk_contribution_chart(contrib: pd.DataFrame) -> go.Figure:
    df = contrib.sort_values("risk_share")
    colors = [_RED if s > w * 1.5 else _BLUE for s, w in zip(df["risk_share"], df["weight"].abs())]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=df["ticker"], x=df["weight"].abs(), orientation="h", name="Capital weight",
                         marker_color="rgba(128,128,128,0.35)",
                         hovertemplate="%{y} weight: %{x:.1%}<extra></extra>"))
    fig.add_trace(go.Bar(y=df["ticker"], x=df["risk_share"], orientation="h", name="Share of risk",
                         marker_color=colors, hovertemplate="%{y} risk share: %{x:.1%}<extra></extra>"))
    fig.update_layout(barmode="group", height=max(240, 26 * len(df) + 60), margin=dict(l=0, r=0, t=10, b=0),
                      xaxis=dict(tickformat=".0%"), legend=dict(orientation="h", y=-0.15))
    return fig


def build_drawdown_area(dd: pd.Series) -> go.Figure:
    fig = go.Figure(go.Scatter(x=dd.index, y=dd.values, fill="tozeroy", mode="lines",
                               line=dict(color=_RED, width=1.2), fillcolor="rgba(224,65,58,0.15)",
                               hovertemplate="%{x|%b %d %Y}: %{y:.1%}<extra></extra>"))
    fig.update_layout(height=200, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(tickformat=".0%"),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig
