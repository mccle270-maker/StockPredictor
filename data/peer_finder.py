"""Find cheaper, options-tradeable peers of a stock that are showing technical strength.

Pipeline
--------
1. Candidates: a Yahoo Finance screen of US-listed stocks in the source's industry
   (widened to its sector when the industry is thin) that are smaller and under the
   price cap, plus Finnhub sub-industry peers.
2. Filters: smaller market cap than the source, share price under a cap, and listed
   options with usable liquidity (open interest, bid/ask spread) near ~30 days out.
3. Strength score (0-100): trend vs 50-day average, 1M/3M relative strength vs SPY,
   and RSI in a healthy (not overbought) range.

Everything here is read-only market data: nothing is written to the database.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

_log = logging.getLogger(__name__)

TARGET_DTE = 30  # days to expiry used for the "typical" option contract


# ── Candidate discovery ────────────────────────────────────────────────────────

def _finnhub():
    from src.data.providers.finnhub_provider import FinnhubProvider

    provider = FinnhubProvider()
    return provider if provider.is_available() else None


def get_peers(ticker: str, provider=None) -> list[str]:
    provider = provider or _finnhub()
    if provider is None:
        return []
    try:
        resp = provider._request("stock/peers", {"symbol": ticker.upper(), "grouping": "subIndustry"})
        data = resp.json()
        return [str(t).upper() for t in data if isinstance(t, str)] if isinstance(data, list) else []
    except Exception as exc:  # network / rate limit
        _log.warning("Finnhub peers failed for %s: %s", ticker, exc)
        return []


def discover_candidates(ticker: str, hops: int = 1, max_candidates: int = 40) -> list[str]:
    """Peers of `ticker`, then peers of those peers, de-duplicated, US symbols only."""
    provider = _finnhub()
    source = ticker.upper()
    seen: list[str] = []
    frontier = [source]
    for _ in range(hops + 1):
        next_frontier: list[str] = []
        for sym in frontier:
            for peer in get_peers(sym, provider):
                if peer not in seen and peer != source and "." not in peer:
                    seen.append(peer)
                    next_frontier.append(peer)
                if len(seen) >= max_candidates:
                    return seen
        frontier = next_frontier
    return seen


def screen_same_space(
    ticker: str,
    *,
    max_price: float,
    max_market_cap: float | None,
    min_avg_volume: int = 300_000,
    min_candidates: int = 8,
    size: int = 40,
) -> tuple[list[str], dict[str, Any]]:
    """Yahoo screen for same-industry (then same-sector) stocks. Returns (symbols, source info)."""
    import yfinance as yf
    from yfinance import EquityQuery as Q

    info = yf.Ticker(ticker).info or {}
    meta = {"sector": info.get("sector"), "industry": info.get("industry"), "market_cap": info.get("marketCap")}
    base = [
        Q("eq", ["region", "us"]),
        Q("lt", ["intradayprice", float(max_price)]),
        Q("gt", ["intradaymarketcap", 300_000_000]),
        Q("gt", ["avgdailyvol3m", int(min_avg_volume)]),
    ]
    if max_market_cap:
        base.append(Q("lt", ["intradaymarketcap", float(max_market_cap)]))

    found: list[str] = []
    for field in ("industry", "sector"):
        value = meta.get(field)
        if not value or len(found) >= min_candidates:
            continue
        try:
            res = yf.screen(Q("and", [Q("eq", [field, value]), *base]), size=size,
                            sortField="intradaymarketcap", sortAsc=False)
            for quote in res.get("quotes", []):
                sym = str(quote.get("symbol", "")).upper()
                if sym and sym != ticker.upper() and "-" not in sym and "." not in sym and sym not in found:
                    found.append(sym)
        except Exception as exc:
            _log.warning("Yahoo screen by %s failed for %s: %s", field, ticker, exc)
    return found, meta


# ── Per-stock metrics ──────────────────────────────────────────────────────────

def _rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    value = float((100 - 100 / (1 + rs)).iloc[-1])
    return value if math.isfinite(value) else 50.0


def _pct_change(close: pd.Series, days: int) -> float:
    if len(close) <= days:
        return float("nan")
    return float(close.iloc[-1] / close.iloc[-1 - days] - 1)


def _option_snapshot(tk, price: float) -> dict[str, Any]:
    """ATM call closest to TARGET_DTE: cost per contract, IV, open interest, spread."""
    expiries = list(tk.options or [])
    if not expiries:
        return {"has_options": False}
    today = date.today()
    expiry = min(
        expiries,
        key=lambda e: abs((datetime.strptime(e, "%Y-%m-%d").date() - today).days - TARGET_DTE),
    )
    calls = tk.option_chain(expiry).calls
    if calls.empty:
        return {"has_options": False}
    atm = calls.iloc[(calls["strike"] - price).abs().argsort()[:1]].iloc[0]
    bid, ask = float(atm.get("bid") or 0), float(atm.get("ask") or 0)
    mid = (bid + ask) / 2 if bid > 0 and ask > 0 else float(atm.get("lastPrice") or 0)
    spread_pct = (ask - bid) / mid if mid > 0 and ask >= bid > 0 else float("nan")
    return {
        "has_options": True,
        "expiry": expiry,
        "dte": (datetime.strptime(expiry, "%Y-%m-%d").date() - today).days,
        "atm_strike": float(atm["strike"]),
        "atm_call_cost": mid * 100,  # dollars per contract
        "iv": float(atm.get("impliedVolatility") or float("nan")),
        "open_interest": int(atm.get("openInterest") or 0),
        "spread_pct": spread_pct,
        "spread_abs": (ask - bid) if ask >= bid > 0 else float("nan"),
    }


def analyze_ticker(symbol: str, spy_close: pd.Series | None = None) -> dict[str, Any] | None:
    import yfinance as yf

    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period="1y", interval="1d", auto_adjust=True)
        if hist.empty or len(hist) < 60:
            return None
        close = hist["Close"].dropna()
        price = float(close.iloc[-1])
        fi = tk.fast_info
        market_cap = float(getattr(fi, "market_cap", None) or float("nan"))

        sma50 = close.rolling(50).mean()
        sma50_slope = float(sma50.iloc[-1] / sma50.iloc[-11] - 1) if len(sma50.dropna()) > 10 else 0.0
        ret_1m, ret_3m = _pct_change(close, 21), _pct_change(close, 63)
        spy_1m = _pct_change(spy_close, 21) if spy_close is not None else 0.0
        spy_3m = _pct_change(spy_close, 63) if spy_close is not None else 0.0

        row: dict[str, Any] = {
            "ticker": symbol,
            "price": price,
            "market_cap": market_cap,
            "above_50d": price > float(sma50.iloc[-1]),
            "sma50_slope": sma50_slope,
            "ret_1m": ret_1m,
            "ret_3m": ret_3m,
            "rs_1m": ret_1m - spy_1m,
            "rs_3m": ret_3m - spy_3m,
            "rsi14": _rsi(close),
            "avg_volume": float(hist["Volume"].tail(20).mean()),
        }
        row.update(_option_snapshot(tk, price))
        row["strength_score"] = strength_score(row)
        return row
    except Exception as exc:
        _log.warning("peer analysis failed for %s: %s", symbol, exc)
        return None


def strength_score(row: dict[str, Any]) -> float:
    """0-100 technical strength. Rewards uptrend + relative strength, penalises overbought."""
    score = 0.0
    score += 20 if row.get("above_50d") else 0
    score += float(np.clip(row.get("sma50_slope", 0) / 0.05, -1, 1)) * 15 + 15   # 0..30
    score += float(np.clip(np.nan_to_num(row.get("rs_1m", 0)) / 0.10, -1, 1)) * 10 + 10  # 0..20
    score += float(np.clip(np.nan_to_num(row.get("rs_3m", 0)) / 0.20, -1, 1)) * 10 + 10  # 0..20
    rsi = row.get("rsi14", 50)
    if 50 <= rsi <= 70:
        score += 10
    elif rsi > 75 or rsi < 35:
        score -= 10
    return float(np.clip(score, 0, 100))


# ── Public entry point ─────────────────────────────────────────────────────────

def find_cheaper_peers(
    ticker: str,
    *,
    max_price: float = 60.0,
    min_price: float = 3.0,
    min_open_interest: int = 100,
    max_spread_pct: float = 0.15,
    require_smaller_cap: bool = True,
) -> dict[str, Any]:
    """Return {"source": row, "results": DataFrame, "rejected": DataFrame, "candidates": [...]}"""
    import yfinance as yf

    source_sym = ticker.upper()
    source_cap = None
    try:
        source_cap = float(yf.Ticker(source_sym).fast_info.market_cap)
    except Exception:
        pass
    screened, meta = screen_same_space(
        source_sym,
        max_price=max_price,
        max_market_cap=source_cap if require_smaller_cap else None,
    )
    candidates = list(dict.fromkeys(screened + discover_candidates(source_sym, hops=0)))
    if not candidates:
        return {"source": None, "results": pd.DataFrame(), "rejected": pd.DataFrame(),
                "candidates": [], "error": "No peers found (check the Finnhub API key or the symbol)."}

    spy = yf.Ticker("SPY").history(period="1y", auto_adjust=True)["Close"].dropna()
    source = analyze_ticker(source_sym, spy)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = [r for r in pool.map(lambda s: analyze_ticker(s, spy), candidates) if r]

    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"source": source, "results": frame, "rejected": frame, "candidates": candidates,
                "error": "Could not load market data for any peer."}

    reasons = pd.Series("", index=frame.index)

    def _reject(mask: pd.Series, why: str) -> None:
        reasons.loc[mask & (reasons == "")] = why

    if require_smaller_cap and source and math.isfinite(source.get("market_cap", float("nan"))):
        _reject(~(frame["market_cap"] < source["market_cap"]), "not smaller than source")
    _reject(frame["price"] > max_price, f"price above ${max_price:,.0f}")
    _reject(frame["price"] < min_price, f"price below ${min_price:,.0f}")
    has_opts = frame.get("has_options", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    _reject(~has_opts, "no listed options")
    if "open_interest" in frame:
        _reject(frame["open_interest"].fillna(0) < min_open_interest, f"ATM open interest < {min_open_interest}")
    if "spread_pct" in frame:
        # Cheap options often have a tight dollar spread that is still a big percentage
        # (0.60 x 0.70 = 15%), so accept either a tight % or a spread of a dime or less.
        tight = (frame["spread_pct"] <= max_spread_pct) | (
            (frame.get("spread_abs", float("nan")) <= 0.10) & (frame["spread_pct"] <= 0.35)
        )
        _reject(~tight, f"bid/ask spread > {max_spread_pct:.0%} and > $0.10")

    frame["rejected_because"] = reasons
    passed = frame[reasons == ""].sort_values("strength_score", ascending=False).reset_index(drop=True)
    rejected = frame[reasons != ""].sort_values("strength_score", ascending=False).reset_index(drop=True)
    return {"source": source, "results": passed, "rejected": rejected, "candidates": candidates,
            "space": meta, "error": None}
