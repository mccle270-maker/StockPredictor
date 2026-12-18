"""Centralized ticker → sector mapping.

This is the single source of truth for:
  - Which sector a ticker belongs to
  - Which primary sector ETF proxies it (for news, features, exposure caps)
  - Which industry sub-ETF gives finer granularity (e.g. SMH for semis)
  - Which macro driver group moves it (for regime feature routing)

Public API
----------
  get_sector(ticker)                  → sector key string or "unknown"
  get_sector_etf(ticker)              → primary ETF ticker or None
  get_industry_etf(ticker)            → industry sub-ETF or None
  get_driver_group(ticker)            → driver group string or None
  get_all_required_etfs(universe)     → sorted list of all ETFs needed for a universe

Backward-compatible exports
----------------------------
  TICKER_TO_SECTOR    — dict[str, str]  used by features/engineer.py and data/fetch.py
  SECTOR_MAP          — dict preserving the shape expected by fetch_sector_headlines()
  KNOWN_ETF_TICKERS   — set[str]  used by features/engineer.py for asset-type detection

Fallback chain for unknown tickers
-----------------------------------
  1. Static TICKER_MAP (instant, no I/O)
  2. yfinance Ticker.info["sector"]  (network, cached for session)
  3. FMP /profile endpoint (network)
  4. "unknown"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

_log = logging.getLogger(__name__)


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TickerSectorInfo:
    sector: str           # key into SECTOR_CONFIG (e.g. "tech", "energy")
    primary_etf: str      # best single ETF proxy for sector exposure
    industry_etf: str | None = None    # finer sub-industry ETF (optional)
    driver_group: str | None = None    # macro driver for regime routing
    is_etf: bool = False               # True for ETF tickers themselves


# ── Sector configuration ──────────────────────────────────────────────────────
# Canonical sector keys, display names, ETF proxies and news keywords.
# Consumed by fetch_sector_headlines() and the SECTOR_MAP backward-compat export.

SECTOR_CONFIG: dict[str, dict] = {
    "energy": {
        "display_name": "Energy",
        "primary_etf": "XLE",
        "etfs": ["XLE"],
        "keywords": [
            "crude oil", "natural gas", "opec", "oil production", "energy sector",
            "oil prices", "drilling", "refinery", "pipeline",
        ],
    },
    "tech": {
        "display_name": "Technology",
        "primary_etf": "XLK",
        "etfs": ["XLK", "QQQ"],
        "keywords": [
            "semiconductor", "ai chip", "tech sector", "software spending",
            "cloud computing", "artificial intelligence", "data center",
        ],
    },
    "semis": {
        "display_name": "Semiconductors",
        "primary_etf": "SMH",
        "etfs": ["SMH", "SOXX", "XLK"],
        "keywords": [
            "chip shortage", "semiconductor demand", "wafer", "foundry",
            "nvidia", "advanced packaging", "hbm", "tsmc", "export controls",
        ],
    },
    "financials": {
        "display_name": "Financials",
        "primary_etf": "XLF",
        "etfs": ["XLF"],
        "keywords": [
            "federal reserve", "interest rates", "banking sector", "credit markets",
            "yield curve", "fed rate", "bank earnings", "loan growth",
        ],
    },
    "banks": {
        "display_name": "Banks",
        "primary_etf": "KBE",
        "etfs": ["KBE", "KRE", "XLF"],
        "keywords": [
            "bank earnings", "net interest margin", "deposit outflows",
            "loan losses", "regional bank", "commercial real estate",
        ],
    },
    "consumer_staples": {
        "display_name": "Consumer Staples",
        "primary_etf": "XLP",
        "etfs": ["XLP"],
        "keywords": [
            "consumer spending", "retail sales", "consumer confidence",
            "grocery", "household staples", "inflation impact",
        ],
    },
    "consumer_discretionary": {
        "display_name": "Consumer Discretionary",
        "primary_etf": "XLY",
        "etfs": ["XLY"],
        "keywords": [
            "consumer spending", "retail sales", "discretionary spending",
            "housing market", "auto sales", "travel demand",
        ],
    },
    "healthcare": {
        "display_name": "Healthcare",
        "primary_etf": "XLV",
        "etfs": ["XLV"],
        "keywords": [
            "fda approval", "drug pricing", "medicare", "healthcare sector",
            "clinical trial", "biotech", "health insurance",
        ],
    },
    "biotech": {
        "display_name": "Biotech",
        "primary_etf": "XBI",
        "etfs": ["XBI", "XLV"],
        "keywords": [
            "fda approval", "clinical trial", "phase 3", "drug approval",
            "biotech", "gene therapy", "pipeline data",
        ],
    },
    "clean_energy": {
        "display_name": "Clean Energy",
        "primary_etf": "ICLN",
        "etfs": ["ICLN"],
        "keywords": [
            "renewable energy", "solar", "battery storage", "clean energy",
            "wind power", "ev", "carbon credits", "inflation reduction act",
        ],
    },
    "industrials": {
        "display_name": "Industrials",
        "primary_etf": "XLI",
        "etfs": ["XLI"],
        "keywords": [
            "manufacturing", "aerospace", "defense spending", "infrastructure",
            "freight", "supply chain", "capex cycle",
        ],
    },
    "materials": {
        "display_name": "Materials",
        "primary_etf": "XLB",
        "etfs": ["XLB"],
        "keywords": [
            "copper prices", "steel", "lithium", "commodities", "mining",
            "chemical industry", "rare earth",
        ],
    },
    "utilities": {
        "display_name": "Utilities",
        "primary_etf": "XLU",
        "etfs": ["XLU"],
        "keywords": [
            "utility rates", "power grid", "electricity demand", "rate regulation",
            "interest rates", "dividend yield",
        ],
    },
    "real_estate": {
        "display_name": "Real Estate",
        "primary_etf": "VNQ",
        "etfs": ["VNQ"],
        "keywords": [
            "real estate", "reit", "commercial real estate", "office vacancy",
            "mortgage rates", "cap rates",
        ],
    },
    "comm_services": {
        "display_name": "Communication Services",
        "primary_etf": "XLC",
        "etfs": ["XLC"],
        "keywords": [
            "streaming", "digital advertising", "social media", "telecom",
            "broadband", "5g", "content spending",
        ],
    },
}


# ── Complete static ticker → sector info map ──────────────────────────────────
# Add new tickers here — no other file needs to change.

_SI = TickerSectorInfo   # shorthand

TICKER_MAP: dict[str, TickerSectorInfo] = {

    # ── Technology ─────────────────────────────────────────────────────────────
    "AAPL":  _SI("tech",   "XLK",  "QQQ",  "consumer_hardware"),
    "MSFT":  _SI("tech",   "XLK",  "QQQ",  "cloud_software"),
    "GOOGL": _SI("tech",   "XLK",  "QQQ",  "digital_advertising"),
    "GOOG":  _SI("tech",   "XLK",  "QQQ",  "digital_advertising"),
    "AMZN":  _SI("tech",   "XLK",  "QQQ",  "ecommerce_cloud"),
    "META":  _SI("comm_services", "XLC", "QQQ", "digital_advertising"),
    "TSLA":  _SI("consumer_discretionary", "XLY", None, "ev_battery"),
    "AI":    _SI("tech",   "XLK",  "QQQ",  "ai_software"),
    "PLTR":  _SI("tech",   "XLK",  "QQQ",  "ai_software"),
    "SNOW":  _SI("tech",   "XLK",  "QQQ",  "cloud_software"),
    "CRM":   _SI("tech",   "XLK",  "QQQ",  "cloud_software"),
    "NOW":   _SI("tech",   "XLK",  "QQQ",  "cloud_software"),
    "ORCL":  _SI("tech",   "XLK",  "QQQ",  "cloud_software"),
    "IBM":   _SI("tech",   "XLK",  None,   "cloud_software"),
    "ADBE":  _SI("tech",   "XLK",  "QQQ",  "cloud_software"),
    "INTU":  _SI("tech",   "XLK",  "QQQ",  "cloud_software"),

    # ── Semiconductors ─────────────────────────────────────────────────────────
    "NVDA":  _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "AMD":   _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "INTC":  _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "AVGO":  _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "QCOM":  _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "AMAT":  _SI("semis",  "XLK",  "SOXX", "semiconductor_equipment"),
    "LRCX":  _SI("semis",  "XLK",  "SOXX", "semiconductor_equipment"),
    "KLAC":  _SI("semis",  "XLK",  "SOXX", "semiconductor_equipment"),
    "MRVL":  _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "MU":    _SI("semis",  "XLK",  "SMH",  "memory_chips"),
    "NXPI":  _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "TXN":   _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "ON":    _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "MCHP":  _SI("semis",  "XLK",  "SMH",  "semiconductors"),
    "ADI":   _SI("semis",  "XLK",  "SMH",  "semiconductors"),

    # ── Energy ─────────────────────────────────────────────────────────────────
    "XOM":   _SI("energy", "XLE",  None,   "crude_oil"),
    "CVX":   _SI("energy", "XLE",  None,   "crude_oil"),
    "COP":   _SI("energy", "XLE",  None,   "crude_oil"),
    "EOG":   _SI("energy", "XLE",  None,   "crude_oil"),
    "FANG":  _SI("energy", "XLE",  None,   "crude_oil"),
    "OXY":   _SI("energy", "XLE",  None,   "crude_oil"),
    "NOG":   _SI("energy", "XLE",  None,   "crude_oil"),
    "SM":    _SI("energy", "XLE",  None,   "crude_oil"),
    "CRC":   _SI("energy", "XLE",  None,   "crude_oil"),
    "MRO":   _SI("energy", "XLE",  None,   "crude_oil"),
    "DVN":   _SI("energy", "XLE",  None,   "crude_oil"),
    "MTDR":  _SI("energy", "XLE",  None,   "crude_oil"),
    "AR":    _SI("energy", "XLE",  None,   "natural_gas"),
    "MPC":   _SI("energy", "XLE",  None,   "refined_products"),
    "PSX":   _SI("energy", "XLE",  None,   "refined_products"),
    "VLO":   _SI("energy", "XLE",  None,   "refined_products"),
    "PBF":   _SI("energy", "XLE",  None,   "refined_products"),
    "SLB":   _SI("energy", "XLE",  None,   "oilfield_services"),
    "HAL":   _SI("energy", "XLE",  None,   "oilfield_services"),
    "WFRD":  _SI("energy", "XLE",  None,   "oilfield_services"),
    "BKR":   _SI("energy", "XLE",  None,   "oilfield_services"),

    # ── Financials ─────────────────────────────────────────────────────────────
    "JPM":   _SI("banks",       "XLF", "KBE", "interest_rates"),
    "BAC":   _SI("banks",       "XLF", "KBE", "interest_rates"),
    "WFC":   _SI("banks",       "XLF", "KBE", "interest_rates"),
    "C":     _SI("banks",       "XLF", "KBE", "interest_rates"),
    "USB":   _SI("banks",       "XLF", "KRE", "interest_rates"),
    "PNC":   _SI("banks",       "XLF", "KRE", "interest_rates"),
    "GS":    _SI("financials",  "XLF", None,  "investment_banking"),
    "MS":    _SI("financials",  "XLF", None,  "investment_banking"),
    "BLK":   _SI("financials",  "XLF", None,  "asset_management"),
    "CME":   _SI("financials",  "XLF", None,  "derivatives_exchange"),
    "SCHW":  _SI("financials",  "XLF", None,  "interest_rates"),
    "AXP":   _SI("financials",  "XLF", None,  "consumer_credit"),
    "V":     _SI("financials",  "XLF", None,  "payments"),
    "MA":    _SI("financials",  "XLF", None,  "payments"),
    "PYPL":  _SI("financials",  "XLF", None,  "payments"),

    # ── Consumer Staples ───────────────────────────────────────────────────────
    "WMT":   _SI("consumer_staples", "XLP", None, "consumer_spending"),
    "COST":  _SI("consumer_staples", "XLP", None, "consumer_spending"),
    "TGT":   _SI("consumer_staples", "XLP", None, "consumer_spending"),
    "DG":    _SI("consumer_staples", "XLP", None, "consumer_spending"),
    "KO":    _SI("consumer_staples", "XLP", None, "consumer_spending"),
    "PEP":   _SI("consumer_staples", "XLP", None, "consumer_spending"),
    "PG":    _SI("consumer_staples", "XLP", None, "consumer_spending"),

    # ── Consumer Discretionary ─────────────────────────────────────────────────
    "TJX":   _SI("consumer_discretionary", "XLY", None, "consumer_spending"),
    "HD":    _SI("consumer_discretionary", "XLY", None, "housing"),
    "LOW":   _SI("consumer_discretionary", "XLY", None, "housing"),
    "ROST":  _SI("consumer_discretionary", "XLY", None, "consumer_spending"),
    "NKE":   _SI("consumer_discretionary", "XLY", None, "consumer_spending"),
    "SBUX":  _SI("consumer_discretionary", "XLY", None, "consumer_spending"),
    "MCD":   _SI("consumer_discretionary", "XLY", None, "consumer_spending"),
    "LULU":  _SI("consumer_discretionary", "XLY", None, "consumer_spending"),
    "BKNG":  _SI("consumer_discretionary", "XLY", None, "travel_demand"),

    # ── Healthcare ─────────────────────────────────────────────────────────────
    "JNJ":   _SI("healthcare", "XLV", None,  "pharma_regulatory"),
    "UNH":   _SI("healthcare", "XLV", None,  "health_insurance"),
    "LLY":   _SI("healthcare", "XLV", None,  "pharma_regulatory"),
    "PFE":   _SI("healthcare", "XLV", None,  "pharma_regulatory"),
    "MRK":   _SI("healthcare", "XLV", None,  "pharma_regulatory"),
    "ABBV":  _SI("healthcare", "XLV", None,  "pharma_regulatory"),
    "TMO":   _SI("healthcare", "XLV", None,  "life_science_tools"),
    "DHR":   _SI("healthcare", "XLV", None,  "life_science_tools"),
    "MDT":   _SI("healthcare", "XLV", None,  "medical_devices"),
    "ABT":   _SI("healthcare", "XLV", None,  "medical_devices"),

    # ── Biotech ────────────────────────────────────────────────────────────────
    "MRNA":  _SI("biotech", "XBI", "XLV", "pharma_regulatory"),
    "BIIB":  _SI("biotech", "XBI", "XLV", "pharma_regulatory"),
    "GILD":  _SI("biotech", "XBI", "XLV", "pharma_regulatory"),
    "REGN":  _SI("biotech", "XBI", "XLV", "pharma_regulatory"),
    "VRTX":  _SI("biotech", "XBI", "XLV", "pharma_regulatory"),
    "LQDA":  _SI("biotech", "XBI", "XLV", "pharma_regulatory"),

    # ── Clean Energy ───────────────────────────────────────────────────────────
    "RUN":   _SI("clean_energy", "ICLN", None, "solar_policy"),
    "STEM":  _SI("clean_energy", "ICLN", None, "battery_storage"),
    "IREN":  _SI("clean_energy", "ICLN", None, "energy_transition"),
    "ENPH":  _SI("clean_energy", "ICLN", None, "solar_policy"),
    "SEDG":  _SI("clean_energy", "ICLN", None, "solar_policy"),
    "NEE":   _SI("clean_energy", "ICLN", "XLU", "renewable_power"),
    "FSLR":  _SI("clean_energy", "ICLN", None, "solar_policy"),

    # ── Industrials ────────────────────────────────────────────────────────────
    "BA":    _SI("industrials", "XLI", None, "aerospace_defense"),
    "RTX":   _SI("industrials", "XLI", None, "aerospace_defense"),
    "LMT":   _SI("industrials", "XLI", None, "aerospace_defense"),
    "GE":    _SI("industrials", "XLI", None, "industrials_cycle"),
    "HON":   _SI("industrials", "XLI", None, "industrials_cycle"),
    "CAT":   _SI("industrials", "XLI", None, "industrials_cycle"),
    "DE":    _SI("industrials", "XLI", None, "agriculture"),
    "UPS":   _SI("industrials", "XLI", None, "freight"),
    "FDX":   _SI("industrials", "XLI", None, "freight"),
    "DAL":   _SI("industrials", "XLI", None, "travel_demand"),
    "UAL":   _SI("industrials", "XLI", None, "travel_demand"),

    # ── Materials ──────────────────────────────────────────────────────────────
    "FCX":   _SI("materials", "XLB", None, "copper"),
    "NEM":   _SI("materials", "XLB", "GLD", "gold"),
    "ALB":   _SI("materials", "XLB", None, "lithium"),
    "MP":    _SI("materials", "XLB", None, "rare_earth"),

    # ── Utilities ──────────────────────────────────────────────────────────────
    "DUK":   _SI("utilities", "XLU", None, "interest_rates"),
    "SO":    _SI("utilities", "XLU", None, "interest_rates"),
    "D":     _SI("utilities", "XLU", None, "interest_rates"),

    # ── Communication Services ────────────────────────────────────────────────
    "NFLX":  _SI("comm_services", "XLC", None, "streaming"),
    "DIS":   _SI("comm_services", "XLC", None, "streaming"),
    "T":     _SI("comm_services", "XLC", None, "telecom"),
    "VZ":    _SI("comm_services", "XLC", None, "telecom"),
    "CMCSA": _SI("comm_services", "XLC", None, "telecom"),

    # ── ETFs — flagged is_etf=True so they skip fundamental enrichment ─────────
    "SPY":   _SI("broad_market", "SPY",  None, None, is_etf=True),
    "VOO":   _SI("broad_market", "SPY",  None, None, is_etf=True),
    "IVV":   _SI("broad_market", "SPY",  None, None, is_etf=True),
    "QQQ":   _SI("tech",         "QQQ",  None, None, is_etf=True),
    "DIA":   _SI("broad_market", "DIA",  None, None, is_etf=True),
    "IWM":   _SI("broad_market", "IWM",  None, None, is_etf=True),
    "VTI":   _SI("broad_market", "VTI",  None, None, is_etf=True),
    "XLK":   _SI("tech",         "XLK",  None, None, is_etf=True),
    "XLF":   _SI("financials",   "XLF",  None, None, is_etf=True),
    "XLE":   _SI("energy",       "XLE",  None, None, is_etf=True),
    "XLV":   _SI("healthcare",   "XLV",  None, None, is_etf=True),
    "XLI":   _SI("industrials",  "XLI",  None, None, is_etf=True),
    "XLP":   _SI("consumer_staples",      "XLP", None, None, is_etf=True),
    "XLY":   _SI("consumer_discretionary","XLY", None, None, is_etf=True),
    "XLB":   _SI("materials",    "XLB",  None, None, is_etf=True),
    "XLU":   _SI("utilities",    "XLU",  None, None, is_etf=True),
    "XLC":   _SI("comm_services","XLC",  None, None, is_etf=True),
    "VNQ":   _SI("real_estate",  "VNQ",  None, None, is_etf=True),
    "ARKK":  _SI("tech",         "ARKK", None, None, is_etf=True),
    "SMH":   _SI("semis",        "SMH",  None, None, is_etf=True),
    "SOXX":  _SI("semis",        "SOXX", None, None, is_etf=True),
    "KRE":   _SI("banks",        "KRE",  None, None, is_etf=True),
    "KBE":   _SI("banks",        "KBE",  None, None, is_etf=True),
    "XBI":   _SI("biotech",      "XBI",  None, None, is_etf=True),
    "TLT":   _SI("broad_market", "TLT",  None, "interest_rates", is_etf=True),
    "GLD":   _SI("materials",    "GLD",  None, "gold", is_etf=True),
    "SLV":   _SI("materials",    "SLV",  None, "silver", is_etf=True),
    "USO":   _SI("energy",       "USO",  None, "crude_oil", is_etf=True),
    "ICLN":  _SI("clean_energy", "ICLN", None, None, is_etf=True),
}


# ── Backward-compatible derived maps ─────────────────────────────────────────

TICKER_TO_SECTOR: dict[str, str] = {
    ticker: info.sector
    for ticker, info in TICKER_MAP.items()
    if not info.is_etf
}

# Shapes preserved from the old SECTOR_MAP in data/fetch.py so that
# fetch_sector_headlines(sector) continues to work without changes.
SECTOR_MAP: dict[str, dict] = {
    sector: {
        "tickers": {
            t for t, i in TICKER_MAP.items()
            if i.sector == sector and not i.is_etf
        },
        "etfs": cfg["etfs"],
        "keywords": cfg["keywords"],
    }
    for sector, cfg in SECTOR_CONFIG.items()
}

# Full set of ETF tickers for asset-type detection in features/engineer.py
KNOWN_ETF_TICKERS: set[str] = {
    ticker for ticker, info in TICKER_MAP.items() if info.is_etf
}


# ── Helper functions ──────────────────────────────────────────────────────────

def get_sector(ticker: str) -> str:
    """Return the sector key for a ticker, falling back through live data sources.

    Returns "unknown" if all sources fail.
    """
    t = ticker.upper().strip()
    info = TICKER_MAP.get(t)
    if info is not None:
        return info.sector
    return _sector_from_live(t)


def get_sector_etf(ticker: str) -> str | None:
    """Return the primary sector ETF for a ticker (e.g. XLK for AAPL)."""
    t = ticker.upper().strip()
    info = TICKER_MAP.get(t)
    if info is not None:
        return info.primary_etf
    sector = _sector_from_live(t)
    return SECTOR_CONFIG.get(sector, {}).get("primary_etf")


def get_industry_etf(ticker: str) -> str | None:
    """Return the industry sub-ETF for a ticker (e.g. SMH for NVDA), or None."""
    t = ticker.upper().strip()
    info = TICKER_MAP.get(t)
    return info.industry_etf if info else None


def get_driver_group(ticker: str) -> str | None:
    """Return the macro driver group string for a ticker (e.g. 'crude_oil')."""
    t = ticker.upper().strip()
    info = TICKER_MAP.get(t)
    return info.driver_group if info else None


def get_all_required_etfs(ticker_universe: list[str]) -> list[str]:
    """Return sorted list of all sector + industry ETFs needed for a universe.

    Used by refresh_universe() to ensure ETF price history is in the DB
    before feature engineering starts.
    """
    etfs: set[str] = set()
    for ticker in ticker_universe:
        t = ticker.upper().strip()
        info = TICKER_MAP.get(t)
        if info:
            etfs.add(info.primary_etf)
            if info.industry_etf:
                etfs.add(info.industry_etf)
        else:
            sector = _sector_from_live(t)
            etf = SECTOR_CONFIG.get(sector, {}).get("primary_etf")
            if etf:
                etfs.add(etf)
    # Always include broad market benchmarks used by feature engineering
    etfs.update({"SPY", "QQQ"})
    return sorted(etfs)


def is_etf(ticker: str) -> bool:
    """Return True if the ticker is a known ETF."""
    t = ticker.upper().strip()
    info = TICKER_MAP.get(t)
    return info.is_etf if info else False


def get_sector_display_name(sector_key: str) -> str:
    """Convert a sector key to a human-readable name (e.g. 'tech' → 'Technology')."""
    return SECTOR_CONFIG.get(sector_key, {}).get("display_name", sector_key.replace("_", " ").title())


# ── Fallback: live data lookups ───────────────────────────────────────────────
# Network calls are cached per process — same ticker won't be queried twice.

@lru_cache(maxsize=512)
def _sector_from_live(ticker: str) -> str:
    """Try yfinance → FMP profile → 'unknown'. Result cached per process."""
    sector = _sector_from_yfinance(ticker)
    if sector and sector != "unknown":
        return _normalize_sector(sector)
    sector = _sector_from_fmp(ticker)
    if sector and sector != "unknown":
        return _normalize_sector(sector)
    _log.debug("No sector mapping found for %s — returning 'unknown'", ticker)
    return "unknown"


def _sector_from_yfinance(ticker: str) -> str:
    try:
        import yfinance as yf
        info: dict[str, Any] = yf.Ticker(ticker).info or {}
        return str(info.get("sector") or "").strip()
    except Exception:
        return ""


def _sector_from_fmp(ticker: str) -> str:
    try:
        from src.config import FMP_API_KEY
        if not FMP_API_KEY:
            return ""
        import requests
        resp = requests.get(
            f"https://financialmodelingprep.com/stable/profile",
            params={"symbol": ticker, "apikey": FMP_API_KEY},
            timeout=10,
        )
        data = resp.json() if resp.status_code == 200 else []
        if isinstance(data, list) and data:
            return str(data[0].get("sector") or "").strip()
    except Exception:
        pass
    return ""


# Map yfinance/FMP canonical sector strings → our internal sector keys
_SECTOR_NORMALIZE: dict[str, str] = {
    "technology": "tech",
    "information technology": "tech",
    "semiconductors": "semis",
    "semiconductor": "semis",
    "energy": "energy",
    "oil & gas": "energy",
    "oil gas and consumable fuels": "energy",
    "financials": "financials",
    "financial services": "financials",
    "banks": "banks",
    "banking": "banks",
    "consumer staples": "consumer_staples",
    "consumer defensive": "consumer_staples",
    "consumer discretionary": "consumer_discretionary",
    "consumer cyclical": "consumer_discretionary",
    "healthcare": "healthcare",
    "health care": "healthcare",
    "biotechnology": "biotech",
    "industrials": "industrials",
    "materials": "materials",
    "basic materials": "materials",
    "utilities": "utilities",
    "real estate": "real_estate",
    "communication services": "comm_services",
    "telecommunications": "comm_services",
}


def _normalize_sector(raw: str) -> str:
    return _SECTOR_NORMALIZE.get(raw.lower().strip(), "unknown")
