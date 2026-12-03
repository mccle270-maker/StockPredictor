"""Tests for data/sectors.py — the centralized ticker sector mapping."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from data.sectors import (
    TICKER_MAP,
    TICKER_TO_SECTOR,
    SECTOR_MAP,
    SECTOR_CONFIG,
    KNOWN_ETF_TICKERS,
    TickerSectorInfo,
    get_sector,
    get_sector_etf,
    get_industry_etf,
    get_driver_group,
    get_all_required_etfs,
    get_sector_display_name,
    is_etf,
)


# ── Basic structure ───────────────────────────────────────────────────────────

class TestTickerMap:
    def test_all_values_are_ticker_sector_info(self):
        for ticker, info in TICKER_MAP.items():
            assert isinstance(info, TickerSectorInfo), f"{ticker} has wrong type"

    def test_all_tickers_uppercase(self):
        for ticker in TICKER_MAP:
            assert ticker == ticker.upper(), f"{ticker} is not uppercase"

    def test_all_primary_etfs_are_known(self):
        for ticker, info in TICKER_MAP.items():
            if not info.is_etf:
                assert info.primary_etf in TICKER_MAP, (
                    f"{ticker}.primary_etf={info.primary_etf} is not in TICKER_MAP"
                )

    def test_all_industry_etfs_are_known_or_none(self):
        for ticker, info in TICKER_MAP.items():
            if info.industry_etf is not None:
                assert info.industry_etf in TICKER_MAP, (
                    f"{ticker}.industry_etf={info.industry_etf} is not in TICKER_MAP"
                )

    def test_all_sectors_exist_in_sector_config(self):
        special = {"broad_market"}  # used for generic ETFs, not in SECTOR_CONFIG
        for ticker, info in TICKER_MAP.items():
            if info.sector not in special:
                assert info.sector in SECTOR_CONFIG, (
                    f"{ticker}.sector={info.sector!r} is not in SECTOR_CONFIG"
                )


# ── User-specified examples ───────────────────────────────────────────────────

class TestUserExamples:
    def test_aapl_tech_xlk_qqq(self):
        assert get_sector("AAPL") == "tech"
        assert get_sector_etf("AAPL") == "XLK"
        assert get_industry_etf("AAPL") == "QQQ"

    def test_nvda_semis_xlk_smh(self):
        assert get_sector("NVDA") == "semis"
        assert get_sector_etf("NVDA") == "XLK"
        assert get_industry_etf("NVDA") == "SMH"

    def test_jpm_banks_xlf_kbe(self):
        assert get_sector("JPM") == "banks"
        assert get_sector_etf("JPM") == "XLF"
        assert get_industry_etf("JPM") == "KBE"

    def test_energy_tickers_use_xle(self):
        for ticker in ["XOM", "CVX", "PSX", "OXY", "SLB", "WFRD", "CRC"]:
            assert get_sector_etf(ticker) == "XLE", f"{ticker} should use XLE"

    def test_energy_tickers_in_energy_sector(self):
        for ticker in ["XOM", "CVX", "COP", "EOG", "OXY", "SLB", "HAL"]:
            assert get_sector(ticker) == "energy", f"{ticker} should be energy"

    def test_wmt_consumer_staples(self):
        assert get_sector("WMT") == "consumer_staples"
        assert get_sector_etf("WMT") == "XLP"

    def test_tgt_cost_consumer_staples(self):
        for ticker in ["TGT", "COST"]:
            assert get_sector(ticker) == "consumer_staples"
            assert get_sector_etf(ticker) == "XLP"

    def test_tjx_hd_consumer_discretionary(self):
        for ticker in ["TJX", "HD", "LOW", "ROST"]:
            assert get_sector(ticker) == "consumer_discretionary"
            assert get_sector_etf(ticker) == "XLY"


# ── Helper functions ──────────────────────────────────────────────────────────

class TestHelpers:
    def test_get_sector_case_insensitive(self):
        assert get_sector("aapl") == get_sector("AAPL")
        assert get_sector("nvda") == get_sector("NVDA")

    def test_get_sector_unknown_ticker(self):
        result = get_sector("ZZZZNOTREAL999")
        assert isinstance(result, str)

    def test_get_sector_etf_returns_string_or_none(self):
        result = get_sector_etf("AAPL")
        assert isinstance(result, str)

    def test_get_industry_etf_none_for_most_energy(self):
        assert get_industry_etf("XOM") is None

    def test_get_driver_group_crude_oil(self):
        assert get_driver_group("XOM") == "crude_oil"
        assert get_driver_group("CVX") == "crude_oil"

    def test_get_driver_group_semiconductors(self):
        assert get_driver_group("NVDA") == "semiconductors"
        assert get_driver_group("AMD") == "semiconductors"

    def test_get_driver_group_unknown(self):
        result = get_driver_group("ZZNOTREAL")
        assert result is None

    def test_is_etf_true_for_etfs(self):
        for etf in ["SPY", "QQQ", "XLK", "XLE", "SMH"]:
            assert is_etf(etf) is True, f"{etf} should be flagged is_etf"

    def test_is_etf_false_for_stocks(self):
        for stock in ["AAPL", "NVDA", "JPM", "XOM"]:
            assert is_etf(stock) is False, f"{stock} should not be flagged is_etf"


# ── get_all_required_etfs ─────────────────────────────────────────────────────

class TestGetAllRequiredEtfs:
    def test_returns_sorted_list(self):
        etfs = get_all_required_etfs(["AAPL", "NVDA"])
        assert etfs == sorted(etfs)

    def test_includes_primary_etf(self):
        etfs = get_all_required_etfs(["AAPL"])
        assert "XLK" in etfs

    def test_includes_industry_etf(self):
        etfs = get_all_required_etfs(["NVDA"])
        assert "SMH" in etfs

    def test_always_includes_spy_and_qqq(self):
        etfs = get_all_required_etfs(["XOM"])  # energy ticker has no QQQ link
        assert "SPY" in etfs
        assert "QQQ" in etfs

    def test_deduplicates(self):
        etfs = get_all_required_etfs(["AAPL", "MSFT", "GOOGL"])
        assert len(etfs) == len(set(etfs))

    def test_empty_universe(self):
        etfs = get_all_required_etfs([])
        assert "SPY" in etfs   # always included
        assert "QQQ" in etfs

    def test_mixed_universe(self):
        etfs = get_all_required_etfs(["AAPL", "XOM", "JPM", "NVDA"])
        assert "XLK" in etfs
        assert "XLE" in etfs
        assert "XLF" in etfs
        assert "SMH" in etfs


# ── Backward-compatible exports ───────────────────────────────────────────────

class TestBackwardCompatExports:
    def test_ticker_to_sector_has_existing_tickers(self):
        for ticker in ["XOM", "CVX", "AAPL", "MSFT", "JPM", "WMT"]:
            assert ticker in TICKER_TO_SECTOR, f"{ticker} missing from TICKER_TO_SECTOR"

    def test_ticker_to_sector_excludes_etfs(self):
        for etf in ["SPY", "QQQ", "XLK", "XLE"]:
            assert etf not in TICKER_TO_SECTOR, f"ETF {etf} should not be in TICKER_TO_SECTOR"

    def test_sector_map_has_expected_keys(self):
        for key in ["energy", "tech", "financials", "healthcare", "clean_energy"]:
            assert key in SECTOR_MAP, f"sector key {key!r} missing from SECTOR_MAP"

    def test_sector_map_has_etfs_list(self):
        for sector, cfg in SECTOR_MAP.items():
            assert "etfs" in cfg, f"{sector} missing 'etfs'"
            assert isinstance(cfg["etfs"], list)
            assert len(cfg["etfs"]) >= 1

    def test_sector_map_has_keywords(self):
        for sector, cfg in SECTOR_MAP.items():
            assert "keywords" in cfg
            assert len(cfg["keywords"]) >= 1

    def test_known_etf_tickers_set(self):
        assert isinstance(KNOWN_ETF_TICKERS, set)
        for etf in ["SPY", "QQQ", "XLK", "XLE", "SMH", "SOXX", "KRE", "TLT"]:
            assert etf in KNOWN_ETF_TICKERS, f"{etf} missing from KNOWN_ETF_TICKERS"

    def test_known_etf_tickers_excludes_stocks(self):
        for stock in ["AAPL", "NVDA", "XOM", "JPM"]:
            assert stock not in KNOWN_ETF_TICKERS


# ── Sector display names ──────────────────────────────────────────────────────

class TestSectorDisplayNames:
    def test_known_sectors(self):
        assert get_sector_display_name("tech") == "Technology"
        assert get_sector_display_name("energy") == "Energy"
        assert get_sector_display_name("financials") == "Financials"
        assert get_sector_display_name("healthcare") == "Healthcare"

    def test_unknown_sector_title_cases(self):
        result = get_sector_display_name("my_custom_sector")
        assert isinstance(result, str)
        assert len(result) > 0
