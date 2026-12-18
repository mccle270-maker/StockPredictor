"""
Data Aggregator - Combines multiple data sources with fallback chains.
"""
from __future__ import annotations

import pandas as pd
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from datetime import datetime
import logging

from .cache_manager import CacheManager, get_cache, CacheConfig
from .providers.base import ProviderResponse
from .providers.yfinance_provider import YFinanceProvider
from .providers.tiingo_provider import TiingoProvider
from .providers.finnhub_provider import FinnhubProvider
from .providers.sec_edgar_provider import SECEdgarProvider
from .providers.alphavantage_provider import AlphaVantageProvider
from .providers.alpaca_provider import AlpacaProvider


logger = logging.getLogger(__name__)


@dataclass
class AggregatorConfig:
    """Configuration for data aggregator."""
    # Provider priority for price data
    # yfinance is primary - fast, free, reliable
    # Alpaca demoted - currently under maintenance (2026-04-01)
    # Alpha Vantage removed - now premium-only, always rate-limited
    # Stooq removed - returns empty data
    price_providers: List[str] = field(default_factory=lambda: [
        "yfinance",     # Primary - fast, free, reliable
        "tiingo",       # Backup - good data quality, requires key
        "finnhub",      # Backup - usable daily candles
        "alpaca",       # Demoted - under maintenance, may hang
    ])
    
    # Provider priority for fundamentals
    # Alpha Vantage removed - premium-only
    fundamentals_providers: List[str] = field(default_factory=lambda: [
        "finnhub",      # Primary fundamentals fallback
        "sec_edgar",    # Official SEC data (slower but free)
        "tiingo",       # Backup - limited fundamentals
        "yfinance",     # Last resort - often rate limited
    ])
    
    # Provider priority for sentiment
    sentiment_providers: List[str] = field(default_factory=lambda: [
        "finnhub",      # News sentiment, insider, analyst recs
        "tiingo",       # Backup news source
    ])
    
    # Enable caching
    use_cache: bool = True
    
    # Fail over to next provider on any error
    failover_on_error: bool = True


class DataAggregator:
    """
    Multi-source data aggregator with fallback chains.
    
    Features:
    - Automatic failover between providers
    - Aggressive caching
    - Unified output format
    - Health monitoring
    """
    
    def __init__(
        self,
        config: Optional[AggregatorConfig] = None,
        cache: Optional[CacheManager] = None,
    ):
        self.config = config or AggregatorConfig()
        self.cache = cache or get_cache()
        
        # Initialize all providers
        self._providers = {
            "alpaca": AlpacaProvider(),
            "yfinance": YFinanceProvider(),
            "tiingo": TiingoProvider(),
            "finnhub": FinnhubProvider(),
            "sec_edgar": SECEdgarProvider(),
            "alphavantage": AlphaVantageProvider(),
        }
        
        # Track provider health
        self._provider_stats: Dict[str, Dict[str, int]] = {
            name: {"success": 0, "failure": 0}
            for name in self._providers
        }
    
    def get_price_history(
        self,
        ticker: str,
        period: str = "2y",
        interval: str = "1d",
        use_cache: bool = True,
    ) -> Optional[pd.DataFrame]:
        """
        Get price history with automatic fallback.
        
        Args:
            ticker: Stock ticker symbol
            period: Time period (1mo, 3mo, 6mo, 1y, 2y, 5y, max)
            interval: Data interval (1d, 1h, etc.)
            use_cache: Whether to use cached data
            
        Returns:
            DataFrame with OHLCV data or None if all sources fail
        """
        # Check cache first
        if use_cache and self.config.use_cache:
            cached = self.cache.get("price", ticker, period=period, interval=interval)
            if cached is not None:
                logger.debug(f"Cache hit for {ticker} price history")
                return cached
        
        # Try providers in order
        for provider_name in self.config.price_providers:
            provider = self._providers.get(provider_name)
            if not provider or not provider.is_available():
                continue
            
            try:
                response = provider.get_price_history(ticker, period=period, interval=interval)
                
                if response.success and response.data is not None:
                    df = response.data
                    
                    # Normalize column names
                    df = self._normalize_price_columns(df)
                    
                    # Cache successful result
                    if use_cache and self.config.use_cache:
                        self.cache.set("price", ticker, df, period=period, interval=interval)
                    
                    try:
                        df.attrs["source"] = provider_name
                    except Exception:
                        pass
                    self._provider_stats[provider_name]["success"] += 1
                    logger.info(f"Got {ticker} prices from {provider_name}")
                    return df
                    
            except Exception as e:
                logger.warning(f"Provider {provider_name} failed for {ticker}: {e}")
                self._provider_stats[provider_name]["failure"] += 1
                
                if not self.config.failover_on_error:
                    break
        
        logger.error(f"All providers failed for {ticker} price history")
        return None
    
    def get_fundamentals(
        self,
        ticker: str,
        use_cache: bool = True,
        price_history: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Get fundamentals with automatic fallback and merging.
        
        Multiple sources are combined to get the most complete data.
        
        Args:
            ticker: Stock ticker symbol
            use_cache: Whether to use cached data
            
        Returns:
            Dictionary with fundamental data
        """
        # Check cache first
        if use_cache and self.config.use_cache:
            cached = self.cache.get("fundamentals", ticker)
            if cached is not None:
                logger.debug(f"Cache hit for {ticker} fundamentals")
                return cached
        
        combined = {}
        sources_used = []
        last_close = self._extract_last_close(price_history)
        
        # Try providers in order, merging results
        for provider_name in self.config.fundamentals_providers:
            provider = self._providers.get(provider_name)
            if not provider or not provider.is_available():
                continue
            
            try:
                response = provider.get_fundamentals(ticker)
                
                if response.success and response.data:
                    # Merge new data (don't overwrite existing)
                    for key, value in response.data.items():
                        if key not in combined or combined[key] is None:
                            combined[key] = value

                    combined = self._derive_fundamental_fields(combined, last_close)
                    
                    sources_used.append(provider_name)
                    self._provider_stats[provider_name]["success"] += 1
                    
                    # Stop only when the record is actually reasonably complete.
                    if self._fundamental_quality_score(combined) >= 6:
                        break
                        
            except Exception as e:
                logger.warning(f"Provider {provider_name} failed for {ticker} fundamentals: {e}")
                self._provider_stats[provider_name]["failure"] += 1
        
        if combined:
            combined["_sources"] = sources_used
            combined["_timestamp"] = datetime.now().isoformat()
            
            # Cache successful result
            if use_cache and self.config.use_cache:
                self.cache.set("fundamentals", ticker, combined)
            
            logger.info(f"Got {ticker} fundamentals from {sources_used}")
        else:
            logger.error(f"All providers failed for {ticker} fundamentals")
        
        return combined

    def get_news(
        self,
        ticker: str,
        days: int = 7,
        limit: int = 50,
        use_cache: bool = True,
    ) -> List[Dict[str, Any]]:
        cache_key = f"{ticker.upper()}_{days}_{limit}"
        if use_cache and self.config.use_cache:
            cached = self.cache.get("news", cache_key)
            if cached is not None:
                return cached

        merged: List[Dict[str, Any]] = []
        seen = set()

        for provider_name in self.config.sentiment_providers:
            provider = self._providers.get(provider_name)
            if not provider or not provider.is_available() or not hasattr(provider, "get_news"):
                continue

            try:
                response = provider.get_news(ticker, days=days)
                if response.success and response.data:
                    normalized = self._normalize_news_items(response.data, provider_name)
                    for item in normalized:
                        dedupe_key = (
                            str(item.get("headline") or item.get("title") or "").strip().lower(),
                            str(item.get("published_at") or item.get("datetime") or ""),
                        )
                        if dedupe_key in seen:
                            continue
                        seen.add(dedupe_key)
                        merged.append(item)
                self._provider_stats[provider_name]["success"] += 1
            except Exception as e:
                logger.warning(f"News provider {provider_name} failed for {ticker}: {e}")
                self._provider_stats[provider_name]["failure"] += 1

        merged = sorted(
            merged,
            key=lambda item: str(item.get("published_at") or item.get("datetime") or ""),
            reverse=True,
        )[:limit]

        if use_cache and self.config.use_cache and merged:
            self.cache.set("news", cache_key, merged)
        return merged
    
    def get_sentiment(
        self,
        ticker: str,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Get sentiment data (news, social, etc.)."""
        # Check cache first
        if use_cache and self.config.use_cache:
            cached = self.cache.get("sentiment", ticker)
            if cached is not None:
                return cached
        
        for provider_name in self.config.sentiment_providers:
            provider = self._providers.get(provider_name)
            if not provider or not provider.is_available():
                continue
            
            try:
                # Finnhub has get_sentiment method
                if hasattr(provider, "get_sentiment"):
                    response = provider.get_sentiment(ticker)
                    
                    if response.success and response.data:
                        result = response.data
                        result["_source"] = provider_name
                        result["_timestamp"] = datetime.now().isoformat()
                        
                        if use_cache and self.config.use_cache:
                            self.cache.set("sentiment", ticker, result)
                        
                        return result
                        
            except Exception as e:
                logger.warning(f"Sentiment provider {provider_name} failed: {e}")
        
        return {}
    
    def _normalize_price_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize price DataFrame columns to standard names."""
        column_mapping = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
            "adj close": "Adj Close",
            "adjclose": "Adj Close",
            "adjusted_close": "Adj Close",
        }
        
        # Lowercase all columns first
        df.columns = [c.lower() if isinstance(c, str) else c for c in df.columns]
        
        # Rename to standard names
        new_columns = {}
        for col in df.columns:
            col_lower = col.lower() if isinstance(col, str) else col
            if col_lower in column_mapping:
                new_columns[col] = column_mapping[col_lower]
        
        if new_columns:
            df = df.rename(columns=new_columns)
        
        return df
    
    def _has_key_fundamentals(self, data: Dict) -> bool:
        """Check if we have the key fundamental metrics."""
        key_metrics = ["fund_pe_trailing", "fund_pb", "fund_marketcap"]
        return all(data.get(m) not in (None, 0, 0.0) for m in key_metrics)

    def _fundamental_quality_score(self, data: Dict[str, Any]) -> int:
        fields = [
            "fund_pe_trailing",
            "fund_pb",
            "fund_marketcap",
            "fund_eps_ttm",
            "fund_revenue",
            "fund_revenue_growth",
            "fund_debt_to_equity",
            "fund_book_value_per_share",
            "fund_current_ratio",
        ]
        return sum(1 for field in fields if data.get(field) not in (None, 0, 0.0, ""))

    def _extract_last_close(self, price_history: Optional[pd.DataFrame]) -> Optional[float]:
        if price_history is None or price_history.empty or "Close" not in price_history.columns:
            return None
        try:
            return float(pd.to_numeric(price_history["Close"], errors="coerce").dropna().iloc[-1])
        except Exception:
            return None

    def _derive_fundamental_fields(self, data: Dict[str, Any], last_close: Optional[float]) -> Dict[str, Any]:
        out = dict(data)

        eps = out.get("fund_eps_ttm") or out.get("fund_eps_diluted") or out.get("fund_eps_basic")
        if out.get("fund_pe_trailing") in (None, 0, 0.0) and last_close and eps not in (None, 0, 0.0):
            try:
                out["fund_pe_trailing"] = float(last_close) / float(eps)
            except Exception:
                pass

        book_value_per_share = out.get("fund_book_value_per_share")
        if out.get("fund_pb") in (None, 0, 0.0) and last_close and book_value_per_share not in (None, 0, 0.0):
            try:
                out["fund_pb"] = float(last_close) / float(book_value_per_share)
            except Exception:
                pass

        total_assets = out.get("fund_total_assets")
        total_liabilities = out.get("fund_total_liabilities")
        stockholders_equity = out.get("fund_stockholders_equity")
        long_term_debt = out.get("fund_long_term_debt")
        revenue = out.get("fund_revenue")
        shares = out.get("fund_shares_outstanding")

        if out.get("fund_marketcap") in (None, 0, 0.0) and last_close and shares not in (None, 0, 0.0):
            try:
                out["fund_marketcap"] = float(last_close) * float(shares)
            except Exception:
                pass

        if out.get("fund_debt_to_equity") in (None, 0, 0.0) and long_term_debt not in (None, 0, 0.0):
            equity_base = stockholders_equity or (total_assets - total_liabilities if total_assets and total_liabilities else None)
            if equity_base not in (None, 0, 0.0):
                try:
                    out["fund_debt_to_equity"] = float(long_term_debt) / float(equity_base)
                except Exception:
                    pass

        if out.get("fund_current_ratio") in (None, 0, 0.0):
            current_assets = out.get("fund_current_assets")
            current_liabilities = out.get("fund_current_liabilities")
            if current_assets not in (None, 0, 0.0) and current_liabilities not in (None, 0, 0.0):
                try:
                    out["fund_current_ratio"] = float(current_assets) / float(current_liabilities)
                except Exception:
                    pass

        if out.get("fund_revenue_per_share") in (None, 0, 0.0) and revenue not in (None, 0, 0.0) and shares not in (None, 0, 0.0):
            try:
                out["fund_revenue_per_share"] = float(revenue) / float(shares)
            except Exception:
                pass

        return out

    def _normalize_news_items(self, items: List[Dict[str, Any]], provider_name: str) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        for item in items:
            normalized.append({
                "headline": item.get("headline") or item.get("title"),
                "summary": item.get("summary"),
                "source": item.get("source") or provider_name,
                "url": item.get("url"),
                "published_at": item.get("published_at") or item.get("datetime"),
                "category": item.get("category"),
                "provider": provider_name,
                "sentiment": item.get("sentiment"),
            })
        return normalized
    
    def get_provider_health(self) -> Dict[str, Dict[str, Any]]:
        """Get health status of all providers."""
        health = {}
        
        for name, provider in self._providers.items():
            stats = self._provider_stats[name]
            total = stats["success"] + stats["failure"]
            
            health[name] = {
                "available": provider.is_available(),
                "success_count": stats["success"],
                "failure_count": stats["failure"],
                "success_rate": stats["success"] / total if total > 0 else None,
                "requires_key": provider.requires_key,
            }
        
        return health
    
    def check_all_providers(self) -> Dict[str, bool]:
        """Quick health check on all providers."""
        results = {}
        
        for name, provider in self._providers.items():
            try:
                response = provider.check_health()
                results[name] = response.success
            except Exception:
                results[name] = False
        
        return results


# Global aggregator instance
_global_aggregator: Optional[DataAggregator] = None


def get_aggregator() -> DataAggregator:
    """Get or create the global aggregator instance."""
    global _global_aggregator
    if _global_aggregator is None:
        _global_aggregator = DataAggregator()
    return _global_aggregator


# Convenience functions
def fetch_prices(ticker: str, period: str = "2y", interval: str = "1d", use_cache: bool = True) -> Optional[pd.DataFrame]:
    """Fetch price history using the global aggregator."""
    return get_aggregator().get_price_history(ticker, period=period, interval=interval, use_cache=use_cache)


def fetch_fundamentals(ticker: str, price_history: Optional[pd.DataFrame] = None, use_cache: bool = True) -> Dict[str, Any]:
    """Fetch fundamentals using the global aggregator."""
    return get_aggregator().get_fundamentals(ticker, price_history=price_history, use_cache=use_cache)


def fetch_sentiment(ticker: str) -> Dict[str, Any]:
    """Fetch sentiment using the global aggregator."""
    return get_aggregator().get_sentiment(ticker)


def fetch_news(ticker: str, days: int = 7, limit: int = 50, use_cache: bool = True) -> List[Dict[str, Any]]:
    """Fetch news using the global aggregator."""
    return get_aggregator().get_news(ticker, days=days, limit=limit, use_cache=use_cache)


def fetch_earnings_warning(ticker: str) -> Dict[str, Any]:
    """
    Fetch estimated earnings date and warning level for a ticker.
    
    Returns dict with:
        - estimated_next_date: str (YYYY-MM-DD)
        - days_until: int
        - is_soon: bool (True if within 14 days)
        - warning_level: "none", "upcoming", "soon", "imminent"
        - last_eps: float
        - last_surprise_pct: float
    """
    try:
        provider = FinnhubProvider()
        result = provider.get_estimated_next_earnings(ticker)
        
        if result.success and result.data:
            return result.data
        return {"error": result.error or "No earnings data", "warning_level": "none"}
    except Exception as e:
        return {"error": str(e)[:100], "warning_level": "none"}


def fetch_earnings_warnings_batch(tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Fetch earnings warnings for multiple tickers.
    
    Returns dict mapping ticker -> earnings info.
    """
    results = {}
    for ticker in tickers:
        results[ticker] = fetch_earnings_warning(ticker)
    return results


def fetch_historical_fundamentals(ticker: str) -> List[Dict[str, Any]]:
    """Fetch historical fundamentals, using SEC EDGAR when available."""
    try:
        provider = SECEdgarProvider()
        result = provider.get_fundamental_history(ticker)
        if result.success and result.data:
            return result.data
    except Exception:
        pass
    return []
