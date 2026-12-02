"""Shared styled HTML components for the Stock Predictor dashboard."""

from __future__ import annotations

from html import escape as _esc

# ── Feature metadata ───────────────────────────────────────────────────────────
# (human label, format hint, signal_fn returns (text, color))
_GREEN = "#00cc66"
_RED = "#ff4444"
_ORANGE = "#ffbb33"
_GRAY = "#888888"


def _sig(text: str, color: str) -> tuple[str, str]:
    return text, color


_FEATURE_META: dict[str, tuple[str, str, object]] = {
    # ── Technical ─────────────────────────────────────────────────────────────
    "rsi14":          ("RSI (14)",         "dec1",  lambda v: _sig("Overbought", _RED) if v > 70 else _sig("Elevated", _ORANGE) if v > 60 else _sig("Oversold", _GREEN) if v < 30 else _sig("Neutral", _GRAY)),
    "macd":           ("MACD",             "dec3",  lambda v: _sig("Bullish",    _GREEN)  if v > 0  else _sig("Bearish",  _RED)),
    "macd_signal":    ("MACD Signal",      "dec3",  lambda v: _sig("Above",      _GREEN)  if v > 0  else _sig("Below",    _RED)),
    "macdsignal":     ("MACD Signal",      "dec3",  lambda v: _sig("Above",      _GREEN)  if v > 0  else _sig("Below",    _RED)),  # alt name
    "macdhist":       ("MACD Histogram",   "dec3",  lambda v: _sig("Rising",     _GREEN)  if v > 0  else _sig("Falling",  _RED)),
    "vol_20d":        ("Volatility 20D",   "pct",   lambda v: _sig("Very High",  _RED)    if v > .35 else _sig("Elevated", _ORANGE) if v > .25 else _sig("Normal",   _GRAY)),
    "vol_10d":        ("Volatility 10D",   "pct",   lambda v: _sig("Very High",  _RED)    if v > .35 else _sig("Elevated", _ORANGE) if v > .25 else _sig("Normal",   _GRAY)),
    "vol_60d":        ("Volatility 60D",   "pct",   lambda v: _sig("Very High",  _RED)    if v > .30 else _sig("Elevated", _ORANGE) if v > .20 else _sig("Normal",   _GRAY)),
    "vol_5d":         ("Volatility 5D",    "pct",   lambda v: _sig("Spiking",    _RED)    if v > .40 else _sig("Elevated", _ORANGE) if v > .28 else _sig("Normal",   _GRAY)),
    "vol_ratio_10_60":("Vol Ratio 10/60",  "dec2",  lambda v: _sig("Elevated",   _ORANGE) if v > 1.3 else _sig("Compressed", _GRAY) if v < 0.7 else _sig("Normal", _GRAY)),
    "vol_spike_20":   ("Vol Spike",        "dec2",  lambda v: _sig("Spiking",    _RED)    if v > 1.5 else _sig("Normal",   _GRAY)),
    "vol_zscore":     ("Vol Z-Score",      "dec2",  lambda v: _sig("Extreme",    _RED)    if abs(v) > 2 else _sig("Elevated", _ORANGE) if abs(v) > 1 else _sig("Normal", _GRAY)),
    "momentum":       ("Momentum (10D)",   "pct",   lambda v: _sig("Bullish",    _GREEN)  if v > .02 else _sig("Bearish",  _RED)    if v < -.02 else _sig("Flat",   _GRAY)),
    "momentum_5d":    ("Momentum 5D",      "pct",   lambda v: _sig("Bullish",    _GREEN)  if v > .01 else _sig("Bearish",  _RED)    if v < -.01 else _sig("Flat",   _GRAY)),
    "momentum_10d":   ("Momentum 10D",     "pct",   lambda v: _sig("Bullish",    _GREEN)  if v > .02 else _sig("Bearish",  _RED)    if v < -.02 else _sig("Flat",   _GRAY)),
    "momentum_20d":   ("Momentum 20D",     "pct",   lambda v: _sig("Strong",     _GREEN)  if v > .04 else _sig("Weak",     _RED)    if v < -.04 else _sig("Flat",   _GRAY)),
    # Return features — generated as ret_Xd, UI historically expected return_Xd
    "return_1d":      ("1D Return",        "pct",   lambda v: _sig("Positive",   _GREEN)  if v > 0   else _sig("Negative", _RED)),
    "ret_1d":         ("1D Return",        "pct",   lambda v: _sig("Positive",   _GREEN)  if v > 0   else _sig("Negative", _RED)),
    "return_5d":      ("5D Return",        "pct",   lambda v: _sig("Positive",   _GREEN)  if v > .01 else _sig("Negative", _RED)    if v < -.01 else _sig("Flat",   _GRAY)),
    "ret_5d":         ("5D Return",        "pct",   lambda v: _sig("Positive",   _GREEN)  if v > .01 else _sig("Negative", _RED)    if v < -.01 else _sig("Flat",   _GRAY)),
    "ret_3d":         ("3D Return",        "pct",   lambda v: _sig("Positive",   _GREEN)  if v > .005 else _sig("Negative", _RED)   if v < -.005 else _sig("Flat",  _GRAY)),
    "ret_10d":        ("10D Return",       "pct",   lambda v: _sig("Positive",   _GREEN)  if v > .02 else _sig("Negative", _RED)    if v < -.02 else _sig("Flat",   _GRAY)),
    "return_20d":     ("20D Return",       "pct",   lambda v: _sig("Strong",     _GREEN)  if v > .05 else _sig("Weak",     _RED)    if v < -.05 else _sig("Flat",   _GRAY)),
    "ret_20d":        ("20D Return",       "pct",   lambda v: _sig("Strong",     _GREEN)  if v > .05 else _sig("Weak",     _RED)    if v < -.05 else _sig("Flat",   _GRAY)),
    "cumret_3d":      ("Cum. 3D Return",   "pct",   lambda v: _sig("Positive",   _GREEN)  if v > .005 else _sig("Negative", _RED)   if v < -.005 else _sig("Flat",  _GRAY)),
    "cumret_5d":      ("Cum. 5D Return",   "pct",   lambda v: _sig("Positive",   _GREEN)  if v > .01 else _sig("Negative", _RED)    if v < -.01 else _sig("Flat",   _GRAY)),
    "cumret_10d":     ("Cum. 10D Return",  "pct",   lambda v: _sig("Positive",   _GREEN)  if v > .02 else _sig("Negative", _RED)    if v < -.02 else _sig("Flat",   _GRAY)),
    # Bollinger
    "bb_width":       ("Bollinger Width",  "dec3",  lambda v: _sig("Wide",       _ORANGE) if v > .10 else _sig("Narrow",   _GRAY)),
    "bb_pct":         ("BB Position",      "dec2",  lambda v: _sig("Near High",  _ORANGE) if v > .85 else _sig("Near Low", _GREEN)  if v < .15 else _sig("Mid",    _GRAY)),
    "bb_pctb":        ("BB Position",      "dec2",  lambda v: _sig("Near High",  _ORANGE) if v > .85 else _sig("Near Low", _GREEN)  if v < .15 else _sig("Mid",    _GRAY)),  # alt name
    # Range / candlestick
    "atr_14":         ("ATR (14)",         "dec2",  lambda v: _sig("High Range", _ORANGE) if v > 3.0 else _sig("Normal",   _GRAY)),
    "atr_pct_14":     ("ATR % (14)",       "pct",   lambda v: _sig("High Range", _ORANGE) if v > .03 else _sig("Normal",   _GRAY)),
    "adx_14":         ("ADX (14)",         "dec1",  lambda v: _sig("Strong Trend", _GREEN) if v > 25 else _sig("Weak",    _GRAY)),
    "daily_range":    ("Daily Range",      "pct",   lambda v: _sig("High",       _ORANGE) if v > .03 else _sig("Normal",   _GRAY)),
    "close_position": ("Close Position",   "dec2",  lambda v: _sig("Near High",  _GREEN)  if v > .75 else _sig("Near Low", _RED)    if v < .25 else _sig("Mid",    _GRAY)),
    # Volume
    "vol_spike_20":   ("Volume Spike",     "dec2",  lambda v: _sig("High",       _ORANGE) if v > 1.5 else _sig("Normal",   _GRAY)),
    "obv":            ("OBV",              "dec1",  lambda v: _sig("Rising",     _GREEN)  if v > 0   else _sig("Falling",  _RED)),
    "mfi14":          ("Money Flow (14)",  "dec1",  lambda v: _sig("Overbought", _RED)    if v > 80  else _sig("Oversold", _GREEN)  if v < 20 else _sig("Neutral",  _GRAY)),
    "mfi":            ("Money Flow",       "dec1",  lambda v: _sig("Overbought", _RED)    if v > 80  else _sig("Oversold", _GREEN)  if v < 20 else _sig("Neutral",  _GRAY)),
    "williams_r":     ("Williams %R",      "dec1",  lambda v: _sig("Overbought", _RED)    if v > -20 else _sig("Oversold", _GREEN)  if v < -80 else _sig("Neutral",  _GRAY)),
    "cci":            ("CCI",              "dec1",  lambda v: _sig("Overbought", _RED)    if v > 100 else _sig("Oversold", _GREEN)  if v < -100 else _sig("Neutral", _GRAY)),
    "stoch_k":        ("Stochastic %K",    "dec1",  lambda v: _sig("Overbought", _RED)    if v > 80  else _sig("Oversold", _GREEN)  if v < 20 else _sig("Neutral",  _GRAY)),
    "stoch_d":        ("Stochastic %D",    "dec1",  lambda v: _sig("Overbought", _RED)    if v > 80  else _sig("Oversold", _GREEN)  if v < 20 else _sig("Neutral",  _GRAY)),
    # Parabolic SAR
    "psar":           ("Parabolic SAR",    "dec2",  lambda v: _sig("Below price", _GREEN) if v > 0   else _sig("Above price", _RED)),
    "psar_bullish":   ("SAR Trend",        "dec2",  lambda v: _sig("Uptrend",    _GREEN)  if v >= 0.5 else _sig("Downtrend", _RED)),
    # Ichimoku Cloud
    "ichimoku_above_cloud":  ("vs Ichimoku Cloud", "dec2", lambda v: _sig("Above cloud",   _GREEN)  if v >= 0.5 else _sig("Below/In cloud", _ORANGE)),
    "ichimoku_below_cloud":  ("Below Cloud",       "dec2", lambda v: _sig("Below cloud",   _RED)    if v >= 0.5 else _sig("Above/In cloud", _GREEN)),
    "ichimoku_cloud_green":  ("Cloud Color",       "dec2", lambda v: _sig("Bullish (green)", _GREEN) if v >= 0.5 else _sig("Bearish (red)",   _RED)),
    "ichimoku_tk_bull":      ("TK Cross",          "dec2", lambda v: _sig("Bullish cross",  _GREEN) if v >= 0.5 else _sig("Bearish cross",  _RED)),
    "ichimoku_above_kijun":  ("vs Kijun Line",     "dec2", lambda v: _sig("Above support",  _GREEN) if v >= 0.5 else _sig("Below support",  _RED)),
    # DI components
    "plus_di_14":     ("+DI (14)",         "dec1",  lambda v: _sig("Strong",     _GREEN)  if v > 25  else _sig("Weak",     _GRAY)),
    "minus_di_14":    ("-DI (14)",         "dec1",  lambda v: _sig("High",       _RED)    if v > 25  else _sig("Weak",     _GRAY)),
    # GBM model-context features
    "gbm_prob_up_1d": ("GBM P(Up) 1D",    "pct",   lambda v: _sig("Bullish",    _GREEN)  if v > .55 else _sig("Bearish",  _RED)    if v < .45 else _sig("Mixed",   _GRAY)),
    "gbm_prob_up_5d": ("GBM P(Up) 5D",    "pct",   lambda v: _sig("Bullish",    _GREEN)  if v > .55 else _sig("Bearish",  _RED)    if v < .45 else _sig("Mixed",   _GRAY)),
    "gbm_exp_ret_5d": ("GBM Exp Ret 5D",  "pct",   lambda v: _sig("Positive",   _GREEN)  if v > .01 else _sig("Negative", _RED)    if v < -.01 else _sig("Flat",   _GRAY)),
    # ── Fundamentals ──────────────────────────────────────────────────────────
    "fund_pe_ratio":        ("P/E Ratio",          "dec1x",  lambda v: _sig("Expensive",  _RED)    if v > 35 else _sig("Fair",      _GRAY)   if v > 15 else _sig("Value",     _GREEN)),
    "fund_pe_trailing":     ("P/E Trailing",       "dec1x",  lambda v: _sig("Expensive",  _RED)    if v > 35 else _sig("Fair",      _GRAY)   if v > 15 else _sig("Value",     _GREEN)),
    "fund_pb":              ("Price/Book",          "dec2x",  lambda v: _sig("Expensive",  _RED)    if v >  5 else _sig("Fair",      _GRAY)   if v >  1 else _sig("Value",     _GREEN)),
    "fund_revenue_growth":  ("Revenue Growth",      "pct",    lambda v: _sig("Strong",     _GREEN)  if v > .12 else _sig("Weak",     _RED)    if v <  0  else _sig("Moderate", _GRAY)),
    "fund_gross_margin":    ("Gross Margin",        "pct",    lambda v: _sig("High",       _GREEN)  if v > .40 else _sig("Thin",     _RED)    if v < .20 else _sig("Normal",   _GRAY)),
    "fund_net_margin":      ("Net Margin",          "pct",    lambda v: _sig("Strong",     _GREEN)  if v > .15 else _sig("Thin",     _RED)    if v <  0  else _sig("Normal",   _GRAY)),
    "fund_operating_margin":("Operating Margin",    "pct",    lambda v: _sig("Strong",     _GREEN)  if v > .20 else _sig("Thin",     _RED)    if v <  0  else _sig("Normal",   _GRAY)),
    "fund_roe":             ("Return on Equity",    "pct",    lambda v: _sig("Strong",     _GREEN)  if v > .15 else _sig("Weak",     _RED)    if v < .05 else _sig("Normal",   _GRAY)),
    "fund_roa":             ("Return on Assets",    "pct",    lambda v: _sig("Strong",     _GREEN)  if v > .08 else _sig("Weak",     _RED)    if v < .02 else _sig("Normal",   _GRAY)),
    "fund_debt_to_equity":  ("Debt/Equity",         "dec2x",  lambda v: _sig("High Lever", _RED)    if v >  2  else _sig("Moderate", _ORANGE) if v > .50 else _sig("Low",      _GREEN)),
    "fund_current_ratio":   ("Current Ratio",       "dec2x",  lambda v: _sig("Strong",     _GREEN)  if v >  2  else _sig("Weak",     _RED)    if v <  1  else _sig("OK",       _GRAY)),
    "fund_quick_ratio":     ("Quick Ratio",         "dec2x",  lambda v: _sig("Strong",     _GREEN)  if v >  1  else _sig("Weak",     _RED)    if v < .50 else _sig("OK",       _GRAY)),
    "fund_eps_growth":      ("EPS Growth",          "pct",    lambda v: _sig("Strong",     _GREEN)  if v > .15 else _sig("Weak",     _RED)    if v <  0  else _sig("Moderate", _GRAY)),
    "fund_eps_ttm":         ("EPS (TTM)",           "dec2",   lambda v: _sig("Positive",   _GREEN)  if v >  0  else _sig("Negative", _RED)),
    "fund_marketcap":       ("Market Cap ($B)",     "dec1",   lambda v: _sig("Large Cap",  _GREEN)  if v > 10e9 else _sig("Mid Cap", _ORANGE) if v > 2e9 else _sig("Small Cap", _GRAY)),
    "fund_book_value_per_share": ("Book Value/Sh",  "dec2",   lambda v: _sig("Positive",   _GREEN)  if v >  0  else _sig("Negative", _RED)),
    # SEC EDGAR raw fields that sometimes surface as features
    "total_assets":         ("Total Assets ($B)",   "dec1",   lambda v: _sig("Large",      _GREEN)  if v > 50e9 else _sig("Mid",     _GRAY)   if v > 5e9  else _sig("Small",    _GRAY)),
    "total_liabilities":    ("Total Liabilities",   "dec1",   lambda v: _sig("High",       _RED)    if v > 100e9 else _sig("Moderate", _GRAY)),
    "stockholders_equity":  ("Stockholders Equity", "dec1",   lambda v: _sig("Strong",     _GREEN)  if v > 10e9 else _sig("Moderate", _GRAY)),
    "revenue":              ("Revenue ($B)",         "dec1",   lambda v: _sig("Large",      _GREEN)  if v > 10e9 else _sig("Mid",     _GRAY)),
    "net_income":           ("Net Income",           "dec1",   lambda v: _sig("Profitable", _GREEN)  if v >  0   else _sig("Loss",    _RED)),
    # ── Headlines ─────────────────────────────────────────────────────────────
    "headline_risk_score":  ("Headline Risk",        "dec1/10", lambda v: _sig("High Risk",  _RED)   if v >  6  else _sig("Low Risk",  _GREEN)  if v <  4  else _sig("Moderate", _GRAY)),
    "headline_sentiment":   ("Headline Sentiment",   "dec2",    lambda v: _sig("Positive",   _GREEN) if v > .10 else _sig("Negative",  _RED)    if v < -.10 else _sig("Mixed",   _GRAY)),
    # ── Macro ─────────────────────────────────────────────────────────────────
    "vix":        ("VIX",          "dec1",  lambda v: _sig("High Fear",   _RED)    if v > 25 else _sig("Low Fear",   _GREEN)  if v < 15 else _sig("Normal",  _GRAY)),
    # Yields stored in percent form by FRED (e.g. 4.30 = 4.30%) — use "rate" format
    "t10y":       ("10Y Yield",    "rate",  lambda v: _sig("Elevated",    _ORANGE) if v > 4.5 else _sig("Normal",   _GRAY)),
    "t2y":        ("2Y Yield",     "rate",  lambda v: _sig("Elevated",    _ORANGE) if v > 4.5 else _sig("Normal",   _GRAY)),
    "term_spread":("Yield Curve",  "rate",  lambda v: _sig("Inverted",    _RED)    if v <  0  else _sig("Normal",   _GREEN)),
    "fed_funds":  ("Fed Funds",    "rate",  lambda v: _sig("Restrictive", _RED)    if v > 4.0 else _sig("Easy",     _GREEN)),
    "cpi":        ("CPI (YoY)",    "pct",   lambda v: _sig("Hot",         _RED)    if v > .04 else _sig("Cool",     _GREEN)),
    "unrate":     ("Unemployment", "rate",  lambda v: _sig("High",        _RED)    if v > 6.0 else _sig("Low",      _GREEN)  if v < 4.0 else _sig("Normal",  _GRAY)),
    "oas":        ("HY Spread",    "rate",  lambda v: _sig("Wide",        _RED)    if v > 5.0 else _sig("Normal",   _GRAY)   if v > 3.0 else _sig("Tight",   _GREEN)),
    "mkt_ret_1d": ("SPX 1D Ret",  "pct",   lambda v: _sig("Positive",    _GREEN)  if v > .005 else _sig("Negative", _RED)   if v < -.005 else _sig("Flat",  _GRAY)),
    # ── Relative ──────────────────────────────────────────────────────────────
    "rel_return_5d_spx":  ("vs SPX 5D",   "pct", lambda v: _sig("Outperform", _GREEN) if v > .01 else _sig("Underperform", _RED)  if v < -.01 else _sig("Inline", _GRAY)),
    "rel_return_20d_spx": ("vs SPX 20D",  "pct", lambda v: _sig("Outperform", _GREEN) if v > .02 else _sig("Underperform", _RED)  if v < -.02 else _sig("Inline", _GRAY)),
    "rel_strength_1d":    ("vs SPX (1D)", "pct", lambda v: _sig("Outperform", _GREEN) if v > .005 else _sig("Underperform", _RED) if v < -.005 else _sig("Inline", _GRAY)),
    "rel_momentum_5d":    ("vs SPX (5D)", "pct", lambda v: _sig("Outperform", _GREEN) if v > .01  else _sig("Underperform", _RED) if v < -.01  else _sig("Inline", _GRAY)),
    "beta_60_spx":        ("Beta (60D)",  "dec2", lambda v: _sig("High Beta",  _ORANGE) if v > 1.5 else _sig("Low Beta", _GRAY) if v < 0.5 else _sig("Normal", _GRAY)),
    "corr_20_spx":        ("SPX Corr.",   "dec2", lambda v: _sig("High",       _ORANGE) if v > 0.8 else _sig("Low",     _GRAY)  if v < 0.3 else _sig("Normal", _GRAY)),
    # ── Regime ────────────────────────────────────────────────────────────────
    "regime_bull":     ("Bull Regime",   "dec2", lambda v: _sig("Active",    _GREEN)  if v > 0.5 else _sig("Inactive", _GRAY)),
    "regime_bear":     ("Bear Regime",   "dec2", lambda v: _sig("Active",    _RED)    if v > 0.5 else _sig("Inactive", _GRAY)),
    "regime_vix_high": ("High VIX Reg", "dec2", lambda v: _sig("Active",    _RED)    if v > 0.5 else _sig("Inactive", _GRAY)),
    "bull_streak":     ("Bull Streak",  "dec1", lambda v: _sig("Extended",  _ORANGE) if v > 10  else _sig("Normal",   _GRAY)),
    "bear_streak":     ("Bear Streak",  "dec1", lambda v: _sig("Extended",  _RED)    if v > 5   else _sig("Normal",   _GRAY)),
}


def _format_value(value: float, fmt: str) -> str:
    try:
        if fmt == "pct":
            return f"{value:.1%}"
        if fmt == "rate":
            # Value already in percent form (e.g. 4.30 = 4.30%), just add % sign
            return f"{value:.2f}%"
        if fmt == "dec1":
            return f"{value:.1f}"
        if fmt == "dec2":
            return f"{value:.2f}"
        if fmt == "dec3":
            return f"{value:.3f}"
        if fmt == "dec1x":
            return f"{value:.1f}x"
        if fmt == "dec2x":
            return f"{value:.2f}x"
        if fmt == "dec1/10":
            return f"{value:.1f}/10"
        return f"{value:.2f}"
    except Exception:
        return "—"


def _feature_label_signal(name: str, value: float) -> tuple[str, str, str, str]:
    """Returns (human_label, formatted_value, signal_text, signal_color)."""
    if name in _FEATURE_META:
        label, fmt, sig_fn = _FEATURE_META[name]
        fval = _format_value(value, fmt)
        try:
            sig_text, sig_color = sig_fn(value)
        except Exception:
            sig_text, sig_color = "—", _GRAY
    else:
        # Generic fallback: clean up the name
        label = name.replace("fund_", "").replace("_", " ").title()
        fval = f"{value:.2f}"
        sig_text, sig_color = "—", _GRAY
    return label, fval, sig_text, sig_color


# ── Plain-English interpretations ─────────────────────────────────────────────
_INTERP: dict[str, dict[str, str]] = {
    "rsi14": {
        "Overbought": "Momentum is very high — pullback risk is elevated",
        "Elevated":   "Momentum is high but not yet extreme",
        "Oversold":   "Momentum is very low — a bounce may be forming",
        "Neutral":    "Momentum is balanced with no extreme reading",
    },
    "macd": {
        "Bullish": "Short-term trend is above the long-term trend — positive momentum",
        "Bearish": "Short-term trend is below the long-term trend — negative momentum",
    },
    "macdsignal": {
        "Above": "MACD is above its signal line — momentum is accelerating",
        "Below": "MACD is below its signal line — momentum is slowing",
    },
    "macdsignal_alt": {"Above": "MACD is above its signal line — momentum is accelerating", "Below": "MACD is below its signal line — momentum is slowing"},
    "adx_14": {
        "Strong Trend": "Market is in a strong directional trend right now",
        "Weak":         "Market lacks a clear trend — conditions are choppy",
    },
    "vol_20d": {
        "Very High": "Volatility is very high — expect large price swings",
        "Elevated":  "Volatility is above normal — moves may be larger than usual",
        "Normal":    "Volatility is in a normal range",
    },
    "vol_10d": {
        "Very High": "Short-term volatility is very high",
        "Elevated":  "Short-term volatility is above average",
        "Normal":    "Short-term volatility is normal",
    },
    "bb_pctb": {
        "Near High": "Price is near the top of its recent trading range",
        "Near Low":  "Price is near the bottom of its recent trading range",
        "Mid":       "Price is in the middle of its recent trading range",
    },
    "bb_pctb_alt": {"Near High": "Near upper range", "Near Low": "Near lower range", "Mid": "Mid range"},
    "bb_width": {
        "Wide":   "Price range is wide — a breakout may be building",
        "Narrow": "Price range is tight — a breakout may be coming",
    },
    "stoch_k": {
        "Overbought": "Short-term momentum is very high — potential pullback",
        "Oversold":   "Short-term momentum is very low — potential bounce",
        "Neutral":    "Short-term momentum is balanced",
    },
    "stoch_d": {
        "Overbought": "Stochastic signal is elevated — momentum may be peaking",
        "Oversold":   "Stochastic signal is depressed — momentum may be bottoming",
        "Neutral":    "Stochastic signal is balanced",
    },
    "cci": {
        "Overbought": "Commodity channel shows overbought conditions",
        "Oversold":   "Commodity channel shows oversold conditions",
        "Neutral":    "Commodity channel is in neutral territory",
    },
    "obv": {
        "Rising": "Volume is flowing into the stock — buying pressure is increasing",
        "Falling": "Volume is flowing out of the stock — selling pressure is increasing",
    },
    "psar_bullish": {
        "Uptrend":   "Parabolic SAR confirms the stock is in an uptrend",
        "Downtrend": "Parabolic SAR confirms the stock is in a downtrend",
    },
    "ichimoku_above_cloud": {
        "Above cloud":    "Price is above the Ichimoku cloud — bullish long-term signal",
        "Below/In cloud": "Price is inside or below the Ichimoku cloud — neutral to bearish",
    },
    "ichimoku_cloud_green": {
        "Bullish (green)": "The Ichimoku cloud is green — bullish trend structure",
        "Bearish (red)":   "The Ichimoku cloud is red — bearish trend structure",
    },
    "ichimoku_tk_bull": {
        "Bullish cross": "Tenkan-sen is above Kijun-sen — short-term bullish signal",
        "Bearish cross": "Tenkan-sen is below Kijun-sen — short-term bearish signal",
    },
    "plus_di_14": {
        "Strong": "Upward directional movement is strong",
        "Weak":   "Upward directional movement is weak",
    },
    "minus_di_14": {
        "High": "Downward directional movement is strong — bears have control",
        "Weak": "Downward directional movement is weak",
    },
    "vix": {
        "High Fear":  "Market fear is elevated — investors are pricing in more risk",
        "Low Fear":   "Market fear is low — investors are relatively calm",
        "Normal":     "Market fear is at a normal level",
    },
    "t10y": {
        "Elevated": "10-year Treasury yield is elevated — higher borrowing costs",
        "Normal":   "10-year Treasury yield is at a normal level",
    },
    "term_spread": {
        "Inverted": "Yield curve is inverted — historically a recession warning",
        "Normal":   "Yield curve is normal — no near-term recession signal",
    },
    "fed_funds": {
        "Restrictive": "Fed rate is restrictive — monetary policy is tight",
        "Easy":        "Fed rate is accommodative — monetary policy is supportive",
    },
    "rel_strength_1d": {
        "Outperform":   "Stock outperformed the S&P 500 yesterday",
        "Underperform": "Stock underperformed the S&P 500 yesterday",
        "Inline":       "Stock moved in line with the S&P 500 yesterday",
    },
    "rel_momentum_5d": {
        "Outperform":   "Stock has outperformed the S&P 500 over the past week",
        "Underperform": "Stock has underperformed the S&P 500 over the past week",
        "Inline":       "Stock is tracking the S&P 500 over the past week",
    },
    "regime_bull": {
        "Active":   "Stock is trading above its 200-day average — long-term uptrend",
        "Inactive": "Stock is below its 200-day average — long-term downtrend",
    },
    "fund_pe_ratio": {
        "Expensive": "Stock is trading at a high valuation relative to earnings",
        "Fair":      "Valuation looks reasonable relative to earnings",
        "Value":     "Stock appears undervalued relative to earnings",
    },
    "fund_revenue_growth": {
        "Strong":   "Revenue is growing strongly",
        "Moderate": "Revenue growth is modest",
        "Weak":     "Revenue growth is slow or declining",
    },
    "fund_net_margin": {
        "Strong": "The company has strong profit margins",
        "Normal": "Profit margins are average for the sector",
        "Thin":   "Profit margins are thin — watch for earnings sensitivity",
    },
    "fund_roe": {
        "Strong": "Management is generating strong returns on shareholder equity",
        "Normal": "Returns on equity are average",
        "Weak":   "Returns on equity are below expectations",
    },
    "fund_debt_to_equity": {
        "High Lever": "The company carries significant debt relative to equity",
        "Moderate":   "Debt levels are moderate",
        "Low":        "The company has a conservative balance sheet",
    },
    "headline_risk_score": {
        "High Risk":  "Recent news carries elevated risk — read the headlines",
        "Moderate":   "News risk is moderate",
        "Low Risk":   "Recent news has a low risk profile",
    },
    "headline_sentiment": {
        "Positive": "Recent news sentiment is broadly positive",
        "Mixed":    "News sentiment is mixed — no clear bias",
        "Negative": "Recent news sentiment is broadly negative",
    },
    "momentum": {
        "Bullish": "Price momentum over the past 10 days is positive",
        "Flat":    "Price momentum over the past 10 days is flat",
        "Bearish": "Price momentum over the past 10 days is negative",
    },
}


def _plain_interp(name: str, sig_text: str) -> str:
    """Look up a plain-English interpretation for a feature + signal pair."""
    bucket = _INTERP.get(name) or _INTERP.get(name + "_alt") or {}
    return bucket.get(sig_text, "")


# ── Action jargon → plain English ─────────────────────────────────────────────
_EQUITY_PLAIN: dict[str, str] = {
    "starter long": "Consider a small long position",
    "full long": "Consider a full long position",
    "starter long or call": "Consider a small long position or call option",
    "hold cash": "Hold — no clear edge right now",
    "reduce exposure": "Consider reducing current exposure",
    "avoid / short": "Consider avoiding this or going short",
    "short": "Consider a short position",
    "hold": "Hold current position — no change recommended",
    "neutral / hold": "Hold — signals are mixed",
}
_OPTIONS_PLAIN: dict[str, str] = {
    "long call": "Buy a call option to participate in upside with limited risk",
    "call spread": "Buy a call spread for defined-risk upside exposure",
    "defined risk call spread": "Buy a call spread for defined-risk upside exposure",
    "standalone call": "Buy a call option for upside participation",
    "put spread": "Buy a put spread for downside protection",
    "no options setup": "",
    "no options": "",
}
_HEDGE_PLAIN: dict[str, str] = {
    "small put hedge": "Consider a small put option as downside insurance",
    "small put spread": "Consider a put spread for downside protection",
    "full collar": "A collar strategy would limit both upside and downside risk",
    "no hedge needed": "",
    "no hedge": "",
}


def _translate(raw: str, lookup: dict[str, str]) -> str:
    return lookup.get((raw or "").lower().strip(), raw or "")


# ── Public components ──────────────────────────────────────────────────────────

def direction_badge(
    direction: str,
    confidence: float,
    price: float = 0.0,
    target: float = 0.0,
) -> str:
    """Inline badge showing predicted direction, % move, and confidence."""
    direction = (direction or "neutral").lower()
    pct = (target - price) / price if price > 0 and target > 0 else 0.0
    pct_str = f" &nbsp;({pct:+.1%})" if pct != 0 else ""
    if direction == "up":
        border, color, label = _GREEN, _GREEN, f"▲ BULLISH{pct_str}"
    elif direction == "down":
        border, color, label = _RED, _RED, f"▼ BEARISH{pct_str}"
    else:
        border, color, label = _GRAY, _GRAY, "— NEUTRAL"
    conf_str = (
        f'<span style="color:#888;font-weight:400;font-size:0.88em">'
        f'&nbsp;&nbsp;·&nbsp;&nbsp;{confidence:.0%} confidence</span>'
    ) if confidence > 0 else ""
    return (
        f'<div style="display:inline-flex;align-items:center;'
        f'border:1.5px solid {border};border-radius:8px;'
        f'padding:8px 18px;color:{color};font-weight:700;font-size:1.0em">'
        f'{label}{conf_str}</div>'
    )


def confidence_bar(score: float, label: str = "") -> str:
    """Colored progress bar for a 0–1 score."""
    score = max(0.0, min(1.0, score))
    color = _GREEN if score >= 0.70 else _ORANGE if score >= 0.50 else _RED
    return (
        f'<div style="margin-bottom:10px">'
        f'<div style="display:flex;justify-content:space-between;'
        f'font-size:0.85em;color:#999;margin-bottom:3px">'
        f'<span>{label}</span>'
        f'<span style="color:{color};font-weight:700">{score:.0%}</span></div>'
        f'<div style="background:rgba(128,128,128,0.2);border-radius:4px;height:7px">'
        f'<div style="background:{color};width:{score * 100:.1f}%;height:7px;border-radius:4px"></div>'
        f'</div></div>'
    )


def strategy_card(
    bucket: str,
    equity: str,
    options: str,
    hedge: str,
    summary: str,
    hit_rate: float | None = None,
    avg_return: float | None = None,
) -> str:
    """Strategy recommendation card — larger, cleaner text."""
    bucket = (bucket or "neutral").lower()
    if bucket == "bullish":
        border, header_bg, header_color, title = _GREEN, "rgba(0,204,102,0.12)", _GREEN, "▲ BULLISH SETUP"
    elif bucket == "bearish":
        border, header_bg, header_color, title = _RED, "rgba(255,68,68,0.12)", _RED, "▼ BEARISH SETUP"
    elif bucket == "volatility":
        border, header_bg, header_color, title = _ORANGE, "rgba(255,187,51,0.12)", _ORANGE, "~ VOLATILITY PLAY"
    else:
        border, header_bg, header_color, title = "#888", "rgba(128,128,128,0.08)", "#888", "— NEUTRAL / HOLD"

    scorecard_html = ""
    if hit_rate is not None and avg_return is not None:
        hr_color = _GREEN if hit_rate >= 0.50 else _RED
        ar_color = _GREEN if avg_return >= 0 else _RED
        scorecard_html = (
            f'<div style="margin-top:12px;padding-top:10px;border-top:1px solid rgba(128,128,128,0.2);'
            f'font-size:0.85em;color:#777">'
            f'Scorecard &nbsp;·&nbsp; '
            f'hit rate <span style="color:{hr_color};font-weight:700">{hit_rate:.0%}</span>'
            f'&nbsp;&nbsp;avg return <span style="color:{ar_color};font-weight:700">{avg_return:+.1%}</span>'
            f'</div>'
        )

    return (
        f'<div style="border:2px solid {border};border-radius:10px;overflow:hidden;margin-top:4px">'
        f'<div style="background:{header_bg};padding:10px 16px;'
        f'color:{header_color};font-weight:800;font-size:1.0em;letter-spacing:0.06em">{title}</div>'
        f'<div style="padding:14px 16px;line-height:2.1">'
        f'<div style="font-size:0.82em;color:#888;text-transform:uppercase;letter-spacing:0.08em">Equity Position</div>'
        f'<div style="font-size:1.05em;font-weight:600;margin-bottom:10px">{equity}</div>'
        f'<div style="font-size:0.82em;color:#888;text-transform:uppercase;letter-spacing:0.08em">Options Structure</div>'
        f'<div style="font-size:1.05em;font-weight:600;margin-bottom:10px">{options}</div>'
        f'<div style="font-size:0.82em;color:#888;text-transform:uppercase;letter-spacing:0.08em">Hedge</div>'
        f'<div style="font-size:1.05em;font-weight:600;margin-bottom:10px">{hedge}</div>'
        f'<div style="font-size:0.90em;color:#777;margin-top:4px;line-height:1.5">{summary}</div>'
        f'{scorecard_html}'
        f'</div></div>'
    )


def feature_drivers_panel(
    ranked_features: list[dict],
    feature_values: dict[str, float],
    max_features: int = 5,
) -> str:
    """'Why the model thinks this' panel — plain English, hides null values."""
    if not ranked_features:
        return ""

    # Normalize edge scores; only show features where we have a real value
    valid_rows: list[tuple] = []
    for feat in ranked_features:
        fname = str(feat.get("feature") or "")
        raw_val = feature_values.get(fname)
        if raw_val is None:
            continue
        edge = float(feat.get("edge_score") or 0.0)
        label, fval_str, sig_text, sig_color = _feature_label_signal(fname, float(raw_val))
        if fval_str == "—" or sig_text == "—":
            continue
        interp = _plain_interp(fname, sig_text)
        valid_rows.append((fname, label, fval_str, sig_text, sig_color, edge, interp))
        if len(valid_rows) >= max_features:
            break

    if not valid_rows:
        return ""

    max_edge = max(r[5] for r in valid_rows) or 1.0

    rows_html = ""
    for i, (fname, label, fval_str, sig_text, sig_color, edge, interp) in enumerate(valid_rows):
        bar_pct = (edge / max_edge * 100) if max_edge > 0 else 0
        border_bottom = "border-bottom:1px solid rgba(128,128,128,0.12);" if i < len(valid_rows) - 1 else ""
        interp_html = (
            f'<div style="font-size:0.80em;color:#888;margin-top:3px;font-style:italic">{interp}</div>'
            if interp else ""
        )
        rows_html += (
            f'<div style="padding:10px 0;{border_bottom}">'
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px">'
            f'<span style="font-weight:600;font-size:0.92em">{label}</span>'
            f'<span style="font-size:0.85em;color:#777">{fval_str}</span>'
            f'<span style="font-size:0.80em;color:{sig_color};font-weight:600;padding-left:10px">{sig_text}</span>'
            f'</div>'
            f'<div style="background:rgba(128,128,128,0.15);border-radius:3px;height:4px;margin-bottom:4px">'
            f'<div style="background:#6495ed;width:{bar_pct:.1f}%;height:4px;border-radius:3px"></div>'
            f'</div>'
            f'{interp_html}'
            f'</div>'
        )

    return (
        f'<div style="border:1px solid rgba(128,128,128,0.25);border-radius:8px;padding:0 14px;margin-bottom:14px">'
        f'<div style="padding:10px 0 6px;font-size:0.72em;color:#888;text-transform:uppercase;'
        f'letter-spacing:0.09em;border-bottom:1px solid rgba(128,128,128,0.12)">'
        f'Why the model thinks this &nbsp;·&nbsp; bar = influence on prediction</div>'
        f'{rows_html}'
        f'</div>'
    )


def macro_bar(macro_latest: dict[str, float]) -> str:
    """Macro context row with plain-label status chips. Fixed % formatting for rate fields."""
    if not macro_latest:
        return ""

    _MACRO_LABELS = {
        "vix":         "Market fear",
        "t10y":        "Treasury yield",
        "term_spread": "Yield curve",
        "fed_funds":   "Fed rate",
        "oas":         "Credit spread",
        "unrate":      "Unemployment",
        "cpi":         "Inflation (YoY)",
    }

    items_html = ""
    for key in ("vix", "t10y", "term_spread", "fed_funds"):
        val = macro_latest.get(key)
        if val is None:
            continue
        label_name = _MACRO_LABELS.get(key, key)
        _, fval, sig_text, sig_color = _feature_label_signal(key, float(val))
        if not fval or fval == "—":
            continue
        items_html += (
            f'<div style="display:flex;flex-direction:column;align-items:center;'
            f'padding:8px 14px;border-radius:6px;border:1px solid rgba(128,128,128,0.2);min-width:90px">'
            f'<span style="font-size:0.72em;color:#888;margin-bottom:3px">{label_name}</span>'
            f'<span style="font-size:1.0em;font-weight:700">{fval}</span>'
            f'<span style="font-size:0.72em;color:{sig_color};font-weight:600;margin-top:3px">'
            f'<span style="background:{sig_color}22;padding:1px 6px;border-radius:3px">{sig_text}</span>'
            f'</span>'
            f'</div>'
        )

    if not items_html:
        return ""

    return (
        f'<div style="margin-bottom:14px">'
        f'<div style="font-size:0.72em;color:#888;text-transform:uppercase;letter-spacing:0.09em;margin-bottom:8px">'
        f"What's happening in the market?</div>"
        f'<div style="display:flex;gap:8px;flex-wrap:wrap">{items_html}</div>'
        f'</div>'
    )


def signal_strength_panel(
    pred_return: float,
    vol_20d: float,
    horizon: int = 5,
) -> str:
    """Predicted move vs normal expected swing — plain English, no sigma notation."""
    import math

    if vol_20d <= 0 or pred_return == 0:
        return ""

    normal_swing = vol_20d * math.sqrt(horizon)
    signal_ratio = abs(pred_return) / normal_swing if normal_swing > 0 else 0.0

    dir_color = _GREEN if pred_return > 0 else _RED
    pred_pct = pred_return * 100
    swing_pct = normal_swing * 100

    # Plain-English signal strength (no sigma)
    if signal_ratio >= 1.0:
        strength_label = "Strong signal — predicted move exceeds typical noise"
        strength_color = _GREEN
    elif signal_ratio >= 0.5:
        strength_label = "Moderate signal"
        strength_color = _ORANGE
    else:
        strength_label = "Weak signal — predicted move is within normal noise"
        strength_color = _GRAY

    regime_note = ""
    if vol_20d < 0.010:
        regime_note = '<div style="font-size:0.80em;color:#888;margin-top:8px">Low-volatility environment — moves are smaller across the board right now.</div>'
    elif vol_20d > 0.030:
        regime_note = '<div style="font-size:0.80em;color:#888;margin-top:8px">High-volatility environment — wider expected range, treat all predictions with more caution.</div>'

    bar_pct = min(abs(pred_return) / (normal_swing * 2) * 100, 100) if normal_swing > 0 else 0

    return (
        f'<div style="border:1px solid rgba(128,128,128,0.25);border-radius:8px;padding:12px 14px;margin-bottom:12px">'
        f'<div style="font-size:0.72em;color:#888;text-transform:uppercase;letter-spacing:0.09em;margin-bottom:10px">'
        f'Is this a big move?</div>'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:5px">'
        f'<span style="font-size:0.88em;color:#888">Model predicts ({horizon}D)</span>'
        f'<span style="font-weight:700;color:{dir_color}">{pred_pct:+.2f}%</span>'
        f'</div>'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px">'
        f'<span style="font-size:0.88em;color:#888">Normal expected swing ({horizon}D)</span>'
        f'<span style="font-size:0.88em;opacity:0.75">±{swing_pct:.2f}%</span>'
        f'</div>'
        f'<div style="background:rgba(128,128,128,0.15);border-radius:3px;height:5px;margin-bottom:8px">'
        f'<div style="background:{dir_color};width:{bar_pct:.1f}%;height:5px;border-radius:3px;opacity:0.8"></div>'
        f'</div>'
        f'<div style="font-size:0.82em;color:{strength_color};font-weight:600">{strength_label}</div>'
        f'{regime_note}'
        f'</div>'
    )


def build_decision_rationale(
    direction: str,
    confidence: float,
    accuracy: float,
    top_features: list[dict],
    feature_values: dict[str, float],
    headlines_risk_avg: float,
    macro: dict[str, float],
) -> str:
    """Generate a plain-English 'why this call' paragraph from top signals."""
    parts: list[str] = []

    # Top 2 feature signals with interpretation
    for feat in top_features[:3]:
        fname = str(feat.get("feature") or "")
        val = feature_values.get(fname)
        if val is None:
            continue
        label, _, sig_text, _ = _feature_label_signal(fname, float(val))
        interp = _plain_interp(fname, sig_text)
        if interp:
            parts.append(interp)
        elif sig_text and sig_text != "—":
            parts.append(f"{label} is {sig_text.lower()}")

    # Headline risk
    if headlines_risk_avg >= 7:
        parts.append("Recent news carries elevated risk — check the headlines before acting")
    elif 0 < headlines_risk_avg <= 4:
        parts.append("Recent news has a low risk profile — no major headline concerns")
    elif headlines_risk_avg > 4:
        parts.append("News sentiment is mixed — monitor for new developments")

    # VIX context
    vix = macro.get("vix")
    if vix is not None:
        vix = float(vix)
        if vix > 25:
            parts.append(f"Market fear is elevated (VIX {vix:.0f}) — position sizes should reflect higher uncertainty")
        elif vix < 15:
            parts.append(f"Market conditions are calm (VIX {vix:.0f})")

    if not parts:
        return "Run the pipeline to generate signals."
    sentences = [p.strip() for p in parts if p and p.strip()]
    return " ".join(
        (s[0].upper() + s[1:]) + ("" if s.endswith((".", "!", "?")) else ".")
        for s in sentences
    )


def decision_card_html(
    ticker: str,
    direction: str,
    confidence: float,
    accuracy: float,
    total_scored: int,
    last_close: float,
    price_target: float,
    equity_action: str,
    options_action: str,
    hedge_action: str,
    rationale: str,
) -> str:
    """Full-width action card with plain-English verdict, confidence bar, and action."""
    direction = (direction or "neutral").lower()
    pct = (price_target - last_close) / last_close if last_close > 0 and price_target > 0 else 0.0

    # Plain-English verdict
    if direction == "up":
        border = _GREEN
        header_bg = "rgba(0,204,102,0.07)"
        if confidence >= 0.60:
            verdict = "Strong signal — model favors upside"
            verdict_color = _GREEN
        elif confidence >= 0.45:
            verdict = "Weak signal — lean bullish, low conviction"
            verdict_color = _ORANGE
        else:
            verdict = "Signal unclear — model leans bullish with very low conviction"
            verdict_color = _GRAY
    elif direction == "down":
        border = _RED
        header_bg = "rgba(255,68,68,0.07)"
        if confidence >= 0.60:
            verdict = "Strong signal — model favors downside"
            verdict_color = _RED
        elif confidence >= 0.45:
            verdict = "Weak signal — lean bearish, low conviction"
            verdict_color = _ORANGE
        else:
            verdict = "Signal unclear — model leans bearish with very low conviction"
            verdict_color = _GRAY
    else:
        border = "#666"
        header_bg = "rgba(128,128,128,0.06)"
        verdict = "Signal unclear — model has low conviction"
        verdict_color = _GRAY

    # Confidence bar
    conf_color = _GREEN if confidence >= 0.55 else _ORANGE if confidence >= 0.45 else _RED
    conf_bar_pct = confidence * 100

    # Accuracy context line
    if accuracy > 0 and total_scored > 0:
        acc_color = _GREEN if accuracy >= 0.55 else _ORANGE if accuracy >= 0.45 else _RED
        acc_line = (
            f'Model has been right <b style="color:{acc_color}">{accuracy:.0%}</b> '
            f'of the time over the last 90 days ({total_scored} predictions)'
        )
    elif total_scored == 0:
        acc_line = "No scored predictions yet — run the pipeline regularly to build a track record"
        acc_color = _GRAY
    else:
        acc_line = ""
        acc_color = _GRAY

    # Caution banner (low accuracy)
    caution_html = ""
    if accuracy > 0 and accuracy < 0.55:
        caution_html = (
            f'<div style="background:rgba(255,187,51,0.12);border:1px solid {_ORANGE};border-radius:6px;'
            f'padding:10px 16px;margin:0 20px 16px 20px;font-size:0.88em;color:{_ORANGE}">'
            f'⚠ Low conviction — model accuracy is below the 55% edge threshold. '
            f'Treat as a watch, not a trade.'
            f'</div>'
        )

    # Price / target
    price_str = f"${last_close:,.2f}" if last_close > 0 else "—"
    target_str = f"${price_target:,.2f} ({pct:+.1%})" if price_target > 0 else "—"

    # Translate jargon to plain English
    plain_equity = _esc(_translate(equity_action, _EQUITY_PLAIN) or equity_action or "—")
    plain_options = _esc(_translate(options_action, _OPTIONS_PLAIN) or "")
    plain_hedge = _esc(_translate(hedge_action, _HEDGE_PLAIN) or "")
    ticker = _esc(ticker)
    rationale = _esc(rationale or "Run the pipeline to generate signals.")

    options_html = (
        f'<div style="font-size:0.85em;color:#999;margin-top:6px">Options: {plain_options}</div>'
        if plain_options else ""
    )
    hedge_html = (
        f'<div style="font-size:0.85em;color:#999;margin-top:4px">Hedge: {plain_hedge}</div>'
        if plain_hedge else ""
    )

    return (
        f'<div style="border:2px solid {border};border-radius:12px;overflow:hidden;margin-bottom:20px">'

        # ── Header: verdict + price ──
        f'<div style="background:{header_bg};padding:18px 22px 14px">'
        f'<div style="font-size:1.25em;font-weight:800;color:{verdict_color};margin-bottom:6px">{verdict}</div>'
        f'<div style="font-size:0.95em;opacity:0.75">'
        f'{ticker} &nbsp;·&nbsp; {price_str} &nbsp;→&nbsp; '
        f'<span style="color:{border};font-weight:600">{target_str}</span> in 5 days'
        f'</div>'
        f'</div>'

        # ── Confidence bar ──
        f'<div style="padding:14px 22px 4px">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.83em;color:#888;margin-bottom:5px">'
        f'<span>Model confidence</span>'
        f'<span style="color:{conf_color};font-weight:700">{confidence:.0%}</span>'
        f'</div>'
        f'<div style="background:rgba(128,128,128,0.2);border-radius:4px;height:8px;margin-bottom:10px">'
        f'<div style="background:{conf_color};width:{conf_bar_pct:.1f}%;height:8px;border-radius:4px"></div>'
        f'</div>'
        f'<div style="font-size:0.83em;color:#888;margin-bottom:14px">{acc_line}</div>'
        f'</div>'

        # ── Caution banner ──
        f'{caution_html}'

        # ── Body: action + why ──
        f'<div style="padding:4px 22px 18px;display:grid;grid-template-columns:1fr 1.6fr;gap:28px">'

        # Left: what to consider
        f'<div>'
        f'<div style="font-size:0.72em;color:#888;text-transform:uppercase;letter-spacing:0.09em;margin-bottom:8px">What to consider</div>'
        f'<div style="font-size:1.02em;font-weight:600;line-height:1.5;margin-bottom:6px">{plain_equity}</div>'
        f'<div style="font-size:0.85em;opacity:0.75">Target: {target_str}</div>'
        f'{options_html}'
        f'{hedge_html}'
        f'</div>'

        # Right: why
        f'<div>'
        f'<div style="font-size:0.72em;color:#888;text-transform:uppercase;letter-spacing:0.09em;margin-bottom:8px">Why</div>'
        f'<div style="font-size:0.92em;line-height:1.7;opacity:0.85">{rationale}</div>'
        f'</div>'

        f'</div>'
        f'</div>'
    )


def fundamentals_row(fund: dict[str, float]) -> str:
    """Mini 3-column fundamentals snapshot."""
    if not fund:
        return ""

    keys = [
        ("fund_pe_ratio", "P/E"),
        ("fund_revenue_growth", "Rev Growth"),
        ("fund_gross_margin", "Gross Margin"),
        ("fund_roe", "ROE"),
        ("fund_debt_to_equity", "Debt/Equity"),
        ("fund_eps_growth", "EPS Growth"),
    ]

    cards = ""
    count = 0
    for key, short_label in keys:
        val = fund.get(key)
        if val is None:
            continue
        _, fval, sig_text, sig_color = _feature_label_signal(key, float(val))
        cards += (
            f'<div style="text-align:center;padding:8px 4px;'
            f'border-radius:6px;border:1px solid rgba(128,128,128,0.25)">'
            f'<div style="font-size:0.75em;color:#888;margin-bottom:2px">{short_label}</div>'
            f'<div style="font-weight:700;font-size:1.0em">{fval}</div>'
            f'<div style="font-size:0.75em;color:{sig_color};font-weight:600;margin-top:2px">{sig_text}</div>'
            f'</div>'
        )
        count += 1
        if count >= 6:
            break

    if not cards:
        return ""

    cols = min(count, 3)
    return (
        f'<div style="margin-bottom:12px">'
        f'<div style="font-size:0.78em;color:#888;text-transform:uppercase;'
        f'letter-spacing:0.08em;margin-bottom:6px">Fundamentals</div>'
        f'<div style="display:grid;grid-template-columns:repeat({cols},1fr);gap:6px">'
        f'{cards}'
        f'</div></div>'
    )
