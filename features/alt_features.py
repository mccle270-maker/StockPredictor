"""Features from data/alt_data.py: short selling and analyst activity.

Every feature on row D uses only information public before the close of D:
daily FINRA files and analyst actions are lagged one trading day; short interest is
used from settlement + 14 calendar days (FINRA publishes ~8 business days later).

  alt_sv_ratio_5d     share of volume that was short sales, 5-day average
  alt_sv_ratio_z      that 5-day average vs its own 60-day mean, in standard deviations
  alt_si_days_cover   short interest / average daily volume (latest public report)
  alt_si_change       % change in short interest vs the previous report
  alt_an_grade_net90  upgrades minus downgrades over the last 90 days
  alt_an_pt_net30     price-target raises minus cuts over the last 30 days
  alt_an_pt_chg30     average % size of price-target changes over the last 30 days
  alt_an_pt_upside    median analyst price target (last 90 days) vs the close
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

ALT_FEATURE_COLUMNS = [
    "alt_sv_ratio_5d", "alt_sv_ratio_z", "alt_si_days_cover", "alt_si_change",
    "alt_an_grade_net90", "alt_an_pt_net30", "alt_an_pt_chg30", "alt_an_pt_upside",
]


def alt_features_enabled() -> bool:
    """On when config.ALT_DATA_FEATURES is True; the env var SP_ALT_DATA overrides
    (used by the walk-forward experiment to compare with and without)."""
    env = os.environ.get("SP_ALT_DATA")
    if env is not None:
        return env == "1"
    try:
        from config import ALT_DATA_FEATURES

        return bool(ALT_DATA_FEATURES)
    except Exception:
        return False


def attach_alt_features(ticker: str, frame: pd.DataFrame) -> pd.DataFrame:
    from data.alt_data import load_analyst_actions, load_short_interest, load_short_volume

    out = frame.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx
    close = pd.to_numeric(out["close"] if "close" in out else out.get("Close"), errors="coerce") \
        if ("close" in out or "Close" in out) else None

    # ── Short volume (daily, lag 1 trading day) ───────────────────────────────
    sv = load_short_volume(ticker)
    if not sv.empty:
        # Rolling stats on the short-volume series' own (longer) history, then
        # aligned to the price dates, so early rows never need back-filling.
        ratio = (sv["short_volume"] / sv["total_volume"].replace(0, np.nan)).rename("r")
        r5 = ratio.rolling(5, min_periods=3).mean()
        z = (r5 - r5.rolling(60, min_periods=40).mean()) / r5.rolling(60, min_periods=40).std()
        z = z.replace([np.inf, -np.inf], np.nan)
        out["alt_sv_ratio_5d"] = r5.reindex(idx, method="ffill", limit=5).shift(1)
        out["alt_sv_ratio_z"] = z.reindex(idx, method="ffill", limit=5).shift(1)
    else:
        out["alt_sv_ratio_5d"] = np.nan
        out["alt_sv_ratio_z"] = np.nan

    # ── Short interest (bi-monthly, public ~14 days after settlement) ─────────
    si = load_short_interest(ticker)
    if not si.empty:
        si = si.copy()
        si.index = si.index + pd.Timedelta(days=14)
        si = si[~si.index.duplicated(keep="last")].sort_index()
        dtc = (si["short_quantity"] / si["avg_daily_volume"].replace(0, np.nan)).clip(upper=60)
        chg = pd.to_numeric(si["change_pct"], errors="coerce") / 100.0
        out["alt_si_days_cover"] = dtc.reindex(idx, method="ffill")
        out["alt_si_change"] = chg.clip(-1, 3).reindex(idx, method="ffill")
    else:
        out["alt_si_days_cover"] = np.nan
        out["alt_si_change"] = np.nan

    # ── Analyst actions (lag 1 trading day; zero when there were none) ────────
    an = load_analyst_actions(ticker)
    day = pd.DataFrame(index=idx)
    if not an.empty:
        a = an.copy()
        act = a["action"].astype(str).str.lower()
        pta = a["pt_action"].astype(str).str.lower()
        a["grade"] = np.where(act.eq("up"), 1, np.where(act.eq("down"), -1, 0))
        a["pt_dir"] = np.where(pta.str.startswith("raise"), 1, np.where(pta.str.startswith("lower"), -1, 0))
        a["pt_chg"] = (a["pt_current"] / a["pt_prior"] - 1).where(a["pt_prior"] > 0)
        # Each action counts from the first trading day *after* it was announced.
        pos = idx.searchsorted(a.index, side="right")
        a = a[pos < len(idx)]
        a.index = idx[pos[pos < len(idx)]]
        daily = a.groupby(level=0).agg(grade=("grade", "sum"), pt_dir=("pt_dir", "sum"),
                                        pt_sum=("pt_chg", "sum"), pt_n=("pt_chg", "count"))
        daily = daily.reindex(idx, fill_value=0)
        out["alt_an_grade_net90"] = daily["grade"].rolling("90D").sum()
        out["alt_an_pt_net30"] = daily["pt_dir"].rolling("30D").sum()
        n30 = daily["pt_n"].rolling("30D").sum()
        out["alt_an_pt_chg30"] = (daily["pt_sum"].rolling("30D").sum() / n30.replace(0, np.nan)).fillna(0.0)
        # Median price target set in the trailing 90 days, vs today's close.
        pts = a["pt_current"].dropna()
        if close is not None and not pts.empty:
            med = pd.Series(
                [pts[(pts.index > d - pd.Timedelta(days=90)) & (pts.index <= d)].median() for d in idx],
                index=idx,
            )
            out["alt_an_pt_upside"] = (med / close.reindex(idx) - 1).clip(-0.9, 3).fillna(0.0)
        else:
            out["alt_an_pt_upside"] = 0.0
    else:
        for c in ("alt_an_grade_net90", "alt_an_pt_net30", "alt_an_pt_chg30", "alt_an_pt_upside"):
            out[c] = 0.0

    out.index = frame.index
    return out
