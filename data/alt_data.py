"""Free alternative data: analyst actions (Yahoo), short volume and short interest (FINRA).

All three have dated history, so they can be used for training without lookahead,
as long as each value is only used once it was public:

  * Analyst actions (Yahoo upgrades_downgrades): dated per action. Actions often come
    out pre-market, so features use them from the NEXT trading day.
  * FINRA daily short sale volume (Reg SHO files, cdn.finra.org): published the
    evening of the trade date, so used from the next trading day.
  * FINRA consolidated short interest (api.finra.org): as of a settlement date but
    published ~8 business days later, so used from settlement + 14 calendar days.

Raw FINRA daily files are kept gzipped in .cache/finra/daily/ (gitignored) so new
tickers can be backfilled without re-downloading. Parsed rows for tracked tickers
live in SQLite tables alt_short_volume, alt_short_interest, alt_analyst_actions.
"""

from __future__ import annotations

import gzip
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from config import CACHE_DIR
from data.db import connect

_log = logging.getLogger(__name__)

FINRA_DAILY_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{ymd}.txt"
FINRA_SI_URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
FINRA_DIR = CACHE_DIR / "finra" / "daily"
_HEADERS = {"User-Agent": "stock-predictor research client"}


def init_alt_schema() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS alt_short_volume (
                ticker TEXT NOT NULL, trade_date TEXT NOT NULL,
                short_volume REAL, total_volume REAL,
                PRIMARY KEY (ticker, trade_date)
            );
            CREATE TABLE IF NOT EXISTS alt_short_interest (
                ticker TEXT NOT NULL, settlement_date TEXT NOT NULL,
                short_quantity REAL, avg_daily_volume REAL, days_to_cover REAL, change_pct REAL,
                PRIMARY KEY (ticker, settlement_date)
            );
            CREATE TABLE IF NOT EXISTS alt_analyst_actions (
                ticker TEXT NOT NULL, action_date TEXT NOT NULL, firm TEXT NOT NULL,
                action TEXT, from_grade TEXT, to_grade TEXT,
                pt_action TEXT, pt_current REAL, pt_prior REAL,
                PRIMARY KEY (ticker, action_date, firm)
            );
            CREATE TABLE IF NOT EXISTS alt_short_volume_backfill (
                ticker TEXT PRIMARY KEY, first_date TEXT, last_date TEXT
            );
            """
        )


# ── FINRA daily short volume ──────────────────────────────────────────────────

def _daily_path(d: date) -> Path:
    return FINRA_DIR / f"{d:%Y%m%d}.txt.gz"


def _missing_marker(d: date) -> Path:
    return FINRA_DIR / f"{d:%Y%m%d}.none"


def _download_day(d: date) -> bool:
    path = _daily_path(d)
    if path.exists() or _missing_marker(d).exists():
        return False
    try:
        r = requests.get(FINRA_DAILY_URL.format(ymd=f"{d:%Y%m%d}"), headers=_HEADERS, timeout=30)
    except Exception as exc:
        _log.debug("FINRA %s failed: %s", d, exc)
        return False
    if r.status_code != 200 or not r.content.startswith(b"Date|"):
        # Holiday or not yet published. Remember old misses so daily refreshes
        # don't re-request every holiday of the last five years.
        if r.status_code in (403, 404) and (date.today() - d).days > 7:
            path.parent.mkdir(parents=True, exist_ok=True)
            _missing_marker(d).touch()
        return False  # weekend / holiday / not yet published
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(r.content))
    return True


def download_finra_daily(start: date, end: date | None = None, workers: int = 8) -> int:
    """Download (and cache) FINRA daily short-volume files for weekdays in range."""
    end = end or date.today()
    days = [start + timedelta(n) for n in range((end - start).days + 1)]
    days = [d for d in days if d.weekday() < 5 and not _daily_path(d).exists() and not _missing_marker(d).exists()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(_download_day, days))


def _parse_day(path: Path, tickers: set[str]) -> pd.DataFrame:
    raw = gzip.decompress(path.read_bytes()).decode("utf-8", "replace")
    df = pd.read_csv(io.StringIO(raw), sep="|", usecols=["Date", "Symbol", "ShortVolume", "TotalVolume"],
                     dtype={"Date": str, "Symbol": str})
    df = df[df["Symbol"].isin(tickers)]
    return df


def backfill_short_volume(tickers: list[str], start: date) -> int:
    """Parse cached daily files into alt_short_volume for these tickers."""
    init_alt_schema()
    tickers = {t.upper() for t in tickers}
    files = sorted(p for p in FINRA_DIR.glob("*.txt.gz") if p.name[:8] >= f"{start:%Y%m%d}")
    frames = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for df in pool.map(lambda p: _parse_day(p, tickers), files):
            if not df.empty:
                frames.append(df)
    if not frames:
        return 0
    allrows = pd.concat(frames)
    allrows["trade_date"] = pd.to_datetime(allrows["Date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    rows = list(allrows[["Symbol", "trade_date", "ShortVolume", "TotalVolume"]].itertuples(index=False, name=None))
    with connect() as conn:
        conn.executemany("INSERT OR REPLACE INTO alt_short_volume VALUES (?, ?, ?, ?)", rows)
        for t in tickers:
            # Keep the EARLIEST start ever backfilled, so a recent-days update
            # doesn't make the ticker look like it lacks history.
            conn.execute(
                """INSERT INTO alt_short_volume_backfill VALUES (?, ?, ?)
                   ON CONFLICT(ticker) DO UPDATE SET
                     first_date = MIN(first_date, excluded.first_date),
                     last_date  = excluded.last_date""",
                (t, f"{start:%Y-%m-%d}", files[-1].name[:8] if files else None),
            )
    return len(rows)


def load_short_volume(ticker: str) -> pd.DataFrame:
    init_alt_schema()
    with connect() as conn:
        df = pd.read_sql_query(
            "SELECT trade_date, short_volume, total_volume FROM alt_short_volume WHERE ticker = ? ORDER BY trade_date",
            conn, params=(ticker.upper(),),
        )
    df.index = pd.to_datetime(df.pop("trade_date"))
    return df


# ── FINRA consolidated short interest ─────────────────────────────────────────

def refresh_short_interest(ticker: str) -> int:
    init_alt_schema()
    body = {
        "limit": 5000,
        "compareFilters": [{"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": ticker.upper()}],
    }
    try:
        r = requests.post(FINRA_SI_URL, json=body, headers={**_HEADERS, "Accept": "application/json"}, timeout=30)
        data = r.json() if r.status_code == 200 else []
    except Exception as exc:
        _log.warning("FINRA short interest failed for %s: %s", ticker, exc)
        return 0
    rows = [
        (ticker.upper(), d.get("settlementDate"), d.get("currentShortPositionQuantity"),
         d.get("averageDailyVolumeQuantity"), d.get("daysToCoverQuantity"), d.get("changePercent"))
        for d in data or [] if d.get("settlementDate")
    ]
    if rows:
        with connect() as conn:
            conn.executemany("INSERT OR REPLACE INTO alt_short_interest VALUES (?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def load_short_interest(ticker: str) -> pd.DataFrame:
    init_alt_schema()
    with connect() as conn:
        df = pd.read_sql_query(
            "SELECT settlement_date, short_quantity, avg_daily_volume, days_to_cover, change_pct "
            "FROM alt_short_interest WHERE ticker = ? ORDER BY settlement_date",
            conn, params=(ticker.upper(),),
        )
    df.index = pd.to_datetime(df.pop("settlement_date"))
    return df


# ── Analyst actions (Yahoo) ───────────────────────────────────────────────────

def refresh_analyst_actions(ticker: str) -> int:
    init_alt_schema()
    try:
        import yfinance as yf

        ud = yf.Ticker(ticker).upgrades_downgrades
    except Exception as exc:
        _log.warning("Analyst actions failed for %s: %s", ticker, exc)
        return 0
    if ud is None or ud.empty:
        return 0
    ud = ud.reset_index()
    date_col = ud.columns[0]
    rows = [
        (ticker.upper(), str(pd.Timestamp(r[date_col]).date()), str(r.get("Firm") or ""),
         r.get("Action"), r.get("FromGrade"), r.get("ToGrade"), r.get("priceTargetAction"),
         _num(r.get("currentPriceTarget")), _num(r.get("priorPriceTarget")))
        for _, r in ud.iterrows()
    ]
    with connect() as conn:
        conn.executemany("INSERT OR REPLACE INTO alt_analyst_actions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def load_analyst_actions(ticker: str) -> pd.DataFrame:
    init_alt_schema()
    with connect() as conn:
        df = pd.read_sql_query(
            "SELECT action_date, action, pt_action, pt_current, pt_prior FROM alt_analyst_actions "
            "WHERE ticker = ? ORDER BY action_date",
            conn, params=(ticker.upper(),),
        )
    df.index = pd.to_datetime(df.pop("action_date"))
    return df


def _num(v) -> float | None:
    try:
        f = float(v)
        return f if f == f and f > 0 else None
    except (TypeError, ValueError):
        return None


# ── One-call refresh ──────────────────────────────────────────────────────────

def refresh_alt_data(tickers: list[str], *, history_start: date | None = None) -> dict[str, int]:
    """Bring all three sources up to date for these tickers."""
    # 5y of prices plus ~6 months so 60-day rolling stats never need back-filling.
    history_start = history_start or (date.today() - timedelta(days=5 * 365 + 180))
    init_alt_schema()
    downloaded = download_finra_daily(history_start)
    sv_rows = backfill_short_volume(tickers, history_start if downloaded > 50 else date.today() - timedelta(days=14))
    with connect() as conn:
        have = {r[0] for r in conn.execute("SELECT ticker FROM alt_short_volume_backfill WHERE first_date <= ?",
                                           (f"{history_start + timedelta(days=7):%Y-%m-%d}",))}
    missing = [t for t in tickers if t.upper() not in have]
    if missing:  # new tickers need the full history parsed from cached files
        sv_rows += backfill_short_volume(missing, history_start)
    with ThreadPoolExecutor(max_workers=5) as pool:
        si = sum(pool.map(refresh_short_interest, tickers))
        an = sum(pool.map(refresh_analyst_actions, tickers))
    return {"finra_days_downloaded": downloaded, "short_volume_rows": sv_rows,
            "short_interest_rows": si, "analyst_rows": an}
