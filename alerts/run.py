"""One alert pass: run the enabled checks, drop already-sent events, email the rest.

    .venv/bin/python -m alerts.run            # normal pass (what the background job runs)
    .venv/bin/python -m alerts.run --dry-run  # print what would be sent, record nothing
    .venv/bin/python -m alerts.run --test     # send a test email
"""

from __future__ import annotations

import argparse
import html
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from alerts import notify, store  # noqa: E402
from alerts.checks import (  # noqa: E402
    Alert,
    build_daily_summary,
    check_model_changes,
    check_portfolio_changes,
    check_price_rules,
    check_trades,
    market_status,
)

_log = logging.getLogger("alerts")
_ICONS = {"price": "Price", "model": "Model", "portfolio": "Portfolio", "trade": "Trade", "summary": "Summary"}


def _refresh_after_close() -> None:
    """Re-run the pipeline for every tracked ticker in all three modes so the summary,
    model-change and portfolio checks see today's close."""
    from pipeline import run_pipeline
    from ui.stock_tab import list_available_tickers

    tickers = list_available_tickers()
    for mode in ("Conservative", "Risky", "Model-Driven"):
        try:
            run_pipeline(tickers, capital=10_000.0, mode=mode)
        except Exception as exc:
            _log.error("After-close refresh failed for %s: %s", mode, exc)


def collect(force_summary: bool = False) -> tuple[list[Alert], dict]:
    settings = store.get_settings()
    status = market_status()
    now_et = status["now_et"]
    alerts: list[Alert] = []

    summary_due = False
    if settings.get("daily_summary"):
        after = now_et.hour + now_et.minute / 60 >= float(settings.get("summary_after_hour_et", 16.25))
        summary_due = force_summary or (
            status["is_trading_day"] and after and not store.already_sent(f"daily:{now_et.date().isoformat()}")
        )
    if summary_due and settings.get("refresh_after_close") and not force_summary:
        _log.info("Refreshing data after the close before the daily summary…")
        _refresh_after_close()

    if settings.get("price_rules") and status["is_open"]:
        alerts += check_price_rules(now_et)
    if settings.get("model_changes"):
        alerts += check_model_changes()
    if settings.get("portfolio_trades"):
        alerts += check_portfolio_changes()
        alerts += check_trades()
    if summary_due:
        alerts.append(build_daily_summary(now_et))
    return alerts, status


def _render(alerts: list[Alert]) -> tuple[str, str, str]:
    if len(alerts) == 1:
        subject = f"[Stock Predictor] {alerts[0].headline}"
    else:
        subject = f"[Stock Predictor] {len(alerts)} alerts: {alerts[0].headline}"
    text_parts, html_parts = [], []
    for a in alerts:
        label = _ICONS.get(a.category, a.category.title())
        text_parts.append(f"[{label}] {a.headline}" + (f"\n{a.detail}" if a.detail else ""))
        detail_html = html.escape(a.detail).replace("\n", "<br>")
        html_parts.append(
            f'<div style="margin:0 0 14px;padding:10px 14px;border-left:3px solid #4a7bd0;background:#f6f8fc">'
            f'<div style="font-size:12px;color:#555;text-transform:uppercase;letter-spacing:.05em">{label}</div>'
            f'<div style="font-size:15px;font-weight:600;color:#111">{html.escape(a.headline)}</div>'
            + (f'<div style="font-size:13px;color:#333;margin-top:4px;font-family:monospace">{detail_html}</div>' if a.detail else "")
            + "</div>"
        )
    footer = "Not financial advice. Sent by your local Stock Predictor alert job."
    text = "\n\n".join(text_parts) + f"\n\n{footer}"
    body_html = (
        '<div style="font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:640px">'
        + "".join(html_parts)
        + f'<div style="font-size:11px;color:#777;margin-top:16px">{footer}</div></div>'
    )
    return subject, text, body_html


def run(dry_run: bool = False, force_summary: bool = False) -> dict:
    store.init_alert_schema()
    settings = store.get_settings()
    alerts, status = collect(force_summary=force_summary)
    fresh = [a for a in alerts if not store.already_sent(a.key)]

    # First ever run: record existing events as a baseline instead of emailing history.
    if not settings.get("initialized"):
        if not dry_run:
            for a in fresh:
                if a.category not in ("price", "summary"):
                    store.record_alert(a.key, a.category, a.headline, a.detail, delivered=False)
            store.set_setting("initialized", True)
        fresh = [a for a in fresh if a.category in ("price", "summary")]

    result = {"checked": len(alerts), "new": len(fresh), "sent": False, "message": "", "market": status}
    if not fresh:
        result["message"] = "Nothing new."
        return result

    subject, text, body_html = _render(fresh)
    if dry_run:
        result["message"] = f"DRY RUN: would send '{subject}'\n\n{text}"
        return result

    ok, message = notify.send_email(subject, text, body_html)
    result.update(sent=ok, message=message)
    if ok or not notify.is_configured():
        # Record when delivered, or when email isn't set up at all (so the app's history
        # shows them, and setting up email later doesn't replay a backlog).
        for a in fresh:
            store.record_alert(a.key, a.category, a.headline, a.detail, delivered=ok)
            if a.one_shot and a.rule_id is not None:
                store.mark_rule_triggered(a.rule_id)
    # If configured but sending failed, leave them unrecorded so the next pass retries.
    return result


def send_test_email() -> tuple[bool, str]:
    return notify.send_email(
        "[Stock Predictor] Test alert",
        "Alerts are set up correctly. You'll get price, model, portfolio, trade and daily-summary alerts here.",
        '<div style="font-family:Arial,sans-serif"><b>Alerts are set up correctly.</b><br>'
        "You'll get price, model, portfolio, trade and daily-summary alerts here.</div>",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--summary", action="store_true", help="Force the daily summary now (no refresh)")
    args = parser.parse_args()

    log_dir = _ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_dir / "alerts.log"), logging.StreamHandler()],
    )
    if args.test:
        ok, msg = send_test_email()
        _log.info("Test email: %s", msg)
        return 0 if ok else 1
    res = run(dry_run=args.dry_run, force_summary=args.summary)
    _log.info("Alert pass: %d checked, %d new, sent=%s. %s", res["checked"], res["new"], res["sent"], res["message"][:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
