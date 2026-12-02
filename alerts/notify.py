"""Email delivery over SMTP (Gmail by default).

Credentials come from environment variables, loaded from the project's .env file
(which is gitignored). Never put them in .streamlit/secrets.toml or .env.apis.

    ALERT_EMAIL_TO=you@example.com            # where alerts go (can be several, comma-separated)
    ALERT_SMTP_USER=sender@gmail.com          # Gmail account that sends
    ALERT_SMTP_PASSWORD=abcd efgh ijkl mnop   # a Gmail *app password*, not your normal password
    ALERT_SMTP_HOST=smtp.gmail.com            # optional
    ALERT_SMTP_PORT=465                       # optional (SSL)
"""

from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(_PROJECT_ROOT / ".env", override=False)
    except Exception:
        pass


_load_env()


def email_config() -> dict[str, str]:
    # Re-read .env each time so edits apply without restarting the app.
    try:
        from dotenv import load_dotenv

        load_dotenv(_PROJECT_ROOT / ".env", override=True)
    except Exception:
        pass
    return {
        "to": os.environ.get("ALERT_EMAIL_TO", "").strip(),
        "user": os.environ.get("ALERT_SMTP_USER", "").strip(),
        "password": os.environ.get("ALERT_SMTP_PASSWORD", "").replace(" ", "").strip(),
        "host": os.environ.get("ALERT_SMTP_HOST", "smtp.gmail.com").strip(),
        "port": os.environ.get("ALERT_SMTP_PORT", "465").strip(),
    }


def is_configured() -> bool:
    cfg = email_config()
    return bool(cfg["to"] and cfg["user"] and cfg["password"])


def send_email(subject: str, text: str, html: str | None = None) -> tuple[bool, str]:
    """Send one email. Returns (ok, message). Never raises."""
    cfg = email_config()
    if not is_configured():
        return False, "Email not configured: set ALERT_EMAIL_TO, ALERT_SMTP_USER and ALERT_SMTP_PASSWORD in .env"

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["user"]
    msg["To"] = cfg["to"]
    msg.set_content(text)
    if html:
        msg.add_alternative(html, subtype="html")

    try:
        port = int(cfg["port"] or 465)
        if port == 465:
            with smtplib.SMTP_SSL(cfg["host"], port, context=ssl.create_default_context(), timeout=30) as smtp:
                smtp.login(cfg["user"], cfg["password"])
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(cfg["host"], port, timeout=30) as smtp:
                smtp.starttls(context=ssl.create_default_context())
                smtp.login(cfg["user"], cfg["password"])
                smtp.send_message(msg)
        return True, f"Sent to {cfg['to']}"
    except smtplib.SMTPAuthenticationError:
        return False, "Gmail rejected the login. Use a Gmail app password (Google Account → Security → App passwords)."
    except Exception as exc:  # network, DNS, etc.
        return False, f"{type(exc).__name__}: {exc}"
