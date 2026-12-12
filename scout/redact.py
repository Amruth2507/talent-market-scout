"""Strip Adzuna credentials from anything that may reach logs, traces, state or samples (spec §11)."""
from __future__ import annotations

import logging
import re

from scout import config

_PARAM_RE = re.compile(r"(?i)\b(app_id|app_key)=([^&\s\"']+)")


def redact(text: object) -> str:
    """Return ``text`` with app_id/app_key query values and literal credential values masked."""
    s = _PARAM_RE.sub(lambda m: f"{m.group(1)}=***", str(text))
    for secret in (config.ADZUNA_APP_ID, config.ADZUNA_APP_KEY):
        if secret and len(secret) >= 4:
            s = s.replace(secret, "***")
    return s


class RedactingFilter(logging.Filter):
    """Logging filter that redacts the formatted message of every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = ()
        return True


def install_log_redaction() -> None:
    """Silence httpx request-URL logging and redact all root handlers."""
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    root = logging.getLogger()
    if not any(isinstance(f, RedactingFilter) for f in root.filters):
        root.addFilter(RedactingFilter())
    for handler in root.handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(RedactingFilter())
