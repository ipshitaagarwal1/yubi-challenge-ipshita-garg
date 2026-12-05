"""Structured (JSON-lines) logging. Never logs transcript text: only ids, statuses and counts."""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, TextIO

LOGGER = "voiceguard"
_RESERVED = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        out.update({k: v for k, v in record.__dict__.items() if k not in _RESERVED})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, sort_keys=True, default=str, ensure_ascii=False)


def configure(default_level: str = "WARNING", stream: TextIO | None = None) -> logging.Logger:
    """Idempotent. Level from ``VOICEGUARD_LOG_LEVEL``; output is one JSON object per line."""
    log = logging.getLogger(LOGGER)
    level = os.environ.get("VOICEGUARD_LOG_LEVEL", default_level).upper()
    log.setLevel(getattr(logging, level, logging.WARNING))
    if not any(getattr(h, "_voiceguard", False) for h in log.handlers):
        h = logging.StreamHandler(stream or sys.stderr)
        h.setFormatter(JsonFormatter())
        h._voiceguard = True  # type: ignore[attr-defined]
        log.addHandler(h)
        log.propagate = False
    return log


def get(name: str = "") -> logging.Logger:
    return logging.getLogger(f"{LOGGER}.{name}" if name else LOGGER)
