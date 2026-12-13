"""Centralized thread-safe logging to app/logs/app.log, stdout, and an in-memory ring buffer."""

from __future__ import annotations

import logging
import sys
import threading
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = APP_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

_BUFFER_LOCK = threading.Lock()
_LOG_BUFFER: deque[dict[str, str]] = deque(maxlen=300)
_SETUP_LOCK = threading.Lock()
_IS_CONFIGURED = False


class RingBufferHandler(logging.Handler):
    """Stores recent log records in memory for live Web UI display."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:
            msg = str(record.msg)
        ts = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
        entry = {
            "ts": ts,
            "level": record.levelname,
            "message": msg,
        }
        with _BUFFER_LOCK:
            _LOG_BUFFER.append(entry)


def setup_logging() -> logging.Logger:
    """Initialize rotating file, stdout, and ring-buffer handlers once."""
    global _IS_CONFIGURED
    logger = logging.getLogger("meeting_app")
    with _SETUP_LOCK:
        if _IS_CONFIGURED:
            return logger

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers.clear()

        file_fmt = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_fmt = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        buffer_fmt = logging.Formatter("%(message)s")

        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(file_fmt)

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(logging.INFO)
        stream_handler.setFormatter(console_fmt)

        ring_handler = RingBufferHandler()
        ring_handler.setLevel(logging.INFO)
        ring_handler.setFormatter(buffer_fmt)

        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
        logger.addHandler(ring_handler)

        _IS_CONFIGURED = True
        return logger


def get_logger() -> logging.Logger:
    """Return configured application logger."""
    return setup_logging()


def get_recent_logs(limit: int = 120) -> list[dict[str, str]]:
    """Return up to `limit` most recent log entries (oldest to newest within slice)."""
    safe_limit = max(1, min(300, int(limit)))
    with _BUFFER_LOCK:
        items = list(_LOG_BUFFER)[-safe_limit:]
    return items


def clear_log_buffer() -> None:
    """Clear the in-memory log buffer (does not delete app.log on disk)."""
    with _BUFFER_LOCK:
        _LOG_BUFFER.clear()
