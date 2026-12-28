"""Console logger with session/message correlation IDs.

Format:
    YYYY-MM-DD HH:MM:SS.mmm | <module>:<func>:<line> | <LEVEL> | <thread> |
    <session_id> | <message_id> | <message>
"""

from __future__ import annotations

import contextvars
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

_session_id: contextvars.ContextVar[str] = contextvars.ContextVar("session_id", default="-")
_message_id: contextvars.ContextVar[str] = contextvars.ContextVar("message_id", default="-")


class ContextFormatter(logging.Formatter):
    """Render log records with timestamp, call site, thread and correlation IDs."""

    def format(self, record: logging.LogRecord) -> str:
        dt = datetime.fromtimestamp(record.created)
        timestamp = dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"
        location = f"{record.name}:{record.funcName}:{record.lineno}"
        line = (
            f"{timestamp} | {location} | {record.levelname} | {record.threadName} | "
            f"{_session_id.get()} | {_message_id.get()} | {record.getMessage()}"
        )
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def configure_logging(level: int = logging.INFO) -> None:
    """Install the single console handler for the application root logger."""
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ContextFormatter())
    root.addHandler(handler)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a logger whose name is the dotted module path (e.g. `app.api.react_router`)."""
    if not logging.getLogger().handlers:
        configure_logging()
    return logging.getLogger(name)


@contextmanager
def log_context(*, session_id: str, message_id: str) -> Iterator[None]:
    """Bind correlation IDs for the current async task/context and restore them on exit."""
    s_token = _session_id.set(session_id)
    m_token = _message_id.set(message_id)
    try:
        yield
    finally:
        _session_id.reset(s_token)
        _message_id.reset(m_token)
