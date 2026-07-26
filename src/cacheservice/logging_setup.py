"""Structured logging.

One line of JSON per event on stdout, which is what a container-scheduled service
should emit: the platform owns collection, rotation and shipping. A text formatter is
available for local development, where a human is the log consumer.

The request id lives in a ``ContextVar`` rather than being threaded through every
function signature. Context variables follow ``await`` boundaries automatically and are
copied into ``asyncio.to_thread`` calls, so a log line written by the janitor or deep
inside the store still carries the request that triggered it — without the store having
to know that HTTP exists.
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from cacheservice.config import Settings

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def _reserved_record_fields() -> frozenset[str]:
    """Attributes every ``LogRecord`` has, so only genuine ``extra`` fields are emitted.

    Derived from a real record rather than hard-coded, because the set gains members
    between Python versions (``taskName`` arrived in 3.12) and a stale hard-coded list
    silently starts dumping interpreter internals into production logs.
    """
    probe = logging.LogRecord("probe", logging.INFO, __file__, 0, "", None, None)
    return frozenset(probe.__dict__) | {"message", "asctime", "taskName"}


RESERVED_FIELDS = _reserved_record_fields()


class JsonFormatter(logging.Formatter):
    """Renders a record as a single JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC)
            .isoformat()
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = request_id_var.get()
        if request_id:
            payload["request_id"] = request_id
        for key, value in record.__dict__.items():
            if key not in RESERVED_FIELDS:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        # default=str so an unexpected object in `extra` degrades to its repr instead
        # of raising inside the logging call and losing the event entirely.
        return json.dumps(payload, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Readable single-line output for local development."""

    def __init__(self) -> None:
        super().__init__(fmt="%(asctime)s %(levelname)-7s %(name)-22s %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = {
            key: value for key, value in record.__dict__.items() if key not in RESERVED_FIELDS
        }
        request_id = request_id_var.get()
        if request_id:
            extras["request_id"] = request_id
        if extras:
            rendered = " ".join(f"{key}={value!r}" for key, value in sorted(extras.items()))
            base = f"{base} | {rendered}"
        return base


def configure_logging(settings: Settings) -> None:
    """Install a single stdout handler on the root logger.

    Existing handlers are removed so repeated calls (app factory in tests, reload in
    development) cannot stack up and print every line N times. uvicorn's own loggers
    are stripped of their handlers and left to propagate, so its output goes through
    this formatter too instead of appearing in a second, different format.
    """
    formatter: logging.Formatter = (
        JsonFormatter() if settings.log_format == "json" else TextFormatter()
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(settings.log_level)

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
