"""Request correlation and access logging.

Written as raw ASGI rather than ``BaseHTTPMiddleware``. Starlette's helper wraps every
request in an anyio task group and turns the response into a stream, which costs a task
switch per request and is documented to interfere with ``ContextVar`` propagation and
background tasks. For something on every request of a service whose whole job is to be
faster than the database, the raw interface is the right level.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from cacheservice.logging_setup import request_id_var

logger = logging.getLogger("cacheservice.access")

#: Only these characters are accepted from a client-supplied request id. An id ending
#: up in every log line for the request is a log-injection vector otherwise: a newline
#: in the header would let a caller forge whole log records.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class RequestContextMiddleware:
    """Assigns a request id, echoes it back, and logs one line per request."""

    def __init__(self, app: ASGIApp, *, header_name: str = "x-request-id", access_log: bool = True):
        self.app = app
        self._header = header_name.lower().encode("latin-1")
        self._access_log = access_log

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._resolve_request_id(scope)
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                # Rebuild rather than mutate: the list belongs to the app that sent it.
                message["headers"] = [
                    *message.get("headers", []),
                    (self._header, request_id.encode("latin-1")),
                ]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            self._log(scope, 500, started)
            request_id_var.reset(token)
            raise
        else:
            self._log(scope, status_code, started)
            request_id_var.reset(token)

    def _resolve_request_id(self, scope: Scope) -> str:
        for name, value in scope.get("headers", []):
            if name == self._header:
                candidate = value.decode("latin-1", errors="replace")
                if _SAFE_REQUEST_ID.match(candidate):
                    return candidate
                break
        return uuid.uuid4().hex

    def _log(self, scope: Scope, status_code: int, started: float) -> None:
        if not self._access_log:
            return
        duration_ms = (time.perf_counter() - started) * 1000
        client = scope.get("client")
        extra: dict[str, Any] = {
            "http_method": scope.get("method"),
            "http_path": scope.get("path"),
            "http_status": status_code,
            "duration_ms": round(duration_ms, 3),
        }
        query = scope.get("query_string", b"")
        if query:
            extra["http_query"] = query.decode("latin-1", errors="replace")[:256]
        if client:
            extra["client_ip"] = client[0]
        # Server errors are the interesting ones; everything else is routine traffic.
        level = logging.ERROR if status_code >= 500 else logging.INFO
        logger.log(level, "request", extra=extra)
