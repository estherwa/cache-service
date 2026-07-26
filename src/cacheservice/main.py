"""Application factory and wiring.

Everything is assembled here and nothing is a module-level singleton, so a test can ask
for an app with a frozen clock, a tiny memory budget and a fake origin loader and get a
fully wired instance with no monkeypatching. That is why the whole engine takes its
collaborators as constructor arguments.

Dependency direction: ``main`` -> ``api`` -> ``core``. ``core`` imports nothing from the
other two, which is what keeps the cache engine usable as a plain library.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from cacheservice import __version__
from cacheservice.api.middleware import RequestContextMiddleware
from cacheservice.api.routes import cache as cache_routes
from cacheservice.api.routes import namespaces as namespace_routes
from cacheservice.api.routes import observability as observability_routes
from cacheservice.config import Settings, get_settings
from cacheservice.core.clock import Clock, SystemClock
from cacheservice.core.codec import JsonCodec, ValueCodec
from cacheservice.core.janitor import Janitor
from cacheservice.core.memory import MemoryManager
from cacheservice.core.registry import NamespaceRegistry
from cacheservice.core.service import CacheService, LoaderFactory
from cacheservice.errors import CacheError
from cacheservice.loaders import HttpOriginLoaderFactory
from cacheservice.logging_setup import configure_logging

logger = logging.getLogger("cacheservice.main")

DESCRIPTION = """
In-memory cache service with per-namespace eviction policies, TTL and memory limits.

**Namespaces** are fully isolated: each has its own keyspace, eviction index, memory
budget, lock and statistics.

**Eviction policies**: `lru`, `lfu` (with time decay), `fifo`, `ttl` (nearest expiry
first) and `random`. Chosen per namespace and changeable at runtime.

**TTL** is enforced with a hybrid strategy — lazily on access (so an expired value is
never served) and actively by a background sweep over a min-heap of deadlines (so keys
that are never read again do not pin memory).

**Memory limits** are enforced per namespace and, optionally, globally across all of
them. Entries too large to ever fit are rejected rather than triggering a pointless mass
eviction.
"""


def create_app(
    settings: Settings | None = None,
    *,
    clock: Clock | None = None,
    codec: ValueCodec | None = None,
    loader_factory: LoaderFactory | None = None,
) -> FastAPI:
    """Build a fully wired application."""
    settings = settings or get_settings()
    configure_logging(settings)
    clock = clock or SystemClock()
    codec = codec or JsonCodec()

    registry = NamespaceRegistry(settings, clock, codec)
    memory = MemoryManager(
        int(settings.global_max_memory_bytes)
        if settings.global_max_memory_bytes is not None
        else None,
        registry.list,
    )

    origin_factory: HttpOriginLoaderFactory | None = None
    if loader_factory is None:
        origin_factory = HttpOriginLoaderFactory(registry, settings.origin_timeout_seconds)
        loader_factory = origin_factory

    service = CacheService(registry, memory, settings, clock, loader_factory)
    janitor = Janitor(registry, memory, settings, clock)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await janitor.start()
        logger.info(
            "cache service ready",
            extra={
                "version": __version__,
                "default_policy": settings.default_eviction_policy,
                "default_max_memory_bytes": int(settings.default_max_memory_bytes),
                "global_max_memory_bytes": (
                    int(settings.global_max_memory_bytes)
                    if settings.global_max_memory_bytes is not None
                    else None
                ),
            },
        )
        try:
            yield
        finally:
            # Ordered teardown: stop producing work, then drain it, then close sockets.
            await janitor.stop()
            await service.aclose()
            if origin_factory is not None:
                await origin_factory.aclose()

    app = FastAPI(
        title="Cache Service",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        openapi_tags=[
            {"name": "cache", "description": "Key operations: SET, GET, DELETE, bulk, scan."},
            {"name": "namespaces", "description": "Namespace lifecycle and statistics."},
            {"name": "observability", "description": "Health, readiness, stats, metrics."},
        ],
    )

    app.state.settings = settings
    app.state.clock = clock
    app.state.registry = registry
    app.state.memory = memory
    app.state.service = service
    app.state.janitor = janitor

    app.add_middleware(
        RequestContextMiddleware,
        header_name="x-request-id",
        access_log=settings.log_access,
    )
    _register_error_handlers(app)

    app.include_router(observability_routes.router)
    app.include_router(namespace_routes.router)
    app.include_router(cache_routes.router)
    return app


def _register_error_handlers(app: FastAPI) -> None:
    """Map every failure onto one error envelope.

    A single ``{"error": {"code", "message", "details"}}`` shape for validation errors,
    domain errors and unexpected crashes alike means a client needs one parser, and
    ``code`` gives it something stable to branch on instead of matching English strings.
    """

    @app.exception_handler(CacheError)
    async def handle_cache_error(request: Request, exc: CacheError) -> JSONResponse:
        # Domain errors are expected outcomes (missing key, oversized value), so they
        # are logged at info/warning, not as failures.
        level = logging.WARNING if exc.http_status >= 500 else logging.INFO
        logger.log(
            level,
            "cache error",
            extra={"error_code": exc.code, "http_status": exc.http_status, **exc.details},
        )
        return JSONResponse(status_code=exc.http_status, content=exc.payload())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "request body or parameters failed validation",
                    # jsonable errors: pydantic includes the offending input, which can
                    # contain non-serialisable objects.
                    "details": {"errors": _safe_errors(exc)},
                }
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": f"http_{exc.status_code}",
                    "message": str(exc.detail),
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Log the traceback, return nothing internal: an exception message from a cache
        # can contain key names and payload fragments.
        logger.exception("unhandled error", extra={"http_path": request.url.path})
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "internal server error"}},
        )


def _safe_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for error in exc.errors():
        cleaned.append(
            {
                "location": [str(part) for part in error.get("loc", ())],
                "message": error.get("msg", ""),
                "type": error.get("type", ""),
            }
        )
    return cleaned


# Deliberately no module-level `app = create_app()`. Importing this module would then
# configure logging, open an HTTP client and build the whole service graph as a side
# effect — which pollutes test output and makes the import order significant. The server
# is started with uvicorn's factory mode instead:
#
#     uvicorn cacheservice.main:create_app --factory

