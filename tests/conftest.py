"""Shared fixtures.

Two choices shape the whole suite:

1. **Time is injected, not slept through.** ``ManualClock`` makes TTL tests exact and
   instant — ``clock.advance(5)`` tests the boundary at 5.0 seconds precisely, which a
   ``time.sleep`` based test cannot do without being either slow or flaky. The handful of
   tests that must exercise real scheduling (the background janitor loop) use the real
   clock and are marked ``slow``.

2. **Overhead accounting is switched off by default** (``entry_overhead_bytes=0``). With
   it on, an entry's size depends on a tuning constant, and every memory assertion would
   silently change when that constant is retuned. With it off, ``size == len(key) +
   len(json)`` and the memory tests assert exact byte counts. A dedicated test covers the
   overhead constant itself.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cacheservice.config import Settings
from cacheservice.core.clock import ManualClock
from cacheservice.core.codec import JsonCodec
from cacheservice.core.entry import Entry
from cacheservice.core.namespace import NamespaceConfig
from cacheservice.core.store import CacheStore
from cacheservice.main import create_app


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop a developer's ``CACHE_*`` shell variables from reaching the tests.

    Without this, running the suite in a shell that has ``CACHE_DEFAULT_TTL_SECONDS``
    exported produces confusing failures that reproduce for exactly one person.
    """
    for name in list(os.environ):
        if name.startswith("CACHE_"):
            monkeypatch.delenv(name, raising=False)


def build_settings(**overrides: Any) -> Settings:
    """Test settings: quiet, deterministic, no background threads unless asked."""
    defaults: dict[str, Any] = {
        "log_level": "WARNING",
        "log_format": "text",
        "log_access": False,
        "janitor_enabled": False,
        "entry_overhead_bytes": 0,
        "refresh_ahead_ratio": 0.0,
        "lfu_decay_interval_seconds": 0.0,
        "auto_create_namespaces": True,
    }
    defaults.update(overrides)
    # _env_file=None: never read a .env from the developer's working directory.
    return Settings(_env_file=None, **defaults)


@pytest.fixture
def settings() -> Settings:
    return build_settings()


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def codec() -> JsonCodec:
    return JsonCodec()


StoreFactory = Callable[..., CacheStore]


@pytest.fixture
def make_store(clock: ManualClock, codec: JsonCodec) -> StoreFactory:
    """Build a store with test-friendly defaults and per-test config overrides."""

    def factory(name: str = "test", **config: Any) -> CacheStore:
        defaults: dict[str, Any] = {
            "entry_overhead_bytes": 0,
            "max_memory_bytes": 1_000_000,
            "refresh_ahead_ratio": 0.0,
            "lfu_decay_interval_seconds": 0.0,
        }
        defaults.update(config)
        return CacheStore(name, NamespaceConfig(**defaults), clock, codec)

    return factory


def make_entry(
    key: str = "k",
    *,
    expires_at: float | None = None,
    reclaim_at: float | None = None,
    last_access: float = 0.0,
    size_bytes: int = 1,
) -> Entry:
    """Minimal entry for testing policies in isolation from the store."""
    return Entry(
        key=key,
        payload=b'"x"',
        size_bytes=size_bytes,
        version=1,
        created_at=0.0,
        created_at_wall=0.0,
        last_access=last_access,
        expires_at=expires_at,
        reclaim_at=reclaim_at if reclaim_at is not None else expires_at,
        ttl_seconds=None,
    )


ServiceFactory = Callable[..., "CacheService"]


@pytest.fixture
def make_service(clock: ManualClock) -> ServiceFactory:
    """Build a ``CacheService`` over a fresh registry, with an optional fake loader."""
    from cacheservice.core.memory import MemoryManager
    from cacheservice.core.registry import NamespaceRegistry
    from cacheservice.core.service import CacheService

    def factory(loader_factory: Any = None, **overrides: Any) -> CacheService:
        settings = build_settings(**overrides)
        registry = NamespaceRegistry(settings, clock, JsonCodec())
        limit = (
            int(settings.global_max_memory_bytes)
            if settings.global_max_memory_bytes is not None
            else None
        )
        memory = MemoryManager(limit, registry.list)
        return CacheService(registry, memory, settings, clock, loader_factory)

    return factory


@pytest.fixture
def api(clock: ManualClock) -> Iterator[TestClient]:
    """HTTP client over a fully wired app with a frozen clock and no origin loaders."""
    app = create_app(build_settings(), clock=clock, loader_factory=lambda _namespace: None)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def api_factory(clock: ManualClock) -> Callable[..., TestClient]:
    """For tests that need non-default settings (tight memory limits, live janitor)."""

    def factory(**overrides: Any) -> TestClient:
        app = create_app(
            build_settings(**overrides), clock=clock, loader_factory=lambda _namespace: None
        )
        return TestClient(app)

    return factory
