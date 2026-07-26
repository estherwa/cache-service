"""Background maintenance.

``run_once`` is synchronous and driven directly, which keeps most of these tests
deterministic. A small number exercise the real ``asyncio`` loop with real sleeps, because
"the background task is actually scheduled and keeps running" cannot be verified with a
frozen clock — those are marked ``slow``.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from cacheservice.core.clock import SystemClock
from cacheservice.core.codec import JsonCodec
from cacheservice.core.janitor import Janitor
from cacheservice.core.memory import MemoryManager
from cacheservice.core.registry import NamespaceRegistry
from tests.conftest import build_settings

VALUE = "x" * 8


def _build(clock, **overrides) -> tuple[NamespaceRegistry, Janitor]:
    settings = build_settings(**overrides)
    registry = NamespaceRegistry(settings, clock, JsonCodec())
    limit = (
        int(settings.global_max_memory_bytes)
        if settings.global_max_memory_bytes is not None
        else None
    )
    memory = MemoryManager(limit, registry.list)
    return registry, Janitor(registry, memory, settings, clock)


def test_a_pass_reclaims_expired_keys_across_every_namespace(clock) -> None:
    registry, janitor = _build(clock)
    first = registry.create("first")
    second = registry.create("second")
    for index in range(10):
        first.set(f"k{index}", VALUE, ttl_seconds=5)
        second.set(f"k{index}", VALUE, ttl_seconds=5)
    clock.advance(6)

    report = janitor.run_once()

    assert report.namespaces == 2
    assert report.expired == 20
    assert first.key_count == 0
    assert second.key_count == 0
    assert sorted(report.details) == ["first", "second"]


def test_a_pass_over_an_idle_service_does_nothing(clock) -> None:
    """An idle namespace costs one heap comparison, so passes are effectively free."""
    registry, janitor = _build(clock)
    registry.create("a").set("k", VALUE)

    report = janitor.run_once()

    assert report.did_work() is False
    assert report.expired == 0


def test_a_pass_respects_the_per_namespace_budget(clock) -> None:
    registry, janitor = _build(clock, janitor_expiry_budget=10)
    store = registry.create("a")
    for index in range(50):
        store.set(f"k{index}", VALUE, ttl_seconds=1)
    clock.advance(2)

    assert janitor.run_once().expired == 10
    assert store.key_count == 40


def test_a_pass_ages_lfu_counters(clock) -> None:
    registry, janitor = _build(clock, lfu_decay_interval_seconds=10.0)
    store = registry.create("a", eviction_policy="lfu")
    store.set("k", VALUE)
    for _ in range(7):
        store.get("k")  # frequency 8

    clock.advance(11)
    report = janitor.run_once()

    assert report.aged == 1
    assert store.stats_snapshot()["policy_state"]["min_freq"] == 4


def test_a_pass_compacts_a_tombstone_heavy_expiry_index(clock) -> None:
    registry, janitor = _build(clock)
    store = registry.create("a")
    # Compaction only triggers past a floor of 64 records, so small heaps are never
    # rebuilt for nothing.
    for round_index in range(100):
        store.set("rewritten", f"v{round_index}", ttl_seconds=1_000)

    report = janitor.run_once()

    assert report.compacted == 99
    assert store.stats_snapshot()["expiry_index_records"] == 1


def test_a_pass_enforces_the_global_memory_cap(clock) -> None:
    registry, janitor = _build(clock, global_max_memory_bytes=50)
    store = registry.create("a", max_memory_bytes=100_000)
    for index in range(30):
        store.set(f"k{index}", VALUE)

    report = janitor.run_once()

    assert report.reclaimed_bytes > 0
    assert store.memory_bytes <= 50


def test_a_disabled_janitor_is_considered_healthy(clock) -> None:
    """Disabling it is a deliberate configuration, and lazy expiration still keeps
    answers correct — so readiness must not fail for it."""
    _registry, janitor = _build(clock, janitor_enabled=False)

    assert janitor.enabled is False
    assert janitor.is_healthy() is True
    assert janitor.health()["running"] is False


def test_an_enabled_but_stopped_janitor_is_unhealthy(clock) -> None:
    """Memory is no longer bounded, so the instance should be drained before it OOMs."""
    _registry, janitor = _build(clock, janitor_enabled=True)

    assert janitor.enabled is True
    assert janitor.running is False
    assert janitor.is_healthy() is False


async def test_starting_a_disabled_janitor_is_a_no_op(clock) -> None:
    _registry, janitor = _build(clock, janitor_enabled=False)

    await janitor.start()

    assert janitor.running is False
    await janitor.stop()  # must not raise


async def test_stopping_an_unstarted_janitor_is_safe(clock) -> None:
    _registry, janitor = _build(clock, janitor_enabled=False)
    await janitor.stop()


def test_health_reports_pass_statistics(clock) -> None:
    registry, janitor = _build(clock)
    registry.create("a")
    janitor.run_once()
    janitor.run_once()

    health = janitor.health()

    assert health["passes"] == 2
    assert health["errors"] == 0
    assert health["last_pass"]["namespaces"] == 1
    assert health["seconds_since_last_pass"] is not None


@pytest.mark.slow
async def test_the_background_loop_reclaims_without_anyone_reading() -> None:
    """End-to-end proof that active expiration is really scheduled and running.

    Uses the real clock: a frozen one cannot show that the task keeps waking up.
    """
    clock = SystemClock()
    registry, janitor = _build(
        clock, janitor_enabled=True, janitor_interval_seconds=0.02
    )
    store = registry.create("sessions")
    for index in range(25):
        store.set(f"session:{index}", VALUE, ttl_seconds=0.05)

    await janitor.start()
    try:
        deadline = time.monotonic() + 5.0
        while store.key_count > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
    finally:
        await janitor.stop()

    assert store.key_count == 0, "the janitor never reclaimed the abandoned sessions"
    assert janitor.health()["passes"] > 0
    assert store.stats_snapshot()["expirations"]["active"] == 25


@pytest.mark.slow
async def test_the_loop_survives_a_failing_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """One bad pass must not silently kill active expiration for the process lifetime."""
    clock = SystemClock()
    registry, janitor = _build(clock, janitor_enabled=True, janitor_interval_seconds=0.02)
    registry.create("a")
    original = janitor.run_once
    calls = {"count": 0}

    def flaky():
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("simulated maintenance failure")
        return original()

    monkeypatch.setattr(janitor, "run_once", flaky)

    await janitor.start()
    try:
        deadline = time.monotonic() + 5.0
        while calls["count"] < 3 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
    finally:
        await janitor.stop()

    assert calls["count"] >= 3, "the loop stopped after the failure"
    assert janitor.health()["errors"] == 1


@pytest.mark.slow
async def test_stop_cancels_the_loop_cleanly() -> None:
    clock = SystemClock()
    registry, janitor = _build(clock, janitor_enabled=True, janitor_interval_seconds=0.02)
    registry.create("a")

    await janitor.start()
    assert janitor.running is True

    await janitor.stop()

    assert janitor.running is False
    assert janitor.is_healthy() is False
