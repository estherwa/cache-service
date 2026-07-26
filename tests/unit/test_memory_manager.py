"""Global memory cap across namespaces.

Per-namespace limits alone do not bound the process: ten namespaces capped at 64 MiB each
can still put 640 MiB in a 512 MiB container. This tier reclaims from whichever namespace
is consuming the most, in chunks, until the total is back under the cap.
"""

from __future__ import annotations

from cacheservice.core.codec import JsonCodec
from cacheservice.core.memory import MemoryManager
from cacheservice.core.registry import NamespaceRegistry
from tests.conftest import build_settings

VALUE = "x" * 8
ENTRY = 11


def _build(clock, limit: int | None) -> tuple[NamespaceRegistry, MemoryManager]:
    registry = NamespaceRegistry(build_settings(), clock, JsonCodec())
    return registry, MemoryManager(limit, registry.list)


def test_total_bytes_sums_every_namespace(clock) -> None:
    registry, memory = _build(clock, limit=None)
    registry.create("a").set("k", VALUE)
    registry.create("b").set("k", VALUE)

    assert memory.total_bytes() == 2 * ENTRY


def test_no_global_limit_means_no_reclaim(clock) -> None:
    """Per-namespace limits still apply; the global tier is opt-in."""
    registry, memory = _build(clock, limit=None)
    store = registry.create("a")
    for index in range(100):
        store.set(f"k{index}", VALUE)

    report = memory.enforce()

    assert report.triggered is False
    assert store.key_count == 100
    assert memory.over_limit_bytes() == 0


def test_reclaim_targets_the_largest_namespace(clock) -> None:
    """A quiet namespace must not pay for a noisy neighbour's growth."""
    registry, memory = _build(clock, limit=100)
    big = registry.create("big", max_memory_bytes=10_000)
    small = registry.create("small", max_memory_bytes=10_000)
    for key in "abcdefghi":
        big.set(key, VALUE)  # 99 bytes
    small.set("s", VALUE)  # total is now 110

    report = memory.enforce()

    assert report.triggered is True
    assert report.namespaces == ["big"]
    assert memory.total_bytes() <= 100
    assert small.key_count == 1, "the small namespace is untouched"


def test_reclaim_converges_when_one_namespace_holds_everything(clock) -> None:
    registry, memory = _build(clock, limit=50)
    store = registry.create("only", max_memory_bytes=10_000)
    for index in range(40):
        store.set(f"k{index}", VALUE)
    assert store.memory_bytes > 50

    report = memory.enforce()

    assert report.triggered is True
    assert memory.total_bytes() <= 50
    assert store.verify_integrity() == []


def test_reclaim_is_a_no_op_when_already_under_the_cap(clock) -> None:
    registry, memory = _build(clock, limit=10_000)
    registry.create("a").set("k", VALUE)

    assert memory.enforce().triggered is False


def test_expired_entries_are_reclaimed_before_live_ones(clock) -> None:
    """Global reclaim goes through the store, so it inherits "drop the dead first"."""
    registry, memory = _build(clock, limit=20)
    store = registry.create("a", max_memory_bytes=10_000)
    store.set("dead", VALUE, ttl_seconds=10)
    store.set("live", VALUE)
    clock.advance(11)

    memory.enforce()

    assert store.keys("*").keys == ["live"]
    assert store.stats_snapshot()["evictions"]["memory_pressure"] == 0


def test_snapshot_exposes_the_global_accounting(clock) -> None:
    registry, memory = _build(clock, limit=1_000)
    registry.create("a").set("k", VALUE)

    snapshot = memory.snapshot()

    assert snapshot["total_memory_bytes"] == ENTRY
    assert snapshot["global_memory_limit_bytes"] == 1_000
    assert snapshot["global_memory_utilization"] == round(ENTRY / 1_000, 6)


def test_snapshot_without_a_limit_reports_no_utilisation(clock) -> None:
    _registry, memory = _build(clock, limit=None)

    snapshot = memory.snapshot()

    assert snapshot["global_memory_limit_bytes"] is None
    assert snapshot["global_memory_utilization"] is None


def test_reclaim_accumulates_lifetime_totals(clock) -> None:
    registry, memory = _build(clock, limit=30)
    store = registry.create("a", max_memory_bytes=10_000)
    for index in range(20):
        store.set(f"k{index}", VALUE)

    memory.enforce()

    snapshot = memory.snapshot()
    assert snapshot["global_reclaimed_bytes"] > 0
    assert snapshot["global_reclaimed_keys"] > 0
