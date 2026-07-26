"""Namespace isolation.

Isolation here is structural, not conventional: each namespace is a separate
``CacheStore`` with its own dict, eviction index, lock, counters and memory budget. There
is no shared keyspace and no key prefixing, so there is no path by which one namespace
can read, evict or account for another's data. These tests pin that down along every axis
that could leak — values, deletion, memory pressure, statistics, policy and lifecycle.
"""

from __future__ import annotations

import pytest

from cacheservice.core.codec import JsonCodec
from cacheservice.core.registry import NamespaceRegistry
from cacheservice.errors import NamespaceExistsError, NamespaceNotFoundError
from tests.conftest import build_settings

VALUE = "x" * 8
ENTRY = 11


@pytest.fixture
def registry(clock) -> NamespaceRegistry:
    return NamespaceRegistry(build_settings(), clock, JsonCodec())


def test_the_same_key_in_two_namespaces_holds_two_values(
    registry: NamespaceRegistry,
) -> None:
    sessions = registry.create("sessions")
    profiles = registry.create("profiles")

    sessions.set("user:1", "session-data")
    profiles.set("user:1", "profile-data")

    assert sessions.get("user:1").value == "session-data"
    assert profiles.get("user:1").value == "profile-data"


def test_deleting_in_one_namespace_leaves_the_other_untouched(
    registry: NamespaceRegistry,
) -> None:
    a = registry.create("a")
    b = registry.create("b")
    a.set("shared", 1)
    b.set("shared", 2)

    a.delete("shared")

    assert a.get("shared").found is False
    assert b.get("shared").value == 2


def test_flushing_one_namespace_leaves_the_other_intact(
    registry: NamespaceRegistry,
) -> None:
    a = registry.create("a")
    b = registry.create("b")
    a.set("k", 1)
    b.set("k", 2)

    a.flush()

    assert a.key_count == 0
    assert b.key_count == 1


def test_memory_pressure_in_one_namespace_never_evicts_from_another(
    registry: NamespaceRegistry,
) -> None:
    """The property that makes a shared cache service safe for multiple tenants.

    A namespace that is hammered until it thrashes must not be able to damage a quiet
    neighbour's hit rate. Separate budgets and separate indexes are what guarantee it.
    """
    noisy = registry.create("noisy", max_memory_bytes=3 * ENTRY)
    quiet = registry.create("quiet", max_memory_bytes=10_000)
    for key in ("q1", "q2", "q3"):
        quiet.set(key, VALUE)

    for index in range(500):
        noisy.set(f"n{index}", VALUE)

    assert noisy.key_count <= 3
    assert quiet.key_count == 3
    assert quiet.stats_snapshot()["evictions"]["memory_pressure"] == 0
    assert noisy.stats_snapshot()["evictions"]["memory_pressure"] > 0


def test_statistics_are_tracked_per_namespace(registry: NamespaceRegistry) -> None:
    a = registry.create("a")
    b = registry.create("b")

    a.set("k", 1)
    a.get("k")
    a.get("k")
    b.get("missing")

    stats_a = a.stats_snapshot()
    stats_b = b.stats_snapshot()

    assert (stats_a["hit_count"], stats_a["miss_count"]) == (2, 0)
    assert stats_a["hit_rate"] == 1.0
    assert (stats_b["hit_count"], stats_b["miss_count"]) == (0, 1)
    assert stats_b["hit_rate"] == 0.0


def test_namespaces_can_run_different_eviction_policies_simultaneously(
    registry: NamespaceRegistry,
) -> None:
    """The arrangement in the task's architecture diagram: Namespace A [LRU], B [LFU]."""
    # Capacity in keys, so exactly one entry is dropped and the victim is unambiguous.
    lru = registry.create("a", eviction_policy="lru", max_keys=3)
    lfu = registry.create("b", eviction_policy="lfu", max_keys=3)

    for store in (lru, lfu):
        for key in ("x", "y", "z"):
            store.set(key, VALUE)
        for _ in range(3):
            store.get("x")
        store.get("y")
        store.get("z")

    assert lru.policy_name == "lru"
    assert lfu.policy_name == "lfu"
    assert lru.set("w", VALUE).evicted_keys == ["x"], "least recently used"
    assert lfu.set("w", VALUE).evicted_keys == ["y"], "least frequently used"


def test_namespaces_have_independent_default_ttls(
    registry: NamespaceRegistry, clock
) -> None:
    short = registry.create("short", default_ttl_seconds=5)
    long = registry.create("long", default_ttl_seconds=500)
    short.set("k", 1)
    long.set("k", 1)

    clock.advance(6)

    assert short.get("k").found is False
    assert long.get("k").found is True


def test_a_write_creates_a_namespace_on_demand(registry: NamespaceRegistry) -> None:
    store = registry.get_or_create("brand-new")
    store.set("k", 1)

    assert registry.names() == ["brand-new"]


def test_a_read_never_creates_a_namespace(registry: NamespaceRegistry) -> None:
    """A GET against a typo'd namespace must be a clean miss.

    Otherwise every typo permanently adds an empty namespace to the registry, the
    namespace list and every monitoring dashboard.
    """
    assert registry.find("typo-namespcae") is None
    assert registry.names() == []


def test_auto_creation_can_be_disabled(clock) -> None:
    registry = NamespaceRegistry(
        build_settings(auto_create_namespaces=False), clock, JsonCodec()
    )

    with pytest.raises(NamespaceNotFoundError):
        registry.get_or_create("undeclared")


def test_creating_a_duplicate_namespace_is_a_conflict(registry: NamespaceRegistry) -> None:
    registry.create("dup")

    with pytest.raises(NamespaceExistsError) as excinfo:
        registry.create("dup")

    assert excinfo.value.http_status == 409
    assert registry.create("dup", exist_ok=True) is not None


def test_deleting_a_namespace_removes_it_and_its_keys(
    registry: NamespaceRegistry,
) -> None:
    store = registry.create("temp")
    store.set("k", 1)

    assert registry.delete("temp") is True

    assert registry.find("temp") is None
    assert registry.delete("temp") is False
    assert store.key_count == 0, "the detached store is emptied so its memory is released"


def test_an_in_flight_holder_of_a_deleted_namespace_does_not_crash(
    registry: NamespaceRegistry,
) -> None:
    """A request that already resolved the store finishes against a detached object."""
    store = registry.create("temp")
    registry.delete("temp")

    store.set("k", 1)  # must not raise

    assert store.get("k").value == 1
    assert registry.find("temp") is None


@pytest.mark.parametrize("name", ["", "has space", "has/slash", "-leading", "x" * 65])
def test_invalid_namespace_names_are_rejected(
    registry: NamespaceRegistry, name: str
) -> None:
    from cacheservice.errors import InvalidNameError

    with pytest.raises(InvalidNameError):
        registry.create(name)


def test_reconfiguring_one_namespace_does_not_touch_another(
    registry: NamespaceRegistry,
) -> None:
    a = registry.create("a", max_memory_bytes=10_000, eviction_policy="lru")
    b = registry.create("b", max_memory_bytes=10_000, eviction_policy="lru")

    registry.update("a", eviction_policy="lfu", max_memory_bytes=2_048)

    assert (a.policy_name, a.config.max_memory_bytes) == ("lfu", 2_048)
    assert (b.policy_name, b.config.max_memory_bytes) == ("lru", 10_000)


def test_process_level_guard_rails_are_not_remotely_tunable(
    registry: NamespaceRegistry,
) -> None:
    """A namespace must not be able to raise its own value-size ceiling via the API."""
    store = registry.create("a", max_value_bytes=999_999_999, entry_overhead_bytes=0)

    assert store.config.max_value_bytes == int(build_settings().max_value_bytes)
