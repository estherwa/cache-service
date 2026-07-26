"""Statistics accuracy.

Counters are incremented inside the namespace lock, which makes them exact rather than
approximate — so these tests script an exact sequence of operations and assert the exact
resulting numbers. Anything that drifts here is a real accounting bug, not test noise.
"""

from __future__ import annotations

import pytest

from cacheservice.core.clock import ManualClock
from cacheservice.core.stats import EvictionCounters, NamespaceCounters, RateTracker
from tests.conftest import StoreFactory

VALUE = "x" * 8
ENTRY = 11


# ------------------------------------------------------------------------- hit / miss


def test_hit_and_miss_counts_follow_the_exact_operation_sequence(
    make_store: StoreFactory,
) -> None:
    store = make_store()
    store.set("a", 1)
    store.set("b", 2)

    store.get("a")  # hit
    store.get("a")  # hit
    store.get("b")  # hit
    store.get("nope")  # miss
    store.get("nope")  # miss

    stats = store.stats_snapshot()
    assert stats["hit_count"] == 3
    assert stats["miss_count"] == 2
    assert stats["hit_rate"] == pytest.approx(0.6)
    assert stats["set_count"] == 2


def test_hit_rate_is_zero_with_no_lookups_rather_than_an_error() -> None:
    counters = NamespaceCounters()
    assert counters.hit_rate == 0.0


def test_bulk_reads_count_every_key(make_store: StoreFactory) -> None:
    store = make_store()
    store.mset([("a", 1, None), ("b", 2, None)])

    store.mget(["a", "b", "x", "y"])

    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["miss_count"]) == (2, 2)
    assert stats["set_count"] == 2, "each item of an MSET is a write"


def test_metadata_operations_do_not_move_the_hit_rate(make_store: StoreFactory) -> None:
    """EXISTS/TTL never save a trip to the origin, so counting them would flatter the rate."""
    store = make_store()
    store.set("a", 1)

    for _ in range(10):
        store.exists("a")
        store.ttl("a")
        store.keys("*")

    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["miss_count"]) == (0, 0)
    assert stats["hit_rate"] == 0.0


def test_an_expired_read_counts_as_a_miss_not_a_hit(
    make_store: StoreFactory, clock
) -> None:
    store = make_store()
    store.set("a", 1, ttl_seconds=1)
    clock.advance(2)

    store.get("a")

    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["miss_count"]) == (0, 1)


def test_a_get_or_set_that_computes_counts_as_a_miss(make_store: StoreFactory) -> None:
    store = make_store()

    store.get_or_set("k", "value")  # miss + write
    store.get_or_set("k", "value")  # hit

    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["miss_count"]) == (1, 1)
    assert stats["set_count"] == 1


def test_delete_count_only_counts_visible_deletions(
    make_store: StoreFactory, clock
) -> None:
    store = make_store()
    store.set("live", 1)
    store.set("dead", 1, ttl_seconds=1)
    clock.advance(2)

    store.delete("live")
    store.delete("dead")  # already expired
    store.delete("never-existed")

    stats = store.stats_snapshot()
    assert stats["delete_count"] == 1
    assert stats["evictions"]["ttl_expired"] == 1


# ------------------------------------------------------------------- eviction reasons


def test_evictions_are_attributed_to_the_right_cause(
    make_store: StoreFactory, clock
) -> None:
    """The three reasons demand different operator responses, so they are counted apart.

    ``ttl_expired`` is the cache working as designed. ``memory_pressure`` means live data
    is being thrown away — raise the budget or shrink the values. ``max_keys`` means the
    key-count cap bound first, which is usually a misconfiguration.
    """
    store = make_store(
        max_memory_bytes=2 * ENTRY, eviction_low_watermark_ratio=1.0, eviction_policy="fifo"
    )
    store.set("a", VALUE, ttl_seconds=1)
    clock.advance(2)
    store.purge_expired()  # -> ttl_expired

    store.set("b", VALUE)
    store.set("c", VALUE)
    store.set("d", VALUE)  # -> memory_pressure

    counted = store.stats_snapshot()["evictions"]
    assert counted == {"ttl_expired": 1, "memory_pressure": 1, "max_keys": 0}


def test_lazy_and_active_expirations_are_distinguished(
    make_store: StoreFactory, clock
) -> None:
    """Which half of the TTL strategy is doing the work is an operational signal.

    Mostly ``lazy`` means the janitor is behind; mostly ``active`` means expired keys are
    never read again and the background sweep is earning its cost.
    """
    store = make_store()
    store.set("read-again", 1, ttl_seconds=1)
    store.set("abandoned", 1, ttl_seconds=1)
    clock.advance(2)

    store.get("read-again")  # discovered by a read
    store.purge_expired()  # discovered by the sweep

    assert store.stats_snapshot()["expirations"] == {"lazy": 1, "active": 1}


def test_eviction_counter_totals(make_store: StoreFactory) -> None:
    counters = EvictionCounters(ttl_expired=3, memory_pressure=4, max_keys=5)
    assert counters.total() == 12


def test_rejected_writes_are_counted(make_store: StoreFactory) -> None:
    from cacheservice.errors import ValueTooLargeError

    store = make_store(max_memory_bytes=64)
    with pytest.raises(ValueTooLargeError):
        store.set("k", "y" * 500)

    assert store.stats_snapshot()["rejected_too_large"] == 1


# ------------------------------------------------------------------------ memory stats


def test_memory_statistics_reflect_the_configured_limit(make_store: StoreFactory) -> None:
    store = make_store(max_memory_bytes=1_000)
    for key in ("a", "b"):
        store.set(key, VALUE)

    stats = store.stats_snapshot()
    assert stats["memory_bytes"] == 2 * ENTRY
    assert stats["memory_limit_bytes"] == 1_000
    assert stats["memory_utilization"] == pytest.approx(0.022)


def test_volatile_key_count_tracks_entries_with_a_ttl(make_store: StoreFactory) -> None:
    store = make_store()
    store.set("permanent", 1)
    store.set("volatile", 1, ttl_seconds=100)

    assert store.stats_snapshot()["volatile_keys"] == 1

    store.expire("permanent", 50)
    assert store.stats_snapshot()["volatile_keys"] == 2

    store.expire("volatile", -1)
    assert store.stats_snapshot()["volatile_keys"] == 1


# ------------------------------------------------------------------------- lifecycle


def test_flush_preserves_lifetime_counters(make_store: StoreFactory) -> None:
    """Hit rate describes the workload; an operational flush must not erase its history."""
    store = make_store()
    store.set("a", 1)
    store.get("a")
    store.get("b")

    store.flush()

    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["miss_count"]) == (1, 1)
    assert stats["keys"] == 0


def test_reset_stats_clears_the_counters_but_not_the_data(
    make_store: StoreFactory,
) -> None:
    store = make_store()
    store.set("a", 1)
    store.get("a")

    store.reset_stats()

    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["set_count"]) == (0, 0)
    assert stats["keys"] == 1


def test_snapshot_exposes_the_policy_internals(make_store: StoreFactory) -> None:
    store = make_store(eviction_policy="lfu")
    store.set("a", 1)
    store.get("a")

    state = store.stats_snapshot()["policy_state"]

    assert state["policy"] == "lfu"
    assert state["tracked_keys"] == 1
    assert state["min_freq"] == 2


# --------------------------------------------------------------------- ops per second


def test_rate_tracker_reports_zero_before_a_second_has_elapsed() -> None:
    clock = ManualClock()
    tracker = RateTracker(clock, window_seconds=60)
    tracker.record(10)

    assert tracker.per_second() == 0.0, "the in-flight second is excluded, not extrapolated"
    assert tracker.total == 10


def test_rate_tracker_averages_over_completed_seconds() -> None:
    """Including the partially elapsed current second would under-report by up to the
    window's granularity — a rate that looks like a throughput drop that never happened."""
    clock = ManualClock()
    tracker = RateTracker(clock, window_seconds=60)

    tracker.record(5)
    clock.advance(1)
    assert tracker.per_second() == pytest.approx(5.0)

    clock.advance(1)  # one completed second with no traffic
    assert tracker.per_second() == pytest.approx(2.5)


def test_rate_tracker_forgets_traffic_older_than_its_window() -> None:
    clock = ManualClock()
    tracker = RateTracker(clock, window_seconds=5)
    tracker.record(100)

    clock.advance(10)

    assert tracker.per_second() == 0.0
    assert tracker.total == 100, "the lifetime total still remembers"


def test_rate_tracker_reuses_ring_buffer_slots() -> None:
    """Memory is O(window) regardless of throughput; stale slots are zeroed on write."""
    clock = ManualClock()
    tracker = RateTracker(clock, window_seconds=3)
    for _ in range(10):
        tracker.record(1)
        clock.advance(1)

    assert tracker.per_second() == pytest.approx(1.0)
    assert tracker.total == 10


def test_store_reports_ops_per_second(make_store: StoreFactory, clock) -> None:
    store = make_store()
    for index in range(30):
        store.set(f"k{index}", 1)
    clock.advance(1)

    assert store.stats_snapshot()["ops_per_second"] == pytest.approx(30.0)


def test_operation_count_includes_metadata_reads(make_store: StoreFactory) -> None:
    """`ops_per_second` measures load; a TTL probe is load even if it is not a lookup."""
    store = make_store()
    store.set("a", 1)
    store.exists("a")
    store.ttl("a")

    assert store.stats_snapshot()["total_operations"] == 3


# --------------------------------------------------------------------- global rollup


def test_global_stats_aggregate_across_namespaces(make_service) -> None:
    import asyncio

    service = make_service()

    async def scenario() -> dict:
        await service.set("a", "k", 1)
        await service.set("b", "k", 2)
        await service.get("a", "k")
        await service.get("b", "missing")
        return service.global_stats()

    stats = asyncio.run(scenario())

    assert stats["namespaces"] == 2
    assert stats["keys"] == 2
    assert stats["hit_count"] == 1
    assert stats["miss_count"] == 1
    assert stats["hit_rate"] == pytest.approx(0.5)
    assert stats["set_count"] == 2
    assert len(stats["namespaces_detail"]) == 2
