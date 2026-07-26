"""The expiry min-heap in isolation.

The interesting behaviour is lazy deletion. Removing an arbitrary element from a binary
heap is O(n), so deletes and overwrites leave their records behind and validation happens
at pop time. These tests pin down that a tombstone is recognised, that compaction bounds
the wasted memory, and that a budget bounds the work per sweep.
"""

from __future__ import annotations

from cacheservice.core.expiry import ExpiryIndex


def test_records_come_out_in_deadline_order() -> None:
    index = ExpiryIndex()
    index.add("late", 30.0, version=1)
    index.add("early", 10.0, version=1)
    index.add("mid", 20.0, version=1)

    due = list(index.pop_due(now=100.0))

    assert [key for key, _ in due] == ["early", "mid", "late"]


def test_only_records_past_their_deadline_are_yielded() -> None:
    index = ExpiryIndex()
    index.add("due", 5.0, version=1)
    index.add("pending", 50.0, version=1)

    assert [key for key, _ in index.pop_due(now=10.0)] == ["due"]
    assert len(index) == 1, "the pending record stays in the heap"


def test_next_deadline_is_a_cheap_should_i_bother_check() -> None:
    """A single array read, so hot paths can ask the question for free."""
    index = ExpiryIndex()
    assert index.next_deadline() is None
    assert index.has_due(now=1_000.0) is False

    index.add("k", 42.0, version=1)

    assert index.next_deadline() == 42.0
    assert index.has_due(now=41.0) is False
    assert index.has_due(now=42.0) is True


def test_a_budget_bounds_the_work_of_one_sweep() -> None:
    """What keeps the namespace lock hold time bounded during a mass expiry."""
    index = ExpiryIndex()
    for position in range(100):
        index.add(f"k{position}", float(position), version=1)

    first = list(index.pop_due(now=1_000.0, budget=25))

    assert len(first) == 25
    assert len(index) == 75
    assert len(list(index.pop_due(now=1_000.0, budget=None))) == 75


def test_the_version_is_what_makes_lazy_deletion_safe() -> None:
    """A record carries the generation of the entry it describes.

    Two records for the same key can coexist — one from the original write, one from an
    overwrite with a later deadline. The caller compares versions and discards the stale
    one, which is what stops the old record from deleting the new entry.
    """
    index = ExpiryIndex()
    index.add("k", 10.0, version=1)  # original write
    index.add("k", 900.0, version=2)  # overwritten with a longer TTL

    due = list(index.pop_due(now=100.0))

    assert due == [("k", 1)], "only the stale record surfaces; the caller rejects it"
    assert index.next_deadline() == 900.0


def test_tombstone_ratio_reports_how_much_of_the_heap_is_garbage() -> None:
    index = ExpiryIndex()
    for position in range(10):
        index.add(f"k{position}", float(position), version=1)

    assert index.tombstone_ratio(live_volatile_keys=10) == 0.0
    assert index.tombstone_ratio(live_volatile_keys=5) == 0.5
    assert index.tombstone_ratio(live_volatile_keys=0) == 1.0


def test_tombstone_ratio_of_an_empty_index_is_zero() -> None:
    assert ExpiryIndex().tombstone_ratio(live_volatile_keys=0) == 0.0


def test_compaction_drops_dead_records_and_keeps_the_heap_valid() -> None:
    index = ExpiryIndex()
    for position in range(50):
        index.add(f"k{position}", float(50 - position), version=1)
    live = {"k10", "k20", "k30"}

    removed = index.compact(lambda key, version: key in live)

    assert removed == 47
    assert len(index) == 3
    # Still a valid heap: deadlines come back out in ascending order.
    assert [key for key, _ in index.pop_due(now=1_000.0)] == ["k30", "k20", "k10"]


def test_clear_empties_the_index() -> None:
    index = ExpiryIndex()
    index.add("k", 1.0, version=1)
    index.clear()

    assert len(index) == 0
    assert index.next_deadline() is None
