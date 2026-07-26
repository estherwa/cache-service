"""Memory accounting and limit enforcement.

``entry_overhead_bytes`` is 0 here (see ``conftest``) so an entry costs exactly
``len(key) + len(json)`` and these tests can assert byte counts rather than "roughly".
A one-character key plus ``"x" * 8`` is 1 + 10 = 11 bytes, which is the unit everything
below is expressed in.
"""

from __future__ import annotations

import random

import pytest

from cacheservice.core.codec import JsonCodec, entry_size
from cacheservice.errors import BatchTooLargeError, ValueTooLargeError
from tests.conftest import StoreFactory

VALUE = "x" * 8
ENTRY = 11
"""Accounted size of one ``key=<1 char>``, ``value="x"*8`` entry."""


def test_accounted_size_is_key_plus_payload_plus_overhead() -> None:
    payload = JsonCodec().encode(VALUE)

    assert len(payload) == 10, 'JSON adds the two quote characters'
    assert entry_size("a", payload, overhead_bytes=0) == 11
    assert entry_size("a", payload, overhead_bytes=200) == 211


def test_memory_usage_tracks_the_stored_entries(make_store: StoreFactory) -> None:
    store = make_store(max_memory_bytes=10_000)
    for key in ("a", "b", "c"):
        store.set(key, VALUE)

    assert store.memory_bytes == 3 * ENTRY
    assert store.stats_snapshot()["memory_bytes"] == 3 * ENTRY


def test_overwriting_releases_the_previous_value(make_store: StoreFactory) -> None:
    """A missed subtraction here leaks bytes until the namespace evicts everything."""
    store = make_store(max_memory_bytes=10_000)
    store.set("a", "y" * 500)
    assert store.memory_bytes == 1 + 502

    store.set("a", "z")

    assert store.memory_bytes == 1 + 3
    assert store.key_count == 1


def test_deleting_releases_the_bytes(make_store: StoreFactory) -> None:
    store = make_store(max_memory_bytes=10_000)
    store.set("a", VALUE)
    store.delete("a")

    assert store.memory_bytes == 0
    assert store.verify_integrity() == []


def test_a_write_over_the_limit_evicts_to_make_room(make_store: StoreFactory) -> None:
    store = make_store(
        max_memory_bytes=3 * ENTRY, eviction_low_watermark_ratio=1.0, eviction_policy="lru"
    )
    for key in ("a", "b", "c"):
        store.set(key, VALUE)
    assert store.memory_bytes == 3 * ENTRY

    outcome = store.set("d", VALUE)

    assert outcome.evicted_keys == ["a"], "LRU drops the least recently used entry"
    assert sorted(store.keys("*").keys) == ["b", "c", "d"]
    assert store.memory_bytes == 3 * ENTRY
    assert store.stats_snapshot()["evictions"]["memory_pressure"] == 1


def test_eviction_frees_down_to_the_low_watermark_in_one_batch(
    make_store: StoreFactory,
) -> None:
    """Batching amortises eviction instead of paying for it on every single write.

    Freeing exactly enough would put the namespace back at the limit, so the very next
    write evicts again — one eviction per write, forever, at the worst possible moment.
    """
    store = make_store(max_memory_bytes=100, eviction_low_watermark_ratio=0.95)
    for key in "abcdefghi":
        store.set(key, VALUE)  # 9 * 11 = 99 bytes, just under the limit

    store.set("j", VALUE)  # would reach 110; must free down to 95 or below

    stats = store.stats_snapshot()
    assert stats["evictions"]["memory_pressure"] == 2
    assert stats["keys"] == 8
    assert stats["memory_bytes"] == 88
    assert store.memory_bytes <= 95


def test_an_entry_too_large_to_ever_fit_is_rejected_without_evicting_anything(
    make_store: StoreFactory,
) -> None:
    """The failure mode this ordering prevents.

    "Evict until it fits" would empty the entire namespace for a write that is
    arithmetically impossible, then still fail — turning one oversized request into a
    full cache flush and a stampede on the origin.
    """
    store = make_store(max_memory_bytes=3 * ENTRY)
    for key in ("a", "b", "c"):
        store.set(key, VALUE)

    with pytest.raises(ValueTooLargeError) as excinfo:
        store.set("d", "y" * 500)

    assert excinfo.value.http_status == 413
    assert sorted(store.keys("*").keys) == ["a", "b", "c"], "no collateral damage"
    assert store.memory_bytes == 3 * ENTRY
    assert store.stats_snapshot()["rejected_too_large"] == 1


def test_a_value_over_the_per_value_cap_is_rejected(make_store: StoreFactory) -> None:
    """A separate, smaller cap so one entry cannot monopolise a large namespace."""
    store = make_store(max_memory_bytes=1_000_000, max_value_bytes=32)

    with pytest.raises(ValueTooLargeError):
        store.set("k", "y" * 100)


def test_the_key_being_written_is_never_chosen_as_its_own_victim(
    make_store: StoreFactory,
) -> None:
    """Overwrite is modelled as remove-then-insert precisely to guarantee this.

    Under FIFO the oldest key is the first victim. Rewriting that key with a larger
    value has to evict *other* entries; if the admission logic could pick the key it is
    writing, the write would be silently lost.
    """
    store = make_store(
        max_memory_bytes=3 * ENTRY, eviction_low_watermark_ratio=0.95, eviction_policy="fifo"
    )
    for key in ("a", "b", "c"):
        store.set(key, VALUE)
    assert store.eviction_order()[0] == "a"

    store.set("a", "x" * 19)  # 22 bytes, needs room

    assert store.get("a").value == "x" * 19
    assert store.verify_integrity() == []


def test_the_key_count_cap_is_enforced_separately_from_bytes(
    make_store: StoreFactory,
) -> None:
    store = make_store(max_memory_bytes=1_000_000, max_keys=3, eviction_policy="fifo")
    for key in ("a", "b", "c", "d"):
        store.set(key, VALUE)

    assert store.key_count == 3
    assert sorted(store.keys("*").keys) == ["b", "c", "d"]
    stats = store.stats_snapshot()
    assert stats["evictions"]["max_keys"] == 1
    assert stats["evictions"]["memory_pressure"] == 0, "the cause is reported accurately"


def test_expired_entries_are_reclaimed_before_live_ones_are_evicted(
    make_store: StoreFactory, clock
) -> None:
    """Dead entries are free to drop; evicting live data while corpses sit there is waste."""
    store = make_store(max_memory_bytes=3 * ENTRY, eviction_low_watermark_ratio=1.0)
    store.set("dead1", VALUE[:6], ttl_seconds=1)
    store.set("dead2", VALUE[:6], ttl_seconds=1)
    clock.advance(2)

    store.set("a", VALUE)

    stats = store.stats_snapshot()
    assert stats["evictions"]["memory_pressure"] == 0
    assert stats["evictions"]["ttl_expired"] == 2
    assert store.keys("*").keys == ["a"]


def test_an_expired_entry_evicted_under_pressure_is_blamed_on_ttl_not_memory(
    make_store: StoreFactory, clock
) -> None:
    """Accurate attribution: `memory_pressure` should mean live data was sacrificed."""
    store = make_store(
        max_memory_bytes=2 * ENTRY,
        eviction_low_watermark_ratio=1.0,
        inline_purge_budget=0,  # disable the inline sweep so eviction meets the corpse
    )
    store.set("a", VALUE, ttl_seconds=1)
    store.set("b", VALUE, ttl_seconds=1)
    clock.advance(2)

    store.set("c", VALUE)

    stats = store.stats_snapshot()
    assert stats["evictions"]["ttl_expired"] >= 1
    assert stats["evictions"]["memory_pressure"] == 0


def test_lowering_the_memory_limit_evicts_immediately(make_store: StoreFactory) -> None:
    """Otherwise the namespace stays over its stated limit until the next write arrives."""
    store = make_store(max_memory_bytes=1_000, eviction_low_watermark_ratio=1.0)
    for index in range(10):
        store.set(f"k{index}", VALUE)  # 2-char keys, so 12 bytes each
    assert store.memory_bytes == 120

    store.update_config(store.config.with_overrides(max_memory_bytes=55))

    assert store.memory_bytes <= 55
    assert store.key_count == 4
    assert store.verify_integrity() == []


def test_lowering_the_key_cap_evicts_immediately(make_store: StoreFactory) -> None:
    store = make_store(max_memory_bytes=1_000_000)
    for index in range(10):
        store.set(f"k{index}", VALUE)

    store.update_config(store.config.with_overrides(max_keys=4))

    assert store.key_count == 4
    assert store.verify_integrity() == []


def test_a_batch_larger_than_the_namespace_is_rejected_atomically(
    make_store: StoreFactory,
) -> None:
    """Otherwise the tail of an "atomic" batch quietly evicts its own head."""
    store = make_store(max_memory_bytes=5 * ENTRY)
    items = [(f"k{index}", VALUE, None) for index in range(10)]

    with pytest.raises(BatchTooLargeError) as excinfo:
        store.mset(items)

    assert excinfo.value.http_status == 413
    assert store.key_count == 0


def test_the_limit_is_never_exceeded_under_mixed_random_writes(
    make_store: StoreFactory,
) -> None:
    """Property check across value sizes, overwrites, deletes and TTLs."""
    store = make_store(max_memory_bytes=2_000, eviction_low_watermark_ratio=0.9)
    rng = random.Random(20260726)

    for step in range(3_000):
        action = rng.random()
        key = f"key{rng.randrange(60)}"
        if action < 0.7:
            store.set(key, "v" * rng.randrange(1, 400), ttl_seconds=rng.choice([None, 5, 50]))
        elif action < 0.85:
            store.get(key)
        else:
            store.delete(key)
        if step % 250 == 0:
            assert store.verify_integrity() == [], f"integrity broke at step {step}"

    assert store.memory_bytes <= 2_000
    assert store.verify_integrity() == []


def test_overhead_accounting_charges_for_the_bookkeeping(make_store: StoreFactory) -> None:
    """With the real overhead constant, small entries cost mostly overhead.

    That is the point: a namespace holding a million 20-byte values does not use 20 MB,
    it uses ~220 MB, and a limit that ignores the difference is not a limit.
    """
    store = make_store(max_memory_bytes=1_000_000, entry_overhead_bytes=200)
    store.set("a", 1)

    assert store.memory_bytes == 1 + 1 + 200
    assert store.stats_snapshot()["memory_bytes"] == 202


def test_hit_rate_is_zero_rather_than_undefined_before_any_read(
    make_store: StoreFactory,
) -> None:
    store = make_store()
    assert store.stats_snapshot()["hit_rate"] == 0.0
