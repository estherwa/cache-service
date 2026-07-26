"""Eviction policies as observed through the store.

``test_policies.py`` proves each index orders keys correctly. These tests prove the store
actually consults the index it was configured with — and, more usefully, that the five
policies make *visibly different* decisions given the identical workload. If a bug made
the store ignore its policy, the unit tests would still pass and these would not.
"""

from __future__ import annotations

import pytest

from tests.conftest import StoreFactory

VALUE = "x" * 8
ENTRY = 11
CAPACITY_3 = 3 * ENTRY


def _apply_shared_workload(store) -> None:
    """Three keys, then: 'a' read three times, 'b' once, 'c' once (in that order).

    Chosen so the policies disagree:

    * **recency** ranks 'a' oldest — its last read happened before b's and c's.
    * **frequency** ranks 'a' highest (4) and leaves b and c tied at 2, with 'b'
      promoted first, so 'b' is the coldest by the frequency-then-recency ordering.
    * **arrival** ranks 'a' oldest and ignores reads entirely.
    """
    for key in ("a", "b", "c"):
        store.set(key, VALUE)
    for _ in range(3):
        store.get("a")
    store.get("b")
    store.get("c")


@pytest.mark.parametrize(
    ("policy", "expected_victim"),
    [
        ("lru", "a"),  # 'a' was read longest ago
        ("lfu", "b"),  # 'a' is hottest; b and c tie at 2 and b is the older of the two
        ("fifo", "a"),  # first written, reads irrelevant
    ],
)
def test_each_policy_evicts_its_own_victim_for_the_same_workload(
    make_store: StoreFactory, policy: str, expected_victim: str
) -> None:
    store = make_store(
        eviction_policy=policy,
        max_memory_bytes=CAPACITY_3,
        eviction_low_watermark_ratio=1.0,
    )
    _apply_shared_workload(store)

    outcome = store.set("d", VALUE)

    assert outcome.evicted_keys == [expected_victim]
    assert expected_victim not in store.keys("*").keys
    assert store.key_count == 3


def test_lru_and_fifo_diverge_when_the_oldest_key_is_read(make_store: StoreFactory) -> None:
    """The one-line difference between the two policies, made observable.

    A single read on the oldest key protects it under LRU and does nothing under FIFO.
    """
    results = {}
    for policy in ("lru", "fifo"):
        store = make_store(
            eviction_policy=policy,
            max_memory_bytes=CAPACITY_3,
            eviction_low_watermark_ratio=1.0,
        )
        for key in ("a", "b", "c"):
            store.set(key, VALUE)
        store.get("a")
        results[policy] = store.set("d", VALUE).evicted_keys

    assert results["lru"] == ["b"], "reading 'a' promoted it, so 'b' is now the coldest"
    assert results["fifo"] == ["a"], "FIFO does not care that 'a' was just read"


def test_lfu_protects_a_frequently_used_key_that_lru_would_drop(
    make_store: StoreFactory,
) -> None:
    """The scenario LFU exists for: a hot key that has not been touched *most* recently."""
    for policy, survivor_expected in (("lfu", True), ("lru", False)):
        store = make_store(
            eviction_policy=policy,
            max_memory_bytes=CAPACITY_3,
            eviction_low_watermark_ratio=1.0,
        )
        store.set("hot", VALUE)
        for _ in range(20):
            store.get("hot")
        store.set("cold1", VALUE)
        store.set("cold2", VALUE)
        store.get("cold1")
        store.get("cold2")

        store.set("new", VALUE)

        assert ("hot" in store.keys("*").keys) is survivor_expected, policy


def test_ttl_policy_sacrifices_the_soonest_expiring_key_even_if_it_is_hot(
    make_store: StoreFactory,
) -> None:
    """Under ``ttl``, remaining lifetime outranks popularity.

    Dropping the entry that was about to vanish anyway costs the least future cache
    value, which is the whole argument for this policy.
    """
    # Capacity is expressed in keys, not bytes, so the assertion does not depend on how
    # long the (deliberately readable) key names happen to be.
    store = make_store(eviction_policy="ttl", max_memory_bytes=1_000_000, max_keys=3)
    store.set("long", VALUE, ttl_seconds=1_000)
    store.set("short", VALUE, ttl_seconds=10)
    store.set("mid", VALUE, ttl_seconds=100)
    for _ in range(50):
        store.get("short")  # very hot, but nearly expired

    outcome = store.set("new", VALUE, ttl_seconds=500)

    assert outcome.evicted_keys == ["short"]


def test_ttl_policy_prefers_expiring_keys_over_permanent_ones(
    make_store: StoreFactory,
) -> None:
    store = make_store(
        eviction_policy="ttl",
        max_memory_bytes=2 * ENTRY,
        eviction_low_watermark_ratio=1.0,
    )
    store.set("p", VALUE)  # permanent
    store.set("v", VALUE, ttl_seconds=1_000)

    outcome = store.set("n", VALUE)

    assert outcome.evicted_keys == ["v"]
    assert "p" in store.keys("*").keys


def test_random_policy_keeps_the_namespace_within_its_limit(
    make_store: StoreFactory,
) -> None:
    """No ordering guarantee to assert — only that it evicts, and evicts validly."""
    store = make_store(
        eviction_policy="random",
        max_memory_bytes=CAPACITY_3,
        eviction_low_watermark_ratio=1.0,
        random_seed=42,
    )
    for index in range(30):
        store.set(chr(ord("a") + index % 26) + str(index // 26), VALUE)

    assert store.memory_bytes <= CAPACITY_3
    assert store.key_count <= 3
    assert store.verify_integrity() == []
    assert store.stats_snapshot()["evictions"]["memory_pressure"] > 0


def test_lfu_aging_changes_which_key_is_evicted(make_store: StoreFactory, clock) -> None:
    """End-to-end proof that decay is wired into the store's maintenance pass.

    Without aging, 'yesterday' has an unbeatable counter and would survive forever. With
    aging, it decays below a modestly used newcomer and becomes evictable.
    """
    store = make_store(
        eviction_policy="lfu",
        max_memory_bytes=1_000_000,
        max_keys=2,
        lfu_decay_interval_seconds=10.0,
    )
    store.set("yesterday", VALUE)
    for _ in range(15):
        store.get("yesterday")  # frequency 16

    for _ in range(4):  # 16 -> 8 -> 4 -> 2 -> 1
        clock.advance(11)
        store.maintain()

    store.set("today", VALUE)
    store.get("today")  # frequency 2

    outcome = store.set("newcomer", VALUE)

    assert outcome.evicted_keys == ["yesterday"]


def test_switching_policy_rebuilds_the_index_over_existing_keys(
    make_store: StoreFactory, clock
) -> None:
    store = make_store(eviction_policy="lru", max_memory_bytes=1_000_000)
    # The rebuild sorts by `last_access`, so time has to actually move here. (The live
    # LRU index needs no timestamps at all — position in the list *is* the ordering.)
    for key in ("a", "b", "c"):
        store.set(key, VALUE)
        clock.advance(1)
    store.get("a")  # a becomes most recently used

    store.update_config(store.config.with_overrides(eviction_policy="fifo"))

    assert store.policy_name == "fifo"
    assert store.eviction_order() == ["b", "c", "a"], "rebuilt in last-access order"
    assert store.key_count == 3
    assert store.verify_integrity() == []


def test_switching_to_lfu_restarts_frequency_counters(make_store: StoreFactory) -> None:
    """Documented limitation: a non-LFU index carries no frequency history to restore."""
    store = make_store(eviction_policy="lru", max_memory_bytes=1_000_000)
    store.set("hot", VALUE)
    for _ in range(10):
        store.get("hot")

    store.update_config(store.config.with_overrides(eviction_policy="lfu"))

    assert store.stats_snapshot()["policy_state"]["min_freq"] == 1


def test_eviction_leaves_the_store_consistent(make_store: StoreFactory) -> None:
    """Every policy must keep the four internal structures in agreement."""
    for policy in ("lru", "lfu", "fifo", "ttl", "random"):
        store = make_store(
            eviction_policy=policy,
            max_memory_bytes=5 * ENTRY,
            eviction_low_watermark_ratio=0.8,
            random_seed=7,
        )
        for index in range(100):
            store.set(f"k{index % 40}", VALUE, ttl_seconds=None if index % 3 else 500)
        assert store.verify_integrity() == [], policy
