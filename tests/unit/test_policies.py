"""Eviction policies in isolation.

These tests target the ordering index directly, with no store, no clock-driven TTL and
no serialization, so a failure points at the data structure rather than at the cache.
The store-level counterparts (``test_eviction_behaviour.py``) then prove the store
actually consults the index it was given.
"""

from __future__ import annotations

import pytest

from cacheservice.core.clock import ManualClock
from cacheservice.core.policies import (
    POLICY_NAMES,
    FIFOPolicy,
    LFUPolicy,
    LRUPolicy,
    RandomPolicy,
    TTLPolicy,
    create_policy,
)
from cacheservice.core.policies.base import PolicyOptions
from cacheservice.errors import UnknownPolicyError
from tests.conftest import make_entry


@pytest.fixture
def options() -> PolicyOptions:
    return PolicyOptions(lfu_decay_interval_seconds=0.0, random_seed=1234)


# --------------------------------------------------------------------------------- LRU


def test_lru_evicts_the_least_recently_used_key(options: PolicyOptions) -> None:
    policy = LRUPolicy(options, ManualClock())
    for key in ("a", "b", "c"):
        policy.insert(key, make_entry(key))

    assert policy.victim() == "a"

    policy.touch("a")  # a becomes most recently used
    assert policy.victim() == "b"
    assert policy.eviction_order() == ["b", "c", "a"]


def test_lru_victim_does_not_mutate_the_ordering(options: PolicyOptions) -> None:
    """Peeking must be idempotent, or repeated admission checks would rotate the index."""
    policy = LRUPolicy(options, ManualClock())
    for key in ("a", "b", "c"):
        policy.insert(key, make_entry(key))

    assert [policy.victim() for _ in range(3)] == ["a", "a", "a"]
    assert policy.eviction_order() == ["a", "b", "c"]


def test_lru_touch_on_an_unknown_key_is_a_no_op(options: PolicyOptions) -> None:
    """A read that lazily expired its key still calls touch; it must not resurrect it."""
    policy = LRUPolicy(options, ManualClock())
    policy.insert("a", make_entry("a"))
    policy.touch("ghost")
    assert policy.eviction_order() == ["a"]


# -------------------------------------------------------------------------------- FIFO


def test_fifo_ignores_reads(options: PolicyOptions) -> None:
    policy = FIFOPolicy(options, ManualClock())
    for key in ("a", "b", "c"):
        policy.insert(key, make_entry(key))

    policy.touch("a")
    policy.touch("a")
    assert policy.victim() == "a", "FIFO must order by arrival, not by access"


def test_fifo_treats_an_overwrite_as_a_new_arrival(options: PolicyOptions) -> None:
    """Documented semantic: the old value is gone, so its arrival time is meaningless."""
    policy = FIFOPolicy(options, ManualClock())
    for key in ("a", "b", "c"):
        policy.insert(key, make_entry(key))

    prior = policy.remove("a")  # how the store models an overwrite
    policy.insert("a", make_entry("a"), prior)

    assert policy.eviction_order() == ["b", "c", "a"]


# --------------------------------------------------------------------------------- LFU


def test_lfu_evicts_the_least_frequently_used_key(options: PolicyOptions) -> None:
    policy = LFUPolicy(options, ManualClock())
    for key in ("a", "b", "c"):
        policy.insert(key, make_entry(key))

    policy.touch("a")
    policy.touch("a")
    policy.touch("b")

    assert policy.frequency("a") == 3
    assert policy.frequency("b") == 2
    assert policy.frequency("c") == 1
    assert policy.victim() == "c"


def test_lfu_breaks_frequency_ties_by_recency(options: PolicyOptions) -> None:
    """The common case is a mass of frequency-1 keys; without this the choice is arbitrary."""
    policy = LFUPolicy(options, ManualClock())
    for key in ("a", "b", "c"):
        policy.insert(key, make_entry(key))

    assert policy.frequency("a") == policy.frequency("b") == policy.frequency("c") == 1
    assert policy.victim() == "a", "oldest key inside the minimum bucket goes first"
    assert policy.eviction_order() == ["a", "b", "c"]


def test_lfu_min_freq_advances_when_the_minimum_bucket_empties_by_promotion(
    options: PolicyOptions,
) -> None:
    policy = LFUPolicy(options, ManualClock())
    policy.insert("only", make_entry("only"))
    policy.touch("only")
    assert policy.snapshot()["min_freq"] == 2
    assert policy.victim() == "only"


def test_lfu_min_freq_recomputes_when_the_minimum_bucket_empties_by_removal(
    options: PolicyOptions,
) -> None:
    """Removal gives no guarantee about the next minimum, unlike promotion."""
    policy = LFUPolicy(options, ManualClock())
    for key in ("cold", "warm"):
        policy.insert(key, make_entry(key))
    for _ in range(4):
        policy.touch("warm")  # warm -> 5, leaving buckets {1: [cold], 5: [warm]}

    policy.remove("cold")

    assert policy.snapshot()["min_freq"] == 5
    assert policy.victim() == "warm"


def test_lfu_carries_frequency_across_an_overwrite(options: PolicyOptions) -> None:
    """A rewrite must not launder a hot key back to the eviction front."""
    policy = LFUPolicy(options, ManualClock())
    policy.insert("hot", make_entry("hot"))
    policy.touch("hot")
    policy.touch("hot")
    assert policy.frequency("hot") == 3

    prior = policy.remove("hot")
    policy.insert("hot", make_entry("hot"), prior)

    assert policy.frequency("hot") == 4, "a write counts as an access, so 3 -> 4"


def test_lfu_counter_saturates_without_losing_recency_ordering() -> None:
    policy = LFUPolicy(PolicyOptions(lfu_max_freq=3, lfu_decay_interval_seconds=0.0), ManualClock())
    for key in ("a", "b"):
        policy.insert(key, make_entry(key))
    for _ in range(10):
        policy.touch("a")
        policy.touch("b")

    assert policy.frequency("a") == policy.frequency("b") == 3
    # b was touched last, so a is the older of the two saturated keys.
    assert policy.victim() == "a"


def test_lfu_aging_halves_counters_and_preserves_relative_order() -> None:
    clock = ManualClock()
    policy = LFUPolicy(PolicyOptions(lfu_decay_interval_seconds=10.0), clock)
    for key in ("cold", "hot"):
        policy.insert(key, make_entry(key))
    for _ in range(7):
        policy.touch("hot")  # hot -> 8, cold -> 1

    assert policy.maintain(clock.monotonic() + 5) == 0, "too early to age"

    aged = policy.maintain(clock.monotonic() + 11)

    assert aged == 2
    assert policy.frequency("hot") == 4
    assert policy.frequency("cold") == 1, "floored at 1, not zero"
    assert policy.eviction_order() == ["cold", "hot"], "aging must not scramble the ranking"


def test_lfu_aging_lets_a_once_hot_key_become_evictable() -> None:
    """The point of decay: yesterday's batch job must not pin the cache forever."""
    clock = ManualClock()
    policy = LFUPolicy(PolicyOptions(lfu_decay_interval_seconds=10.0), clock)
    policy.insert("yesterday", make_entry("yesterday"))
    for _ in range(15):
        policy.touch("yesterday")  # frequency 16

    for round_index in range(4):  # 16 -> 8 -> 4 -> 2 -> 1
        policy.maintain(clock.monotonic() + 11 * (round_index + 1))

    policy.insert("today", make_entry("today"))
    policy.touch("today")  # frequency 2 beats the decayed 1

    assert policy.frequency("yesterday") == 1
    assert policy.victim() == "yesterday"


def test_lfu_aging_disabled_when_interval_is_zero() -> None:
    clock = ManualClock()
    policy = LFUPolicy(PolicyOptions(lfu_decay_interval_seconds=0.0), clock)
    policy.insert("a", make_entry("a"))
    policy.touch("a")

    assert policy.maintain(clock.monotonic() + 10_000) == 0
    assert policy.frequency("a") == 2


def test_lfu_reconfigure_keeps_frequencies() -> None:
    """Retuning the decay interval must not throw away the state being tuned."""
    policy = LFUPolicy(PolicyOptions(lfu_decay_interval_seconds=60.0), ManualClock())
    policy.insert("a", make_entry("a"))
    policy.touch("a")

    policy.reconfigure(PolicyOptions(lfu_decay_interval_seconds=5.0))

    assert policy.frequency("a") == 2


# --------------------------------------------------------------------------------- TTL


def test_ttl_policy_evicts_the_nearest_expiry_first(options: PolicyOptions) -> None:
    policy = TTLPolicy(options, ManualClock())
    policy.insert("late", make_entry("late", expires_at=100.0))
    policy.insert("soon", make_entry("soon", expires_at=5.0))
    policy.insert("mid", make_entry("mid", expires_at=50.0))

    assert policy.eviction_order() == ["soon", "mid", "late"]
    assert policy.victim() == "soon"


def test_ttl_policy_considers_non_expiring_keys_last(options: PolicyOptions) -> None:
    policy = TTLPolicy(options, ManualClock())
    policy.insert("forever", make_entry("forever"))
    policy.insert("volatile", make_entry("volatile", expires_at=10.0))

    assert policy.victim() == "volatile"
    policy.remove("volatile")
    assert policy.victim() == "forever"


def test_ttl_policy_discards_stale_heap_records(options: PolicyOptions) -> None:
    """Removal is lazy, so the heap holds tombstones; they must never be returned."""
    policy = TTLPolicy(options, ManualClock())
    policy.insert("a", make_entry("a", expires_at=1.0))
    policy.insert("b", make_entry("b", expires_at=2.0))
    policy.remove("a")

    assert policy.victim() == "b"
    assert policy.snapshot()["volatile_keys"] == 1


def test_ttl_policy_reindexes_when_a_ttl_changes(options: PolicyOptions) -> None:
    policy = TTLPolicy(options, ManualClock())
    entry_a = make_entry("a", expires_at=100.0)
    policy.insert("a", entry_a)
    policy.insert("b", make_entry("b", expires_at=50.0))
    assert policy.victim() == "b"

    entry_a.expires_at = 1.0
    policy.reindex_expiry("a", entry_a)

    assert policy.victim() == "a"


def test_ttl_policy_compacts_a_tombstone_heavy_heap(options: PolicyOptions) -> None:
    policy = TTLPolicy(options, ManualClock())
    for index in range(200):
        key = f"k{index}"
        policy.insert(key, make_entry(key, expires_at=float(index)))
    for index in range(190):
        policy.remove(f"k{index}")

    assert policy.snapshot()["heap_records"] == 200
    removed = policy.maintain(0.0)

    assert removed == 190
    assert policy.snapshot()["heap_records"] == 10
    assert policy.victim() == "k190"


# ------------------------------------------------------------------------------ RANDOM


def test_random_policy_only_ever_names_resident_keys() -> None:
    policy = RandomPolicy(PolicyOptions(random_seed=7), ManualClock())
    keys = {"a", "b", "c", "d", "e"}
    for key in sorted(keys):
        policy.insert(key, make_entry(key))

    drawn = {policy.victim() for _ in range(200)}

    assert drawn == keys, "every resident key must be reachable (dense array, uniform draw)"


def test_random_policy_swap_remove_keeps_the_array_dense() -> None:
    """Removing from the middle must not leave a hole that biases or breaks sampling."""
    policy = RandomPolicy(PolicyOptions(random_seed=7), ManualClock())
    for key in ("a", "b", "c", "d", "e"):
        policy.insert(key, make_entry(key))

    policy.remove("c")

    assert len(policy) == 4
    assert {policy.victim() for _ in range(200)} == {"a", "b", "d", "e"}


def test_random_policy_is_reproducible_when_seeded() -> None:
    def draw() -> list[str | None]:
        policy = RandomPolicy(PolicyOptions(random_seed=99), ManualClock())
        for key in ("a", "b", "c", "d"):
            policy.insert(key, make_entry(key))
        return [policy.victim() for _ in range(10)]

    assert draw() == draw()


def test_empty_policies_have_no_victim(options: PolicyOptions) -> None:
    for name in POLICY_NAMES:
        policy = create_policy(name, options, ManualClock())
        assert policy.victim() is None, name
        assert len(policy) == 0


def test_clear_empties_every_policy(options: PolicyOptions) -> None:
    for name in POLICY_NAMES:
        policy = create_policy(name, options, ManualClock())
        policy.insert("a", make_entry("a", expires_at=1.0))
        policy.clear()
        assert len(policy) == 0
        assert policy.victim() is None, name


def test_unknown_policy_name_is_a_client_error(options: PolicyOptions) -> None:
    with pytest.raises(UnknownPolicyError) as excinfo:
        create_policy("mru", options, ManualClock())

    assert excinfo.value.http_status == 422
    assert "mru" in excinfo.value.message
