"""TTL expiration — the hybrid lazy + active strategy.

Time is driven by ``ManualClock``, so these assert exact boundaries (4.999s vs 5.0s)
instead of sleeping and hoping. The tests are grouped by which half of the strategy they
exercise, plus the interactions between them that are easy to get wrong.
"""

from __future__ import annotations

import pytest

from tests.conftest import StoreFactory

VALUE = "x" * 8


# ------------------------------------------------------------------ lazy expiration


def test_value_is_readable_right_up_to_its_deadline(make_store: StoreFactory, clock) -> None:
    store = make_store()
    store.set("k", VALUE, ttl_seconds=5)

    clock.advance(4.999)
    assert store.get("k").found is True

    clock.advance(0.001)  # exactly 5.000s elapsed
    assert store.get("k").found is False, "the deadline is inclusive: at t=TTL it is gone"


def test_expired_read_is_a_miss_and_reclaims_immediately(
    make_store: StoreFactory, clock
) -> None:
    store = make_store()
    store.set("k", VALUE, ttl_seconds=1)
    clock.advance(2)

    result = store.get("k")

    assert result.found is False
    assert result.expired is True
    assert store.key_count == 0, "the read that found the corpse buries it"
    assert store.memory_bytes == 0

    stats = store.stats_snapshot()
    assert stats["miss_count"] == 1
    assert stats["hit_count"] == 0, "an expired entry must never count as a hit"
    assert stats["evictions"]["ttl_expired"] == 1
    assert stats["expirations"] == {"lazy": 1, "active": 0}


def test_expired_keys_are_invisible_to_every_read_path(
    make_store: StoreFactory, clock
) -> None:
    store = make_store()
    store.mset([("a", 1, 1.0), ("b", 2, 1.0)])
    clock.advance(2)

    assert store.get("a").found is False
    assert store.exists("b") is False
    assert store.ttl("b").found is False
    assert store.mget(["a", "b"])["a"].found is False
    assert store.keys("*").keys == []


def test_deleting_an_expired_key_reports_absent(make_store: StoreFactory, clock) -> None:
    """It counts as a TTL expiration, not a delete: nothing visible was removed."""
    store = make_store()
    store.set("k", VALUE, ttl_seconds=1)
    clock.advance(2)

    assert store.delete("k") is False

    stats = store.stats_snapshot()
    assert stats["delete_count"] == 0
    assert stats["evictions"]["ttl_expired"] == 1


# ---------------------------------------------------------------- active expiration


def test_never_accessed_expired_keys_are_reclaimed_without_being_read(
    make_store: StoreFactory, clock
) -> None:
    """The gap lazy expiration cannot close, and the reason the janitor exists.

    A session cache full of expired sessions nobody returns for would otherwise stay
    resident forever, and the next live write would have to evict good data to fit.
    """
    store = make_store()
    for index in range(500):
        store.set(f"session:{index}", VALUE, ttl_seconds=30)
    assert store.key_count == 500

    clock.advance(31)
    reclaimed = store.purge_expired()

    assert reclaimed == 500
    assert store.key_count == 0
    assert store.memory_bytes == 0
    stats = store.stats_snapshot()
    assert stats["expirations"] == {"lazy": 0, "active": 500}
    assert stats["hit_count"] == 0, "reclaiming is not reading"


def test_active_expiration_respects_its_budget(make_store: StoreFactory, clock) -> None:
    """Bounded work per pass, so a mass expiry cannot hold the lock indefinitely."""
    store = make_store()
    for index in range(100):
        store.set(f"k{index}", VALUE, ttl_seconds=1)
    clock.advance(2)

    assert store.purge_expired(budget=30) == 30
    assert store.key_count == 70
    assert store.purge_expired(budget=1000) == 70
    assert store.key_count == 0


def test_only_due_keys_are_touched_by_a_sweep(make_store: StoreFactory, clock) -> None:
    """The heap means an idle namespace costs one comparison, not a scan."""
    store = make_store()
    store.set("soon", VALUE, ttl_seconds=1)
    store.set("later", VALUE, ttl_seconds=1_000)
    store.set("never", VALUE)

    clock.advance(2)

    assert store.purge_expired() == 1
    assert sorted(store.keys("*").keys) == ["later", "never"]


def test_statistics_are_exact_without_any_read(make_store: StoreFactory, clock) -> None:
    """Stats drain due expirations first, so they never report unservable keys.

    A stats endpoint that shows 500 keys the cache would 404 on is actively misleading
    during an incident, which is exactly when someone is reading it.
    """
    store = make_store()
    for index in range(50):
        store.set(f"k{index}", VALUE, ttl_seconds=10)

    clock.advance(11)
    stats = store.stats_snapshot()

    assert stats["keys"] == 0
    assert stats["memory_bytes"] == 0
    assert stats["volatile_keys"] == 0


# ------------------------------------------------------------- monotonic-time safety


def test_a_backwards_wall_clock_jump_does_not_affect_expiry(
    make_store: StoreFactory, clock
) -> None:
    """TTL uses ``time.monotonic``, so NTP corrections and DST cannot resurrect or kill keys.

    Using ``time.time()`` for expiry is the intuitive implementation and it breaks here:
    a one-hour backwards correction would make a 5-second entry live for an hour.
    """
    store = make_store()
    store.set("k", VALUE, ttl_seconds=5)

    clock.step_wall_clock(-3600)  # NTP steps the wall clock back an hour
    assert store.get("k").found is True

    clock.advance(6)
    assert store.get("k").found is False, "elapsed monotonic time is what decides"


def test_a_forwards_wall_clock_jump_does_not_expire_live_keys(
    make_store: StoreFactory, clock
) -> None:
    store = make_store()
    store.set("k", VALUE, ttl_seconds=60)

    clock.step_wall_clock(86_400)  # a day forward

    assert store.get("k").found is True
    assert store.ttl("k").ttl_remaining == pytest.approx(60.0)


# -------------------------------------------------------- expiry-index correctness


def test_overwriting_with_a_longer_ttl_survives_the_stale_heap_record(
    make_store: StoreFactory, clock
) -> None:
    """The core reason entries carry a ``version``.

    Removal from a binary heap is O(n), so the first write's record is left behind as a
    tombstone. Without version validation, that tombstone would delete the *new*,
    long-lived entry the moment the old deadline passed — data loss that only shows up
    under a rewrite-with-longer-TTL pattern.
    """
    store = make_store()
    store.set("k", "first", ttl_seconds=5)
    store.set("k", "second", ttl_seconds=100)

    clock.advance(6)  # the first record's deadline has passed
    assert store.purge_expired() == 0
    assert store.get("k").value == "second"

    clock.advance(95)
    assert store.get("k").found is False


def test_extending_a_ttl_survives_the_stale_heap_record(
    make_store: StoreFactory, clock
) -> None:
    store = make_store()
    store.set("k", VALUE, ttl_seconds=5)
    store.expire("k", 100)

    clock.advance(6)

    assert store.purge_expired() == 0
    assert store.get("k").found is True


def test_shortening_a_ttl_takes_effect(make_store: StoreFactory, clock) -> None:
    store = make_store()
    store.set("k", VALUE, ttl_seconds=1_000)
    store.expire("k", 1)

    clock.advance(2)

    assert store.purge_expired() == 1
    assert store.get("k").found is False


def test_removing_a_ttl_makes_the_key_permanent_despite_its_old_record(
    make_store: StoreFactory, clock
) -> None:
    store = make_store()
    store.set("k", VALUE, ttl_seconds=5)
    store.expire("k", -1)

    clock.advance(1_000)

    assert store.purge_expired() == 0
    assert store.get("k").found is True


def test_maintenance_compacts_a_tombstone_heavy_expiry_index(
    make_store: StoreFactory, clock
) -> None:
    """Repeatedly rewriting volatile keys grows a heap that is mostly garbage."""
    store = make_store()
    for round_index in range(50):
        for key in ("a", "b", "c"):
            store.set(key, f"v{round_index}", ttl_seconds=1_000)

    before = store.stats_snapshot()["expiry_index_records"]
    assert before == 150, "one record per write, tombstones included"

    report = store.maintain()

    assert report.compacted == 147
    assert store.stats_snapshot()["expiry_index_records"] == 3
    assert sorted(store.keys("*").keys) == ["a", "b", "c"]


# ------------------------------------------------------ stale-while-revalidate window


def test_stale_while_revalidate_serves_the_expired_value_inside_the_grace_window(
    make_store: StoreFactory, clock
) -> None:
    """This is what "return the stale value while refreshing" means concretely."""
    store = make_store(stale_while_revalidate_seconds=5)
    store.set("k", "cached", ttl_seconds=1)

    clock.advance(2)  # past the TTL, inside the grace window
    result = store.get("k")

    assert result.found is True
    assert result.value == "cached"
    assert result.stale is True
    assert result.refresh_ahead is True
    assert result.ttl_remaining == pytest.approx(0.0), "TTL is clamped, never negative"

    stats = store.stats_snapshot()
    assert stats["stale_hit_count"] == 1
    assert stats["hit_count"] == 1, "the client got a usable value, so it is a hit"


def test_the_grace_window_also_delays_physical_reclamation(
    make_store: StoreFactory, clock
) -> None:
    """A janitor that reclaimed at the TTL would make the grace window unreachable."""
    store = make_store(stale_while_revalidate_seconds=5)
    store.set("k", "cached", ttl_seconds=1)

    clock.advance(2)

    assert store.purge_expired() == 0
    assert store.key_count == 1


def test_the_value_is_gone_once_the_grace_window_closes(
    make_store: StoreFactory, clock
) -> None:
    store = make_store(stale_while_revalidate_seconds=5)
    store.set("k", "cached", ttl_seconds=1)

    clock.advance(7)  # 1s TTL + 5s grace, exceeded

    assert store.get("k").found is False
    assert store.key_count == 0


def test_without_a_grace_window_expiry_is_hard(make_store: StoreFactory, clock) -> None:
    store = make_store(stale_while_revalidate_seconds=0)
    store.set("k", "cached", ttl_seconds=1)

    clock.advance(1.001)

    assert store.get("k").found is False


# ---------------------------------------------------------------- refresh-ahead flag


def test_refresh_ahead_flags_an_entry_approaching_expiry(
    make_store: StoreFactory, clock
) -> None:
    store = make_store(refresh_ahead_ratio=0.2)
    store.set("k", VALUE, ttl_seconds=100)

    clock.advance(79)
    assert store.get("k").refresh_ahead is False, "21s left of 100s is outside the window"

    clock.advance(2)
    result = store.get("k")

    assert result.refresh_ahead is True, "19s left of 100s is inside the 20% window"
    assert result.stale is False, "still fresh; refresh-ahead acts before expiry"
    assert store.stats_snapshot()["refresh_ahead_signals"] == 1


def test_refresh_ahead_window_scales_with_the_entry_ttl(
    make_store: StoreFactory, clock
) -> None:
    store = make_store(refresh_ahead_ratio=0.5)
    store.set("short", VALUE, ttl_seconds=10)
    store.set("long", VALUE, ttl_seconds=1_000)

    clock.advance(6)

    assert store.get("short").refresh_ahead is True, "4s of 10s left"
    assert store.get("long").refresh_ahead is False, "994s of 1000s left"


def test_refresh_ahead_ignores_permanent_entries(make_store: StoreFactory, clock) -> None:
    store = make_store(refresh_ahead_ratio=0.5)
    store.set("k", VALUE)

    clock.advance(10_000)

    assert store.get("k").refresh_ahead is False
