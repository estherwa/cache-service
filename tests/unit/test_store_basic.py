"""Basic cache operations: SET, GET, DELETE, EXISTS, TTL, EXPIRE, KEYS, MSET, MGET.

This is the "basic get/set/delete" coverage the task asks for, plus the edge cases that
are easy to get subtly wrong: a stored ``null``, aliasing between the caller's objects
and cache contents, and case-sensitive pattern matching.
"""

from __future__ import annotations

import pytest

from cacheservice.core.namespace import NO_EXPIRY
from cacheservice.errors import InvalidNameError, InvalidValueError
from tests.conftest import StoreFactory

VALUE = "x" * 8
"""Serializes to 10 bytes of JSON, so with a 1-character key an entry costs 11 bytes."""
ENTRY_SIZE = 11


def test_set_then_get_returns_the_value(make_store: StoreFactory) -> None:
    store = make_store()
    outcome = store.set("greeting", "hello")

    assert outcome.stored is True
    assert outcome.replaced is False

    result = store.get("greeting")
    assert result.found is True
    assert result.value == "hello"


@pytest.mark.parametrize(
    "value",
    [
        {"nested": {"list": [1, 2, 3]}},
        [1, "two", None, True],
        "plain string",
        42,
        3.5,
        True,
        False,
        None,
        {},
        [],
        "unicode: café 日本語 🧊",
    ],
)
def test_every_json_value_round_trips(make_store: StoreFactory, value: object) -> None:
    store = make_store()
    store.set("k", value)
    assert store.get("k").value == value


def test_a_stored_null_is_not_a_miss(make_store: StoreFactory) -> None:
    """``None`` is a legitimate cached value.

    Collapsing "stored null" and "not cached" is the classic cache-aside bug: the
    caller re-computes an expensive value on every request because the answer happens to
    be null. ``found`` is what keeps them distinct.
    """
    store = make_store()
    store.set("nothing", None)

    result = store.get("nothing")
    assert result.found is True
    assert result.value is None

    assert store.get("absent").found is False


def test_get_on_a_missing_key_is_a_miss(make_store: StoreFactory) -> None:
    store = make_store()
    result = store.get("nope")

    assert result.found is False
    assert result.value is None
    assert store.stats_snapshot()["miss_count"] == 1


def test_overwrite_replaces_the_value_and_the_accounting(make_store: StoreFactory) -> None:
    store = make_store()
    store.set("k", "a" * 100)
    outcome = store.set("k", "b")

    assert outcome.replaced is True
    assert store.get("k").value == "b"
    assert store.key_count == 1
    assert store.memory_bytes == len('"b"') + 1, "the old value's bytes must be released"


def test_stored_values_are_isolated_from_caller_objects(make_store: StoreFactory) -> None:
    """Values are serialized on write and rebuilt on read, so nothing is shared.

    Had the decoded object been stored by reference, both mutations below would have
    silently rewritten cache contents with no SET call involved — a data-corruption bug
    that is invisible until two callers disagree about what is cached.
    """
    store = make_store()
    original = {"items": [1, 2]}
    store.set("k", original)

    original["items"].append(3)  # mutate the caller's object after writing
    assert store.get("k").value == {"items": [1, 2]}

    first_read = store.get("k").value
    first_read["items"].append(99)  # mutate what a read handed back
    assert store.get("k").value == {"items": [1, 2]}


def test_delete_reports_whether_the_key_existed(make_store: StoreFactory) -> None:
    store = make_store()
    store.set("k", VALUE)

    assert store.delete("k") is True
    assert store.delete("k") is False
    assert store.key_count == 0
    assert store.memory_bytes == 0


def test_exists_does_not_affect_hit_rate_or_ordering(make_store: StoreFactory) -> None:
    """EXISTS never saves a trip to the origin, so it must not move the hit rate."""
    store = make_store(eviction_policy="lru")
    store.set("a", VALUE)
    store.set("b", VALUE)

    assert store.exists("a") is True
    assert store.exists("missing") is False

    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["miss_count"]) == (0, 0)
    assert store.eviction_order() == ["a", "b"], "probing 'a' must not promote it"


def test_ttl_reports_remaining_lifetime_without_counting_a_lookup(
    make_store: StoreFactory, clock
) -> None:
    store = make_store()
    store.set("volatile", VALUE, ttl_seconds=60)
    store.set("permanent", VALUE)

    clock.advance(10)

    volatile = store.ttl("volatile")
    assert volatile.found is True
    assert volatile.ttl_remaining == pytest.approx(50.0)

    permanent = store.ttl("permanent")
    assert permanent.found is True
    assert permanent.ttl_remaining is None, "no expiry means no remaining TTL, not zero"

    assert store.ttl("absent").found is False
    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["miss_count"]) == (0, 0)


def test_expire_sets_a_ttl_on_an_existing_key(make_store: StoreFactory, clock) -> None:
    store = make_store()
    store.set("k", VALUE)
    assert store.ttl("k").ttl_remaining is None

    assert store.expire("k", 30) is True

    assert store.ttl("k").ttl_remaining == pytest.approx(30.0)
    clock.advance(31)
    assert store.get("k").found is False


def test_expire_can_make_a_key_permanent(make_store: StoreFactory, clock) -> None:
    store = make_store(default_ttl_seconds=5)
    store.set("k", VALUE)

    assert store.expire("k", NO_EXPIRY) is True

    clock.advance(1_000)
    assert store.get("k").found is True
    assert store.stats_snapshot()["volatile_keys"] == 0


def test_expire_on_a_missing_key_reports_failure(make_store: StoreFactory) -> None:
    store = make_store()
    assert store.expire("ghost", 10) is False


def test_expire_does_not_count_as_an_access(make_store: StoreFactory) -> None:
    """Otherwise re-dating a key would also protect it from LRU eviction."""
    store = make_store(eviction_policy="lru")
    for key in ("a", "b", "c"):
        store.set(key, VALUE)

    store.expire("a", 100)

    assert store.eviction_order() == ["a", "b", "c"]


def test_namespace_default_ttl_applies_when_none_is_given(
    make_store: StoreFactory, clock
) -> None:
    store = make_store(default_ttl_seconds=10)
    store.set("k", VALUE)

    assert store.ttl("k").ttl_remaining == pytest.approx(10.0)
    clock.advance(11)
    assert store.get("k").found is False


def test_explicit_no_expiry_overrides_the_namespace_default(
    make_store: StoreFactory, clock
) -> None:
    store = make_store(default_ttl_seconds=10)
    store.set("k", VALUE, ttl_seconds=NO_EXPIRY)

    clock.advance(1_000)
    assert store.get("k").found is True


# ---------------------------------------------------------------------------------- KEYS


def test_keys_filters_by_glob_pattern(make_store: StoreFactory) -> None:
    store = make_store()
    for key in ("user:1", "user:2", "session:1"):
        store.set(key, VALUE)

    page = store.keys("user:*")

    assert sorted(page.keys) == ["user:1", "user:2"]
    assert page.complete is True


def test_keys_matching_is_case_sensitive(make_store: StoreFactory) -> None:
    """Regression guard for a platform-dependent bug.

    ``fnmatch.fnmatch`` normalises case on Windows, so the obvious implementation would
    match ``USER:1`` here on Windows and not on Linux — the same request returning
    different data depending on where the container happens to run.
    """
    store = make_store()
    store.set("user:1", VALUE)
    store.set("USER:1", VALUE)

    assert store.keys("user:*").keys == ["user:1"]
    assert store.keys("USER:*").keys == ["USER:1"]


def test_keys_paginates_through_the_whole_namespace(make_store: StoreFactory) -> None:
    store = make_store()
    for index in range(10):
        store.set(f"k{index}", VALUE)

    collected: list[str] = []
    cursor = 0
    pages = 0
    while True:
        page = store.keys("*", cursor=cursor, limit=3)
        collected.extend(page.keys)
        pages += 1
        if page.complete:
            break
        cursor = page.cursor
        assert pages < 20, "pagination failed to terminate"

    assert sorted(collected) == sorted(f"k{index}" for index in range(10))
    assert pages > 1, "the limit must actually split the result"


def test_keys_hides_expired_entries(make_store: StoreFactory, clock) -> None:
    store = make_store()
    store.set("lives", VALUE)
    store.set("dies", VALUE, ttl_seconds=5)

    clock.advance(6)

    assert store.keys("*").keys == ["lives"]
    assert store.key_count == 1, "listing also reclaims what it filtered out"


def test_keys_rejects_pathological_patterns(make_store: StoreFactory) -> None:
    """Glob patterns become regexes; a wildcard-dense one backtracks exponentially."""
    store = make_store()

    with pytest.raises(InvalidNameError):
        store.keys("*a" * 20)

    with pytest.raises(InvalidNameError):
        store.keys("x" * 300)


# ----------------------------------------------------------------------------- bulk ops


def test_mget_reads_many_keys_and_marks_the_missing_ones(make_store: StoreFactory) -> None:
    store = make_store()
    store.set("a", 1)
    store.set("b", 2)

    results = store.mget(["a", "b", "missing"])

    assert results["a"].value == 1
    assert results["b"].value == 2
    assert results["missing"].found is False
    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["miss_count"]) == (2, 1), "each key counts separately"


def test_mget_deduplicates_repeated_keys(make_store: StoreFactory) -> None:
    store = make_store()
    store.set("a", 1)

    results = store.mget(["a", "a", "a"])

    assert list(results) == ["a"]
    assert store.stats_snapshot()["hit_count"] == 1


def test_mset_writes_every_item(make_store: StoreFactory) -> None:
    store = make_store()
    outcomes = store.mset([("a", 1, None), ("b", 2, 60.0)])

    assert all(outcome.stored for outcome in outcomes.values())
    assert store.get("a").value == 1
    assert store.ttl("b").ttl_remaining == pytest.approx(60.0)


def test_mset_is_all_or_nothing(make_store: StoreFactory) -> None:
    """A bad item late in the batch must not leave the earlier ones written."""
    store = make_store()

    with pytest.raises(InvalidValueError):
        store.mset([("good", 1, None), ("bad", float("nan"), None)])

    assert store.key_count == 0
    assert store.get("good").found is False


def test_mdelete_reports_per_key_results(make_store: StoreFactory) -> None:
    store = make_store()
    store.set("a", 1)

    assert store.mdelete(["a", "b"]) == {"a": True, "b": False}


def test_get_or_set_stores_only_on_a_miss(make_store: StoreFactory) -> None:
    store = make_store()

    first, computed_first = store.get_or_set("k", "computed")
    second, computed_second = store.get_or_set("k", "different")

    assert (first.value, computed_first) == ("computed", True)
    assert (second.value, computed_second) == ("computed", False)
    stats = store.stats_snapshot()
    assert stats["miss_count"] == 1, "the computing call is a miss"
    assert stats["hit_count"] == 1


def test_flush_empties_the_namespace_but_keeps_statistics(make_store: StoreFactory) -> None:
    store = make_store()
    store.set("a", VALUE)
    store.get("a")
    store.get("missing")

    removed = store.flush()

    assert removed == 1
    assert store.key_count == 0
    assert store.memory_bytes == 0
    stats = store.stats_snapshot()
    assert (stats["hit_count"], stats["miss_count"]) == (1, 1)
    assert stats["flushes"] == 1


# ---------------------------------------------------------------------------- validation


@pytest.mark.parametrize("key", ["", "with\nnewline", "with\x00null", "tab\there"])
def test_invalid_keys_are_rejected(make_store: StoreFactory, key: str) -> None:
    """Keys reach structured logs, so a newline would let a caller forge log records."""
    store = make_store()
    with pytest.raises(InvalidNameError):
        store.set(key, VALUE)


def test_oversized_keys_are_rejected(make_store: StoreFactory) -> None:
    store = make_store(max_key_bytes=10)
    with pytest.raises(InvalidNameError):
        store.set("k" * 11, VALUE)


def test_key_length_is_measured_in_bytes_not_characters(make_store: StoreFactory) -> None:
    """Memory is charged in bytes, so the limit has to be in bytes to mean anything."""
    store = make_store(max_key_bytes=4)
    store.set("ab", VALUE)  # 2 bytes, fits

    with pytest.raises(InvalidNameError):
        store.set("日本", VALUE)  # 2 characters but 6 UTF-8 bytes


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected(make_store: StoreFactory, value: float) -> None:
    """Python emits non-standard ``NaN``/``Infinity`` JSON that strict clients reject.

    Storing such a value would produce a response this service cannot hand to a Go or
    Java client, so it is refused at write time instead.
    """
    store = make_store()
    with pytest.raises(InvalidValueError):
        store.set("k", value)

    assert store.key_count == 0
