"""Cache-aside, refresh-ahead and stampede protection.

These run against ``CacheService`` rather than ``CacheStore`` because the patterns are
where the cache talks to the outside world: they need an event loop, a loader and
background tasks. The loader is a plain async function, so no HTTP is involved and the
call count is exactly assertable.
"""

from __future__ import annotations

import asyncio

import pytest

from cacheservice.errors import LoaderNotConfiguredError


class RecordingLoader:
    """An origin that counts calls and can be made slow or broken."""

    def __init__(self, value="from-origin", delay: float = 0.0, fail: bool = False) -> None:
        self.value = value
        self.delay = delay
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, namespace: str, key: str):
        self.calls.append((namespace, key))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("origin unavailable")
        return self.value

    @property
    def call_count(self) -> int:
        return len(self.calls)


# ------------------------------------------------------------------- cache-aside


async def test_get_or_set_stores_the_fallback_only_on_a_miss(make_service) -> None:
    service = make_service()

    first, computed_first = await service.get_or_set("ns", "k", "computed")
    second, computed_second = await service.get_or_set("ns", "k", "ignored")

    assert (first.value, computed_first) == ("computed", True)
    assert (second.value, computed_second) == ("computed", False)


async def test_concurrent_get_or_set_produces_exactly_one_write(make_service) -> None:
    """The read and the conditional write are one atomic operation.

    A client-side GET-then-PUT cannot promise this: both clients would miss, both would
    compute, and the second write would clobber the first.
    """
    service = make_service()

    results = await asyncio.gather(
        *[service.get_or_set("ns", "k", f"value-{index}") for index in range(20)]
    )

    computed = [computed for _outcome, computed in results if computed]
    assert len(computed) == 1, "exactly one caller may store"
    stored = {outcome.value for outcome, _ in results}
    assert len(stored) == 1, "and everyone sees the same value"


async def test_get_or_load_calls_the_loader_on_a_miss_and_caches_the_result(
    make_service,
) -> None:
    loader = RecordingLoader()
    service = make_service()

    outcome, computed = await service.get_or_load("ns", "k", loader, ttl_seconds=60)

    assert (outcome.value, computed) == ("from-origin", True)
    assert loader.call_count == 1

    again, computed_again = await service.get_or_load("ns", "k", loader)
    assert (again.value, computed_again) == ("from-origin", False)
    assert loader.call_count == 1, "the second call is served from cache"


async def test_get_or_load_without_a_loader_is_a_configuration_error(
    make_service,
) -> None:
    service = make_service()

    with pytest.raises(LoaderNotConfiguredError) as excinfo:
        await service.get_or_load("ns", "k")

    assert excinfo.value.http_status == 409


# ------------------------------------------------------------- stampede protection


async def test_single_flight_collapses_a_stampede_into_one_origin_call(
    make_service,
) -> None:
    """The incident this prevents.

    A popular key expires, N concurrent requests all miss, and naive cache-aside sends all
    N to the origin — which falls over precisely because the cache had been doing its job.
    """
    loader = RecordingLoader(delay=0.02)
    service = make_service()

    results = await asyncio.gather(
        *[service.get_or_load("ns", "hot", loader) for _ in range(100)]
    )

    assert loader.call_count == 1, "100 concurrent misses, one origin call"
    assert all(outcome.value == "from-origin" for outcome, _ in results)
    assert service.global_stats()["single_flight"]["deduplicated"] == 99


async def test_single_flight_is_scoped_per_key(make_service) -> None:
    loader = RecordingLoader(delay=0.01)
    service = make_service()

    await asyncio.gather(
        *[service.get_or_load("ns", f"key{index}", loader) for index in range(5)]
    )

    assert loader.call_count == 5
    assert sorted(key for _ns, key in loader.calls) == [f"key{index}" for index in range(5)]


async def test_single_flight_is_scoped_per_namespace(make_service) -> None:
    """Namespaces are isolated, so the same key name in two of them is two keys."""
    loader = RecordingLoader(delay=0.01)
    service = make_service()

    await asyncio.gather(
        service.get_or_load("a", "shared", loader),
        service.get_or_load("b", "shared", loader),
    )

    assert loader.call_count == 2
    assert sorted(loader.calls) == [("a", "shared"), ("b", "shared")]


async def test_a_failing_loader_propagates_to_every_waiter(make_service) -> None:
    """Waiters must not hang forever or silently receive ``None``."""
    loader = RecordingLoader(delay=0.01, fail=True)
    service = make_service()

    results = await asyncio.gather(
        *[service.get_or_load("ns", "k", loader) for _ in range(10)],
        return_exceptions=True,
    )

    assert loader.call_count == 1
    assert all(isinstance(result, RuntimeError) for result in results)


async def test_a_new_flight_starts_after_the_previous_one_finished(
    make_service,
) -> None:
    """The flight is deregistered before waiters wake, so a retry is not blocked."""
    loader = RecordingLoader(fail=True)
    service = make_service()

    for _ in range(3):
        with pytest.raises(RuntimeError):
            await service.get_or_load("ns", "k", loader)

    assert loader.call_count == 3


# ------------------------------------------------------------------ refresh-ahead


async def test_refresh_ahead_refreshes_in_the_background_and_serves_immediately(
    make_service, clock
) -> None:
    loader = RecordingLoader(value="fresh")
    service = make_service(loader_factory=lambda _namespace: loader, refresh_ahead_ratio=0.2)
    await service.set("ns", "k", "original", ttl_seconds=100)

    clock.advance(85)  # 15s left of 100s: inside the 20% window
    outcome = await service.get("ns", "k")

    assert outcome.value == "original", "the caller is never made to wait for the refresh"
    assert outcome.refresh_ahead is True

    await service.wait_for_background()

    assert loader.call_count == 1
    assert (await service.get("ns", "k")).value == "fresh"


async def test_a_refresh_preserves_the_original_ttl(make_service, clock) -> None:
    """Writing the refreshed value with the namespace default would silently change its
    lifetime — and with no default, would make the key permanent and never refreshed again.
    """
    loader = RecordingLoader(value="fresh")
    service = make_service(loader_factory=lambda _namespace: loader, refresh_ahead_ratio=0.2)
    await service.set("ns", "k", "original", ttl_seconds=100)

    clock.advance(85)
    await service.get("ns", "k")
    await service.wait_for_background()

    refreshed = await service.ttl("ns", "k")
    assert refreshed.ttl_remaining == pytest.approx(100.0), "re-dated with its own TTL"


async def test_refresh_ahead_does_not_fire_outside_the_window(
    make_service, clock
) -> None:
    loader = RecordingLoader()
    service = make_service(loader_factory=lambda _namespace: loader, refresh_ahead_ratio=0.2)
    await service.set("ns", "k", "original", ttl_seconds=100)

    clock.advance(10)
    outcome = await service.get("ns", "k")
    await service.wait_for_background()

    assert outcome.refresh_ahead is False
    assert loader.call_count == 0


async def test_concurrent_reads_in_the_window_trigger_one_refresh(
    make_service, clock
) -> None:
    """Otherwise refresh-ahead becomes its own stampede on a hot key."""
    loader = RecordingLoader(value="fresh", delay=0.02)
    service = make_service(loader_factory=lambda _namespace: loader, refresh_ahead_ratio=0.2)
    await service.set("ns", "hot", "original", ttl_seconds=100)
    clock.advance(85)

    await asyncio.gather(*[service.get("ns", "hot") for _ in range(50)])
    await service.wait_for_background()

    assert loader.call_count == 1


async def test_refresh_ahead_is_skipped_when_the_namespace_has_no_loader(
    make_service, clock
) -> None:
    """The flag is still reported so a client can refresh on its own behalf."""
    service = make_service(loader_factory=lambda _namespace: None, refresh_ahead_ratio=0.2)
    await service.set("ns", "k", "original", ttl_seconds=100)

    clock.advance(85)
    outcome = await service.get("ns", "k")

    assert outcome.refresh_ahead is True
    assert service.global_stats()["refresh_ahead"]["started"] == 0


async def test_a_failed_refresh_leaves_the_cached_value_intact(
    make_service, clock
) -> None:
    """A detached background failure must degrade to "it expires normally", nothing worse."""
    loader = RecordingLoader(fail=True)
    service = make_service(loader_factory=lambda _namespace: loader, refresh_ahead_ratio=0.2)
    await service.set("ns", "k", "original", ttl_seconds=100)

    clock.advance(85)
    await service.get("ns", "k")
    await service.wait_for_background()

    # The entry is untouched and still fresh, so it keeps being served.
    assert (await service.get("ns", "k")).value == "original"

    stats = service.global_stats()["refresh_ahead"]
    assert stats["failed"] == 1
    assert stats["succeeded"] == 0
    # That second read was itself inside the refresh window, so it queued another
    # attempt: a failed refresh is retried on the next read rather than giving up.
    assert stats["started"] == 2
    await service.aclose()


async def test_a_refresh_for_a_deleted_namespace_is_dropped(
    make_service, clock
) -> None:
    loader = RecordingLoader(value="fresh", delay=0.02)
    service = make_service(loader_factory=lambda _namespace: loader, refresh_ahead_ratio=0.2)
    await service.set("ns", "k", "original", ttl_seconds=100)
    clock.advance(85)

    await service.get("ns", "k")
    service.registry.delete("ns")
    await service.wait_for_background()

    assert service.registry.find("ns") is None


# --------------------------------------------------- stale-while-revalidate together


async def test_a_stale_read_serves_the_old_value_and_refreshes_behind_it(
    make_service, clock
) -> None:
    """"Return the stale value while refreshing", end to end."""
    loader = RecordingLoader(value="fresh")
    service = make_service(
        loader_factory=lambda _namespace: loader,
        default_stale_while_revalidate_seconds=10,
        refresh_ahead_ratio=0.0,
    )
    await service.set("ns", "k", "original", ttl_seconds=5)

    clock.advance(6)  # past the TTL, inside the grace window
    outcome = await service.get("ns", "k")

    assert outcome.value == "original"
    assert outcome.stale is True

    await service.wait_for_background()
    refreshed = await service.get("ns", "k")

    assert refreshed.value == "fresh"
    assert refreshed.stale is False


async def test_get_or_load_does_not_block_on_a_stale_hit(make_service, clock) -> None:
    loader = RecordingLoader(value="fresh", delay=0.05)
    service = make_service(
        loader_factory=lambda _namespace: loader,
        default_stale_while_revalidate_seconds=10,
        refresh_ahead_ratio=0.0,
    )
    await service.set("ns", "k", "original", ttl_seconds=5)
    clock.advance(6)

    outcome, computed = await service.get_or_load("ns", "k", loader)

    assert (outcome.value, computed) == ("original", False)
    await service.wait_for_background()
    assert loader.call_count == 1


# ---------------------------------------------------------------------- lifecycle


async def test_reads_against_an_unknown_namespace_are_clean_misses(
    make_service,
) -> None:
    service = make_service()

    assert (await service.get("ghost", "k")).found is False
    assert (await service.exists("ghost", "k")) is False
    assert (await service.ttl("ghost", "k")).found is False
    assert (await service.delete("ghost", "k")) is False
    assert (await service.mget("ghost", ["a", "b"]))["a"].found is False
    assert (await service.keys("ghost")).keys == []

    assert service.registry.names() == [], "no namespace was created by reading"
    assert service.global_stats()["unknown_namespace_reads"] == 3


async def test_aclose_cancels_outstanding_refreshes(make_service, clock) -> None:
    loader = RecordingLoader(value="fresh", delay=5.0)
    service = make_service(loader_factory=lambda _namespace: loader, refresh_ahead_ratio=0.2)
    await service.set("ns", "k", "original", ttl_seconds=100)
    clock.advance(85)
    await service.get("ns", "k")

    await asyncio.wait_for(service.aclose(), timeout=1.0)

    assert service.global_stats()["refresh_ahead"]["pending"] == 0
