"""Concurrent access.

The question these tests answer is not "does it crash" — CPython's GIL makes crashes
unlikely — it is "do the four internal structures still agree with each other". A `set`
is a dozen dict operations (find the old entry, subtract its size, pick victims, evict,
insert, add the new size). Without a lock, two writers can interleave inside that
sequence and leave the namespace over its memory limit with a byte counter that no longer
matches its contents. That is the eviction race, it is silent, and it is exactly what
``verify_integrity`` is written to detect.

Threads are used rather than asyncio tasks on purpose: the store is protected by
``threading`` locks because the janitor sweeps from a worker thread, so the tests exercise
the real concurrency model.
"""

from __future__ import annotations

import random
import threading
from concurrent.futures import ThreadPoolExecutor

from cacheservice.core.codec import JsonCodec
from cacheservice.core.registry import NamespaceRegistry
from tests.conftest import StoreFactory, build_settings

VALUE = "x" * 8
ENTRY = 11
THREADS = 8
OPS_PER_THREAD = 400


def _run_concurrently(worker, thread_count: int = THREADS) -> list:
    """Start every worker at the same instant to maximise contention."""
    barrier = threading.Barrier(thread_count)

    def wrapped(index: int):
        barrier.wait()
        return worker(index)

    with ThreadPoolExecutor(max_workers=thread_count) as pool:
        return list(pool.map(wrapped, range(thread_count)))


def test_mixed_concurrent_traffic_leaves_the_store_consistent(
    make_store: StoreFactory,
) -> None:
    """Sets, gets, deletes, overwrites and TTLs racing against active eviction."""
    store = make_store(max_memory_bytes=1_500, eviction_low_watermark_ratio=0.9)

    def worker(thread_index: int) -> None:
        rng = random.Random(thread_index)
        for _ in range(OPS_PER_THREAD):
            key = f"key{rng.randrange(80)}"
            action = rng.random()
            if action < 0.55:
                store.set(key, "v" * rng.randrange(1, 120), ttl_seconds=rng.choice([None, 60]))
            elif action < 0.85:
                store.get(key)
            elif action < 0.95:
                store.delete(key)
            else:
                store.keys("key1*", limit=10)

    _run_concurrently(worker)

    assert store.verify_integrity() == []
    assert store.memory_bytes <= 1_500


def test_the_memory_limit_holds_under_concurrent_writers(
    make_store: StoreFactory,
) -> None:
    """The concrete failure mode of a missing lock: a permanently over-budget namespace."""
    limit = 40 * ENTRY
    store = make_store(max_memory_bytes=limit, eviction_low_watermark_ratio=0.95)

    def worker(thread_index: int) -> None:
        for op in range(OPS_PER_THREAD):
            store.set(f"t{thread_index}-{op}", VALUE)

    _run_concurrently(worker)

    assert store.memory_bytes <= limit
    assert store.verify_integrity() == []
    assert store.stats_snapshot()["evictions"]["memory_pressure"] > 0


def test_concurrent_writes_to_the_same_key_leave_exactly_one_value(
    make_store: StoreFactory,
) -> None:
    """Last write wins, and the accounting charges for one entry — not eight."""
    store = make_store(max_memory_bytes=100_000)

    def worker(thread_index: int) -> None:
        for op in range(200):
            store.set("contended", f"thread-{thread_index}-op-{op}")

    _run_concurrently(worker)

    assert store.key_count == 1
    result = store.get("contended")
    assert result.found is True
    assert store.memory_bytes == len("contended") + len(f'"{result.value}"')
    assert store.verify_integrity() == []


def test_concurrent_readers_and_one_writer_never_see_a_torn_value(
    make_store: StoreFactory,
) -> None:
    """Reads must return a whole value, never a mix of two writes.

    Values are stored as immutable ``bytes`` and swapped in under the lock, so a reader
    either sees the old payload or the new one.
    """
    store = make_store(max_memory_bytes=100_000)
    store.set("k", {"generation": 0, "payload": "a" * 50})
    stop = threading.Event()
    observed: list[dict] = []
    lock = threading.Lock()

    def writer() -> None:
        generation = 1
        while not stop.is_set():
            store.set("k", {"generation": generation, "payload": chr(97 + generation % 26) * 50})
            generation += 1

    def reader() -> None:
        # A fixed read count, with the writer running until the readers are done, so the
        # overlap does not depend on which side happens to be faster.
        local: list[dict] = []
        for _ in range(2_000):
            result = store.get("k")
            if result.found:
                local.append(result.value)
        with lock:
            observed.extend(local)

    writer_thread = threading.Thread(target=writer)
    writer_thread.start()
    readers = [threading.Thread(target=reader) for _ in range(4)]
    for thread in readers:
        thread.start()
    for thread in readers:
        thread.join()
    stop.set()
    writer_thread.join()

    assert observed, "readers should have seen something"
    for value in observed:
        expected = chr(97 + value["generation"] % 26) * 50 if value["generation"] else "a" * 50
        assert value["payload"] == expected, "value and its generation must always match"


def test_concurrent_expiration_and_reads_agree_on_what_is_gone(
    make_store: StoreFactory, clock
) -> None:
    """Lazy and active expiration both delete; neither may double-count or double-free."""
    store = make_store(max_memory_bytes=100_000)
    for index in range(400):
        store.set(f"k{index}", VALUE, ttl_seconds=10)
    clock.advance(11)

    def worker(thread_index: int) -> None:
        if thread_index % 2 == 0:
            store.purge_expired()
        else:
            for index in range(400):
                store.get(f"k{index}")

    _run_concurrently(worker)

    stats = store.stats_snapshot()
    assert stats["keys"] == 0
    assert stats["memory_bytes"] == 0
    assert stats["evictions"]["ttl_expired"] == 400, "each key expires exactly once"
    assert store.verify_integrity() == []


def test_namespaces_stay_independent_under_concurrent_load(clock) -> None:
    """Per-namespace locks: contention in one namespace must not corrupt another."""
    registry = NamespaceRegistry(build_settings(), clock, JsonCodec())
    stores = [
        registry.create(f"ns{index}", max_memory_bytes=30 * ENTRY, eviction_policy=policy)
        for index, policy in enumerate(["lru", "lfu", "fifo", "ttl"])
    ]

    def worker(thread_index: int) -> None:
        store = stores[thread_index % len(stores)]
        rng = random.Random(thread_index)
        for op in range(OPS_PER_THREAD):
            store.set(f"k{op % 50}", VALUE, ttl_seconds=rng.choice([None, 30]))
            store.get(f"k{rng.randrange(50)}")

    _run_concurrently(worker)

    for store in stores:
        assert store.verify_integrity() == [], store.name
        assert store.memory_bytes <= 30 * ENTRY


def test_concurrent_namespace_creation_produces_one_namespace(clock) -> None:
    """The registry's check-and-insert is atomic, so a burst of first writes cannot
    produce two stores for one name — which would silently split the keyspace in half."""
    registry = NamespaceRegistry(build_settings(), clock, JsonCodec())

    def worker(_index: int):
        return registry.get_or_create("shared")

    stores = _run_concurrently(worker, thread_count=16)

    assert len({id(store) for store in stores}) == 1
    assert registry.names() == ["shared"]


def test_concurrent_policy_rebuild_does_not_lose_keys(make_store: StoreFactory) -> None:
    """Reconfiguration holds the namespace lock, so writes queue rather than vanish."""
    store = make_store(max_memory_bytes=100_000)
    for index in range(100):
        store.set(f"k{index}", VALUE)

    def worker(thread_index: int) -> None:
        if thread_index == 0:
            for policy in ("lfu", "fifo", "lru", "ttl", "random"):
                store.update_config(store.config.with_overrides(eviction_policy=policy))
        else:
            for op in range(200):
                store.set(f"w{thread_index}-{op}", VALUE)
                store.get(f"k{op % 100}")

    _run_concurrently(worker)

    assert store.verify_integrity() == []
    assert store.key_count > 0


def test_concurrent_flush_and_writes_stay_consistent(make_store: StoreFactory) -> None:
    store = make_store(max_memory_bytes=100_000)

    def worker(thread_index: int) -> None:
        for op in range(300):
            if thread_index == 0 and op % 50 == 0:
                store.flush()
            store.set(f"t{thread_index}-{op}", VALUE)

    _run_concurrently(worker)

    assert store.verify_integrity() == []
