"""``CacheService`` — the facade the API talks to.

It adds the three things a bare store cannot do on its own:

* **Namespace resolution** with the right create/no-create semantics per operation.
* **Global memory enforcement** after every write.
* **The cache patterns**: cache-aside (get-or-set) and refresh-ahead, both guarded by
  single-flight.

Why the methods are ``async`` even though the cache is synchronous
-----------------------------------------------------------------
Cache operations are pure in-memory CPU work measured in microseconds. They are *not*
dispatched to a thread pool: ``run_in_executor`` would add a context switch and a
future allocation costing more than the operation itself, and the GIL means it would
buy no parallelism. So the critical sections run directly on the event loop and are
short enough (bounded by design: budgeted purges, batched eviction, capped key scans)
that they do not measurably delay other requests.

The ``async`` signature exists because these methods sometimes need the running loop —
to schedule a background refresh, or to await an origin loader. Making the whole
surface async keeps that from leaking into the call sites as a special case.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import Any

from cacheservice.config import Settings
from cacheservice.core.clock import Clock
from cacheservice.core.memory import MemoryManager
from cacheservice.core.namespace import validate_pattern
from cacheservice.core.registry import NamespaceRegistry
from cacheservice.core.singleflight import SingleFlight
from cacheservice.core.store import GetOutcome, KeysPage, SetOutcome, TtlOutcome
from cacheservice.errors import LoaderNotConfiguredError

logger = logging.getLogger("cacheservice.service")

Loader = Callable[[str, str], Awaitable[Any]]
"""``(namespace, key) -> value``. Raises to signal an unavailable origin."""

LoaderFactory = Callable[[str], Loader | None]
"""Resolves a namespace to its loader, or ``None`` if it has no origin configured."""


def _flight_key(namespace: str, key: str) -> str:
    # NUL cannot appear in a validated key, so this separator cannot be forged into a
    # collision between ("a", "b:c") and ("a:b", "c").
    return f"{namespace}\x00{key}"


class CacheService:
    """Namespace-aware cache operations plus the cache-aside patterns."""

    def __init__(
        self,
        registry: NamespaceRegistry,
        memory: MemoryManager,
        settings: Settings,
        clock: Clock,
        loader_factory: LoaderFactory | None = None,
    ) -> None:
        self._registry = registry
        self._memory = memory
        self._settings = settings
        self._clock = clock
        self._loader_factory = loader_factory
        self._flight = SingleFlight()
        # Strong references to background refresh tasks. asyncio only holds weak
        # references to tasks, so a fire-and-forget task can be garbage collected
        # mid-await and silently vanish; keeping the set alive is not optional.
        self._background: set[asyncio.Task[None]] = set()
        self._refreshes_started = 0
        self._refreshes_succeeded = 0
        self._refreshes_failed = 0
        self._unknown_namespace_reads = 0

    # ------------------------------------------------------------------- registry

    @property
    def registry(self) -> NamespaceRegistry:
        return self._registry

    @property
    def memory(self) -> MemoryManager:
        return self._memory

    # ---------------------------------------------------------------------- writes

    async def set(
        self, namespace: str, key: str, value: Any, ttl_seconds: float | None = None
    ) -> SetOutcome:
        store = self._registry.get_or_create(namespace)
        outcome = store.set(key, value, ttl_seconds)
        self._memory.enforce()
        return outcome

    async def mset(
        self, namespace: str, items: Sequence[tuple[str, Any, float | None]]
    ) -> dict[str, SetOutcome]:
        store = self._registry.get_or_create(namespace)
        outcomes = store.mset(items)
        self._memory.enforce()
        return outcomes

    async def delete(self, namespace: str, key: str) -> bool:
        store = self._registry.find(namespace)
        return False if store is None else store.delete(key)

    async def mdelete(self, namespace: str, keys: Iterable[str]) -> dict[str, bool]:
        store = self._registry.find(namespace)
        if store is None:
            return dict.fromkeys(keys, False)
        return store.mdelete(keys)

    async def expire(self, namespace: str, key: str, ttl_seconds: float | None) -> bool:
        store = self._registry.find(namespace)
        return False if store is None else store.expire(key, ttl_seconds)

    async def flush(self, namespace: str) -> int:
        return self._registry.get(namespace).flush()

    # ----------------------------------------------------------------------- reads

    async def get(self, namespace: str, key: str) -> GetOutcome:
        store = self._registry.find(namespace)
        if store is None:
            self._unknown_namespace_reads += 1
            return GetOutcome(found=False)
        outcome = store.get(key)
        if outcome.found and outcome.refresh_ahead:
            self._schedule_refresh(namespace, key, ttl_seconds=outcome.ttl_seconds)
        return outcome

    async def mget(self, namespace: str, keys: Iterable[str]) -> dict[str, GetOutcome]:
        store = self._registry.find(namespace)
        requested = list(dict.fromkeys(keys))
        if store is None:
            self._unknown_namespace_reads += len(requested)
            return {key: GetOutcome(found=False) for key in requested}
        outcomes = store.mget(requested)
        for key, outcome in outcomes.items():
            if outcome.found and outcome.refresh_ahead:
                self._schedule_refresh(namespace, key, ttl_seconds=outcome.ttl_seconds)
        return outcomes

    async def exists(self, namespace: str, key: str) -> bool:
        store = self._registry.find(namespace)
        return False if store is None else store.exists(key)

    async def ttl(self, namespace: str, key: str) -> TtlOutcome:
        store = self._registry.find(namespace)
        return TtlOutcome(found=False) if store is None else store.ttl(key)

    async def keys(
        self, namespace: str, pattern: str = "*", cursor: int = 0, limit: int | None = None
    ) -> KeysPage:
        # Validated before the namespace lookup: a hostile pattern must be rejected even
        # when the namespace does not exist, or the guard is trivially bypassed by
        # pointing the request at a name that was never created.
        validate_pattern(pattern)
        store = self._registry.find(namespace)
        if store is None:
            return KeysPage(keys=[], cursor=0, complete=True, scanned=0, total_keys=0)
        return store.keys(pattern, cursor, limit)

    # -------------------------------------------------------------- cache patterns

    async def get_or_set(
        self, namespace: str, key: str, value: Any, ttl_seconds: float | None = None
    ) -> tuple[GetOutcome, bool]:
        """Cache-aside where the caller supplies the fallback value."""
        store = self._registry.get_or_create(namespace)
        outcome, computed = store.get_or_set(key, value, ttl_seconds)
        if computed:
            self._memory.enforce()
        elif outcome.refresh_ahead:
            self._schedule_refresh(namespace, key, ttl_seconds=outcome.ttl_seconds)
        return outcome, computed

    async def get_or_load(
        self,
        namespace: str,
        key: str,
        loader: Loader | None = None,
        ttl_seconds: float | None = None,
    ) -> tuple[GetOutcome, bool]:
        """Cache-aside where a *loader* produces the value on a miss.

        Stampede-safe: the load and the subsequent write both happen inside one
        single-flight execution, so N concurrent misses on the same key produce one
        origin call and one write, and all N callers get that value.

        A *stale* hit (past TTL but inside the stale-while-revalidate window) returns
        immediately with the stale value and refreshes in the background. Blocking the
        caller on a refresh it does not need is the thing stale-while-revalidate
        exists to avoid.
        """
        store = self._registry.get_or_create(namespace)
        resolved = loader or self._loader_for(namespace)
        outcome = store.get(key)
        if outcome.found:
            if outcome.refresh_ahead and resolved is not None:
                self._schedule_refresh(
                    namespace, key, resolved, ttl_seconds=outcome.ttl_seconds
                )
            return outcome, False

        if resolved is None:
            raise LoaderNotConfiguredError(namespace)

        async def load_and_store() -> GetOutcome:
            value = await resolved(namespace, key)
            written = store.set(key, value, ttl_seconds)
            self._memory.enforce()
            return GetOutcome(
                found=True,
                value=value,
                ttl_remaining=written.ttl_seconds,
                expires_at=written.expires_at,
                expires_at_iso=written.expires_at_iso,
                ttl_seconds=written.ttl_seconds,
                size_bytes=written.size_bytes,
            )

        loaded = await self._flight.run(_flight_key(namespace, key), load_and_store)
        return loaded, True

    # ------------------------------------------------------------- refresh-ahead

    def _loader_for(self, namespace: str) -> Loader | None:
        if self._loader_factory is None:
            return None
        return self._loader_factory(namespace)

    def _schedule_refresh(
        self,
        namespace: str,
        key: str,
        loader: Loader | None = None,
        ttl_seconds: float | None = None,
    ) -> bool:
        """Kick off a background refresh for a key nearing (or past) expiry.

        Returns whether a refresh was actually started. Three guards, all necessary:
        no loader means nothing to refresh against; an in-flight refresh for the same
        key must not be duplicated (otherwise a hot key under refresh-ahead becomes
        its own stampede); and no running loop means we are being called from
        synchronous code, where scheduling is impossible.
        """
        loader = loader or self._loader_for(namespace)
        if loader is None:
            return False
        flight_key = _flight_key(namespace, key)
        if self._flight.in_flight(flight_key):
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # pragma: no cover - only when driven synchronously
            return False

        task = loop.create_task(self._refresh(namespace, key, loader, flight_key, ttl_seconds))
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        self._refreshes_started += 1
        return True

    async def _refresh(
        self,
        namespace: str,
        key: str,
        loader: Loader,
        flight_key: str,
        ttl_seconds: float | None,
    ) -> None:
        """Refresh one key out of band.

        The refreshed value is written with the TTL the entry originally carried. Writing
        it with the namespace default instead would silently change the entry's lifetime
        — and if the namespace has no default TTL, a refresh would quietly turn an
        expiring key into a permanent one, so the key would stop being refreshed at all.

        Failures are swallowed after logging on purpose: this runs detached from any
        request, and the entry it would have replaced is still there and still being
        served. A failed refresh must degrade into "the value expires normally", never
        into an unhandled task exception or a deleted entry.
        """

        async def work() -> None:
            value = await loader(namespace, key)
            store = self._registry.find(namespace)
            if store is None:  # namespace deleted while the refresh was in flight
                return
            store.set(key, value, ttl_seconds)
            self._memory.enforce()

        try:
            await self._flight.run(flight_key, work)
            self._refreshes_succeeded += 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - detached task must not propagate
            self._refreshes_failed += 1
            logger.warning(
                "refresh-ahead failed",
                extra={"namespace": namespace, "cache_key": key, "error": str(exc)},
            )

    async def wait_for_background(self) -> None:
        """Let outstanding background refreshes finish.

        Exists so tests can assert on the *result* of a refresh rather than sleeping and
        hoping, and so an operator-triggered drain can complete in-flight work instead of
        cancelling it.
        """
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    async def aclose(self) -> None:
        """Cancel outstanding background refreshes on shutdown."""
        tasks = list(self._background)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._background.clear()

    # ----------------------------------------------------------------------- stats

    def namespace_stats(self, namespace: str) -> dict[str, Any]:
        return self._registry.get(namespace).stats_snapshot()

    def global_stats(self) -> dict[str, Any]:
        stores = self._registry.list()
        per_namespace = [store.stats_snapshot() for store in stores]
        totals = {
            "namespaces": len(stores),
            "keys": sum(item["keys"] for item in per_namespace),
            "hit_count": sum(item["hit_count"] for item in per_namespace),
            "miss_count": sum(item["miss_count"] for item in per_namespace),
            "set_count": sum(item["set_count"] for item in per_namespace),
            "delete_count": sum(item["delete_count"] for item in per_namespace),
            "ops_per_second": round(sum(item["ops_per_second"] for item in per_namespace), 3),
            "evictions": {
                reason: sum(item["evictions"][reason] for item in per_namespace)
                for reason in ("ttl_expired", "memory_pressure", "max_keys")
            },
        }
        lookups = totals["hit_count"] + totals["miss_count"]
        totals["hit_rate"] = round(totals["hit_count"] / lookups, 6) if lookups else 0.0
        return {
            **totals,
            **self._memory.snapshot(),
            "refresh_ahead": {
                "started": self._refreshes_started,
                "succeeded": self._refreshes_succeeded,
                "failed": self._refreshes_failed,
                "pending": len(self._background),
            },
            "single_flight": self._flight.snapshot(),
            "unknown_namespace_reads": self._unknown_namespace_reads,
            "namespaces_detail": per_namespace,
        }
