"""Global memory manager.

Per-namespace limits alone are not enough: ten namespaces each capped at 64 MiB can
still put 640 MiB in a 512 MiB container. This is the second tier — an optional cap on
the sum, enforced by reclaiming from namespaces that are over-consuming.

Which namespace pays
--------------------
The biggest one, in chunks. Reasons:

* It is the consumer actually causing the pressure, so a small, well-behaved
  namespace is not wiped out by a noisy neighbour.
* Repeatedly picking the maximum converges towards equal usage without needing a
  quota model, so no configuration is required to get sane behaviour.

Rejected alternatives, both defensible with more information than this service has:
proportional reclaim from every namespace (fair, but spreads damage over caches that
were within their budget), and reclaiming from the namespace with the worst hit rate
(optimal for aggregate hit rate, but it starves a cold-but-critical cache and needs
per-namespace value weighting to not be arbitrary).

Locking
-------
Reclaim is serialised by ``_reclaim_lock`` so two writers cannot both decide to free
the same bytes and over-evict. That lock is always taken *before* any store lock and
never while one is held — the ordering rule that keeps this deadlock-free.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cacheservice.core.store import CacheStore

logger = logging.getLogger("cacheservice.memory")

MAX_RECLAIM_ROUNDS = 1_000
"""Backstop so an accounting bug degrades into a logged warning, not a hung request."""


@dataclass(slots=True)
class ReclaimReport:
    triggered: bool = False
    freed_bytes: int = 0
    evicted_keys: int = 0
    namespaces: list[str] = field(default_factory=list)


class MemoryManager:
    """Optional cap on total memory across all namespaces."""

    def __init__(
        self,
        limit_bytes: int | None,
        stores_provider: Callable[[], list[CacheStore]],
    ) -> None:
        self._limit = limit_bytes
        self._stores = stores_provider
        self._reclaim_lock = threading.Lock()
        self._reclaim_rounds = 0
        self._reclaimed_bytes = 0
        self._reclaimed_keys = 0

    @property
    def limit_bytes(self) -> int | None:
        return self._limit

    def total_bytes(self) -> int:
        """Sum of per-namespace usage.

        Reads each store's counter without taking its lock. An ``int`` attribute read
        is atomic in CPython, so each value is a real value the store held; the sum is
        a slightly smudged instant across namespaces. For a threshold check driving
        eviction that is the right trade — locking every namespace to add up integers
        would serialise the whole service on every write.
        """
        return sum(store.memory_bytes for store in self._stores())

    def over_limit_bytes(self) -> int:
        if self._limit is None:
            return 0
        return max(0, self.total_bytes() - self._limit)

    def enforce(self) -> ReclaimReport:
        """Reclaim until total usage is back inside the global cap."""
        report = ReclaimReport()
        if self._limit is None:
            return report
        if self.total_bytes() <= self._limit:
            return report

        with self._reclaim_lock:
            rounds = 0
            while (total := self.total_bytes()) > self._limit:
                rounds += 1
                if rounds > MAX_RECLAIM_ROUNDS:  # pragma: no cover - defensive
                    logger.error(
                        "global reclaim did not converge",
                        extra={"total_bytes": total, "limit_bytes": self._limit},
                    )
                    break
                stores = self._stores()
                if not stores:
                    break
                target = max(stores, key=lambda store: store.memory_bytes)
                if target.memory_bytes <= 0:
                    break
                # Chunked: freeing a tenth of the largest namespace at a time avoids
                # both a one-key-per-round crawl and evicting far more than needed.
                need = min(total - self._limit, max(1, target.memory_bytes // 10))
                keys, freed = target.evict_bytes(need)
                if freed <= 0:
                    break
                report.triggered = True
                report.freed_bytes += freed
                report.evicted_keys += len(keys)
                if target.name not in report.namespaces:
                    report.namespaces.append(target.name)

            self._reclaim_rounds += rounds if report.triggered else 0
            self._reclaimed_bytes += report.freed_bytes
            self._reclaimed_keys += report.evicted_keys

        if report.triggered:
            logger.info(
                "global memory reclaim",
                extra={
                    "freed_bytes": report.freed_bytes,
                    "evicted_keys": report.evicted_keys,
                    "namespaces": report.namespaces,
                },
            )
        return report

    def snapshot(self) -> dict[str, Any]:
        total = self.total_bytes()
        return {
            "total_memory_bytes": total,
            "global_memory_limit_bytes": self._limit,
            "global_memory_utilization": (round(total / self._limit, 6) if self._limit else None),
            "global_reclaim_rounds": self._reclaim_rounds,
            "global_reclaimed_bytes": self._reclaimed_bytes,
            "global_reclaimed_keys": self._reclaimed_keys,
        }
