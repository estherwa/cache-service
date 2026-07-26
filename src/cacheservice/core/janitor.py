"""Background maintenance — active expiration, LFU aging, index compaction.

Why a background sweep at all
=============================
Lazy expiration (checking on access) is necessary but not sufficient, and the gap is
exactly the question "what about keys that are never accessed again?".

Consider a session cache: a million sessions written with a 30-minute TTL, and the
users never come back. With lazy expiration only, those million entries stay resident
forever — nothing ever reads them, so nothing ever notices they are dead. Memory stays
pinned, and the next legitimate write has to *evict live entries* to make room for
itself, because the cache is full of corpses. The hit rate collapses for a reason that
looks nothing like its cause.

So the strategy is hybrid, and each half covers the other's blind spot:

* **Lazy** (in ``CacheStore``) — guarantees *correctness*: an expired value is never
  served, with zero delay and zero background work.
* **Active** (here) — guarantees *bounded memory*: dead entries are reclaimed whether
  or not anyone asks for them.

Because the store keeps a min-heap of reclaim deadlines, a pass costs O(k log n) in the
number of keys actually due — an idle namespace costs one comparison per pass, not a
scan.

Why a worker thread
===================
``run_once`` is synchronous CPU work that takes the namespace locks. Running it
directly on the event loop would stall every in-flight request for the duration of the
sweep, and a mass-expiry event would show up as a latency spike on unrelated requests.
``asyncio.to_thread`` moves it off the loop; the store's locks are ``threading`` locks
precisely so this is safe. The GIL still shares CPU, but the loop stays responsive
between bytecode slices instead of being blocked for the whole sweep.

Per-namespace budgets bound how much one pass does, so a burst of ten million
expirations is spread over several passes rather than held under one lock.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from cacheservice.config import Settings
from cacheservice.core.clock import Clock
from cacheservice.core.memory import MemoryManager
from cacheservice.core.registry import NamespaceRegistry

logger = logging.getLogger("cacheservice.janitor")

UNHEALTHY_MISSED_PASSES = 5
"""Passes that may be missed before readiness starts failing."""


@dataclass(slots=True)
class JanitorPass:
    """What one maintenance pass accomplished."""

    namespaces: int = 0
    expired: int = 0
    aged: int = 0
    compacted: int = 0
    reclaimed_bytes: int = 0
    duration_ms: float = 0.0
    details: list[str] = field(default_factory=list)

    def did_work(self) -> bool:
        return bool(self.expired or self.aged or self.compacted or self.reclaimed_bytes)


class Janitor:
    """Periodic maintenance loop over every namespace."""

    def __init__(
        self,
        registry: NamespaceRegistry,
        memory: MemoryManager,
        settings: Settings,
        clock: Clock,
    ) -> None:
        self._registry = registry
        self._memory = memory
        self._settings = settings
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        self._passes = 0
        self._errors = 0
        self._last_pass: JanitorPass | None = None
        # Wall-time bookkeeping uses perf_counter, not the injectable clock: this
        # measures how long real work took and how long ago it ran, which must stay
        # true even when tests freeze the cache's notion of time.
        self._last_run_perf: float | None = None
        self._started_perf: float | None = None

    # ----------------------------------------------------------------- lifecycle

    @property
    def enabled(self) -> bool:
        return self._settings.janitor_enabled

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if not self.enabled:
            logger.warning("janitor disabled; expired keys are only reclaimed on access")
            return
        if self.running:  # pragma: no cover - defensive
            return
        self._started_perf = time.perf_counter()
        self._task = asyncio.create_task(self._loop(), name="cache-janitor")
        logger.info(
            "janitor started", extra={"interval_seconds": self._settings.janitor_interval_seconds}
        )

    async def stop(self) -> None:
        task = self._task
        self._task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        logger.info("janitor stopped", extra={"passes": self._passes, "errors": self._errors})

    async def _loop(self) -> None:
        interval = self._settings.janitor_interval_seconds
        try:
            while True:
                await asyncio.sleep(interval)
                try:
                    report = await asyncio.to_thread(self.run_once)
                except Exception:  # noqa: BLE001 - the loop must survive one bad pass
                    self._errors += 1
                    logger.exception("janitor pass failed")
                    continue
                if report.did_work():
                    logger.debug(
                        "janitor pass",
                        extra={
                            "expired": report.expired,
                            "aged": report.aged,
                            "compacted": report.compacted,
                            "reclaimed_bytes": report.reclaimed_bytes,
                            "duration_ms": round(report.duration_ms, 3),
                        },
                    )
        except asyncio.CancelledError:
            raise

    # ---------------------------------------------------------------------- work

    def run_once(self) -> JanitorPass:
        """Run one full maintenance pass. Synchronous and directly testable."""
        started = time.perf_counter()
        report = JanitorPass()
        budget = self._settings.janitor_expiry_budget
        for store in self._registry.list():
            report.namespaces += 1
            outcome = store.maintain(budget)
            report.expired += outcome.expired
            report.aged += outcome.aged
            report.compacted += outcome.compacted
            if outcome.did_work():
                report.details.append(store.name)

        # Global reclaim last: per-namespace expiration may already have freed enough,
        # so evicting live entries before expiring dead ones would be wasteful.
        reclaim = self._memory.enforce()
        report.reclaimed_bytes = reclaim.freed_bytes

        report.duration_ms = (time.perf_counter() - started) * 1000
        self._passes += 1
        self._last_pass = report
        self._last_run_perf = time.perf_counter()
        return report

    # -------------------------------------------------------------------- health

    def is_healthy(self) -> bool:
        """Readiness signal.

        A disabled janitor is healthy — it is a deliberate configuration, and lazy
        expiration still keeps answers correct. An *enabled* janitor that stopped
        running is not: memory is no longer bounded, so the instance should be pulled
        out of the load balancer before it OOMs.
        """
        if not self.enabled:
            return True
        if not self.running:
            return False
        deadline = self._settings.janitor_interval_seconds * UNHEALTHY_MISSED_PASSES
        reference = self._last_run_perf or self._started_perf
        if reference is None:  # pragma: no cover - set by start()
            return False
        return (time.perf_counter() - reference) < max(deadline, 1.0)

    def health(self) -> dict[str, Any]:
        last = self._last_pass
        return {
            "enabled": self.enabled,
            "running": self.running,
            "healthy": self.is_healthy(),
            "passes": self._passes,
            "errors": self._errors,
            "interval_seconds": self._settings.janitor_interval_seconds,
            "seconds_since_last_pass": (
                round(time.perf_counter() - self._last_run_perf, 3)
                if self._last_run_perf is not None
                else None
            ),
            "last_pass": (
                None
                if last is None
                else {
                    "namespaces": last.namespaces,
                    "expired": last.expired,
                    "aged": last.aged,
                    "compacted": last.compacted,
                    "reclaimed_bytes": last.reclaimed_bytes,
                    "duration_ms": round(last.duration_ms, 3),
                }
            ),
        }
