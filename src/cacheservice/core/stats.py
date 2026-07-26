"""Counters and rate tracking.

All counters live inside the namespace and are mutated only while that namespace's
lock is held, so they are exact rather than "eventually roughly right" — which is
what makes the statistics-accuracy tests assertable. The rate tracker is the one
piece that is intentionally approximate, and it says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cacheservice.core.clock import Clock


@dataclass(slots=True)
class EvictionCounters:
    """Evictions broken down by *why* the entry went away.

    ``ttl_expired`` and ``memory_pressure`` are the two the API contract requires;
    ``max_keys`` is tracked separately because "we hit the key-count cap" is an
    operationally different signal from "we ran out of bytes".
    """

    ttl_expired: int = 0
    memory_pressure: int = 0
    max_keys: int = 0

    def total(self) -> int:
        return self.ttl_expired + self.memory_pressure + self.max_keys

    def as_dict(self) -> dict[str, int]:
        return {
            "ttl_expired": self.ttl_expired,
            "memory_pressure": self.memory_pressure,
            "max_keys": self.max_keys,
        }


@dataclass(slots=True)
class ExpirationCounters:
    """How expired entries were discovered.

    Splitting these makes the TTL strategy observable: if ``lazy`` dominates, the
    janitor is falling behind; if ``active`` dominates, most expired keys are never
    read again and the background sweep is earning its keep.
    """

    lazy: int = 0
    active: int = 0

    def as_dict(self) -> dict[str, int]:
        return {"lazy": self.lazy, "active": self.active}


class RateTracker:
    """Operations-per-second over a sliding window of one-second buckets.

    A ring buffer of ``window`` counters, each tagged with the second it belongs to,
    so stale buckets are recognised and zeroed on write instead of needing a sweep.
    Memory is O(window) regardless of throughput.

    The in-flight second is excluded from the average: including a second that is
    only 10ms old would divide a tenth of a second's worth of operations by a full
    second and report a rate ~10x too low.
    """

    __slots__ = ("_clock", "_counts", "_epochs", "_origin", "_total", "_window")

    def __init__(self, clock: Clock, window_seconds: int = 60) -> None:
        if window_seconds < 1:
            raise ValueError("window_seconds must be >= 1")
        self._clock = clock
        self._window = window_seconds
        self._counts = [0] * window_seconds
        self._epochs = [-1] * window_seconds
        self._origin = int(clock.monotonic())
        self._total = 0

    def record(self, count: int = 1) -> None:
        second = int(self._clock.monotonic())
        slot = second % self._window
        if self._epochs[slot] != second:
            self._epochs[slot] = second
            self._counts[slot] = 0
        self._counts[slot] += count
        self._total += count

    @property
    def total(self) -> int:
        """Lifetime operation count."""
        return self._total

    def per_second(self) -> float:
        now = int(self._clock.monotonic())
        newest = now - 1  # last fully elapsed second
        if newest < self._origin:
            return 0.0
        oldest = max(self._origin, newest - self._window + 1)
        total = 0
        for epoch, count in zip(self._epochs, self._counts, strict=True):
            if oldest <= epoch <= newest:
                total += count
        span = newest - oldest + 1
        return total / span


@dataclass(slots=True)
class NamespaceCounters:
    """Everything a namespace counts. Read under the namespace lock."""

    hit_count: int = 0
    miss_count: int = 0
    stale_hit_count: int = 0
    set_count: int = 0
    delete_count: int = 0
    expired: ExpirationCounters = field(default_factory=ExpirationCounters)
    evictions: EvictionCounters = field(default_factory=EvictionCounters)
    rejected_too_large: int = 0
    refresh_ahead_signals: int = 0
    """Reads that landed inside the refresh-ahead window. Counts *opportunities*, not
    refreshes performed — several reads can signal before one refresh completes."""
    flushes: int = 0

    @property
    def hit_rate(self) -> float:
        """Hits / (hits + misses), 0.0 when nothing has been read yet.

        Stale hits count as hits: the client got a usable value from cache, which is
        what a hit rate is measuring.
        """
        lookups = self.hit_count + self.miss_count
        if lookups == 0:
            return 0.0
        return self.hit_count / lookups

    def as_dict(self) -> dict[str, Any]:
        return {
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": round(self.hit_rate, 6),
            "stale_hit_count": self.stale_hit_count,
            "set_count": self.set_count,
            "delete_count": self.delete_count,
            "expirations": self.expired.as_dict(),
            "evictions": self.evictions.as_dict(),
            "rejected_too_large": self.rejected_too_large,
            "refresh_ahead_signals": self.refresh_ahead_signals,
            "flushes": self.flushes,
        }
