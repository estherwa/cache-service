"""The unit of storage.

Design notes worth defending in review:

* **The value is stored serialized (``payload: bytes``).** Two reasons. (1) Memory
  accounting becomes exact and O(1) — ``len(payload)`` is the true payload cost,
  whereas ``sys.getsizeof`` on a decoded object is *shallow* and under-reports
  nested containers by orders of magnitude. (2) It removes an aliasing bug class:
  if we stored the decoded object, a client mutating the dict it just wrote (or the
  one it just read) would mutate cache contents behind the cache's back. Storing
  bytes means every read hands out a fresh object.
* **Two deadlines.** ``expires_at`` is when the entry stops being *fresh*;
  ``reclaim_at`` is when it may be physically dropped. They differ only when
  stale-while-revalidate is enabled, which is what lets refresh-ahead serve a stale
  value while a refresh runs.
* **``version``** is bumped on every write and is what makes lazy deletion in the
  expiry heap safe: a stale heap record can never delete a re-written entry.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Entry:
    """A single cached item. Only ever touched while the namespace lock is held."""

    key: str
    payload: bytes
    size_bytes: int
    version: int
    created_at: float
    created_at_wall: float
    last_access: float
    expires_at: float | None
    reclaim_at: float | None
    ttl_seconds: float | None
    hits: int = 0

    def is_fresh(self, now: float) -> bool:
        """True while the entry is within its TTL."""
        return self.expires_at is None or self.expires_at > now

    def is_reclaimable(self, now: float) -> bool:
        """True once the entry may be physically removed (TTL + grace window)."""
        return self.reclaim_at is not None and self.reclaim_at <= now

    def ttl_remaining(self, now: float) -> float | None:
        """Seconds of freshness left; ``None`` for entries that never expire.

        Clamped at 0 so a briefly-past-due entry never reports a negative TTL to
        clients.
        """
        if self.expires_at is None:
            return None
        return max(0.0, self.expires_at - now)

    def is_volatile(self) -> bool:
        return self.expires_at is not None
