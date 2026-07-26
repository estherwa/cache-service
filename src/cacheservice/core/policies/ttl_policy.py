"""TTL policy — evict whatever expires soonest (Redis calls this ``volatile-ttl``).

Useful when entries have meaningful, heterogeneous lifetimes: under memory pressure
the cheapest thing to drop is the item that was about to disappear anyway, because
dropping it costs the least remaining useful cache lifetime.

Data structure: a binary min-heap of ``(expires_at, seq, key)``.

* insert — O(log n)
* victim — O(1) amortised (peek, plus draining tombstones off the top)
* remove — O(1), lazily: arbitrary removal from a heap is O(n), so a removed key
  leaves its record behind and the record is discarded when it surfaces. ``seq`` is
  the validity token — a key re-inserted with a new TTL gets a new ``seq``, so the
  old record can never speak for the new entry.

Keys with no TTL cannot be ordered by expiry at all. Rather than pretending
(``expires_at = inf`` would make them all tie arbitrarily), they live in a separate
insertion-ordered index and are only considered once every volatile key is gone. That
matches ``volatile-ttl`` semantics: non-expiring keys are the last resort.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict
from typing import Any, ClassVar

from cacheservice.core.clock import Clock
from cacheservice.core.entry import Entry
from cacheservice.core.policies.base import EvictionPolicy, PolicyOptions, PolicyState


class TTLPolicy(EvictionPolicy):
    """Nearest-expiry-first, falling back to FIFO among non-expiring keys."""

    name: ClassVar[str] = "ttl"
    __slots__ = ("_heap", "_persistent", "_seq", "_tokens")

    def __init__(self, options: PolicyOptions, clock: Clock) -> None:
        super().__init__(options, clock)
        self._heap: list[tuple[float, int, str]] = []
        self._tokens: dict[str, int] = {}
        self._persistent: OrderedDict[str, None] = OrderedDict()
        self._seq = 0

    def insert(self, key: str, entry: Entry, prior: PolicyState | None = None) -> None:
        if entry.expires_at is None:
            self._persistent[key] = None
            return
        self._seq += 1
        self._tokens[key] = self._seq
        heapq.heappush(self._heap, (entry.expires_at, self._seq, key))

    def touch(self, key: str) -> None:
        """Reads do not change expiry, so they do not change this ordering."""
        return None

    def remove(self, key: str) -> PolicyState | None:
        if self._tokens.pop(key, None) is None:
            self._persistent.pop(key, None)
        return None

    def reindex_expiry(self, key: str, entry: Entry) -> None:
        """Re-file a key whose TTL changed; this policy's entire ordering depends on it."""
        if key not in self._tokens and key not in self._persistent:
            return
        self.remove(key)
        self.insert(key, entry)

    def _drop_tombstones(self) -> None:
        """Discard invalid records sitting on top of the heap."""
        while self._heap:
            _, seq, key = self._heap[0]
            if self._tokens.get(key) == seq:
                return
            heapq.heappop(self._heap)

    def victim(self) -> str | None:
        self._drop_tombstones()
        if self._heap:
            return self._heap[0][2]
        return next(iter(self._persistent), None)

    def clear(self) -> None:
        self._heap.clear()
        self._tokens.clear()
        self._persistent.clear()

    def __len__(self) -> int:
        return len(self._tokens) + len(self._persistent)

    def maintain(self, now: float) -> int:
        """Rebuild the heap when tombstones outweigh live records.

        Without this, a namespace that repeatedly overwrites the same volatile keys
        grows a heap that is mostly garbage. Rebuilding is O(n) with ``heapify``,
        triggered only past a 2x ratio, so the amortised cost is negligible.
        """
        live = len(self._tokens)
        if len(self._heap) <= max(64, live * 2):
            return 0
        before = len(self._heap)
        kept = [rec for rec in self._heap if self._tokens.get(rec[2]) == rec[1]]
        heapq.heapify(kept)
        self._heap = kept
        return before - len(kept)

    def eviction_order(self) -> list[str]:
        volatile = sorted(
            (expires_at, key) for expires_at, seq, key in self._heap if self._tokens.get(key) == seq
        )
        return [key for _, key in volatile] + list(self._persistent)

    def snapshot(self) -> dict[str, Any]:
        return {
            "policy": self.name,
            "tracked_keys": len(self),
            "volatile_keys": len(self._tokens),
            "persistent_keys": len(self._persistent),
            "heap_records": len(self._heap),
        }
