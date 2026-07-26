"""Expiry index: a min-heap of reclaim deadlines.

Why a heap and not Redis-style random sampling
----------------------------------------------
Redis expires keys actively by sampling 20 random volatile keys, deleting the
expired ones, and repeating while >25% of the sample was expired. That is O(1)
memory and adaptively cheap, but it is *probabilistic*: expired keys can linger
arbitrarily long, and the tail is worst exactly when it matters (a large keyspace
with few expiries still holds memory hostage).

This index instead keeps one ``(reclaim_at, version, key)`` record per volatile key
in a binary min-heap. That buys:

* **Precision** — the janitor pops exactly the keys that are due, and nothing else.
  Cost per sweep is O(k log n) in the number of *actually expired* keys, not in the
  size of the keyspace. A namespace with a million live keys and three due expiries
  does three pops.
* **A cheap "is anything due?" check** — ``next_deadline()`` is a single array read,
  so hot paths can ask the question for free.

The price is one heap record per volatile key (accounted for in the per-entry
overhead constant) and O(log n) on write. For a cache that is the right trade: sets
are already O(1)-amortised dict work, and bounded memory is worth more than shaving
a logarithm.

Lazy deletion
-------------
Removing an arbitrary key from a binary heap is O(n), so deletes/overwrites do *not*
touch the heap. Records are validated when popped: the caller checks that the live
entry still exists and still carries the same ``version``. A record that fails
validation is a tombstone and is simply dropped. ``compact`` rebuilds the heap when
tombstones outnumber live records, which bounds the wasted memory.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterator


class ExpiryIndex:
    """Min-heap over reclaim deadlines with lazy deletion."""

    __slots__ = ("_heap",)

    def __init__(self) -> None:
        # (reclaim_at, entry_version, key)
        self._heap: list[tuple[float, int, str]] = []

    def __len__(self) -> int:
        """Number of heap records, including tombstones."""
        return len(self._heap)

    def add(self, key: str, reclaim_at: float, version: int) -> None:
        heapq.heappush(self._heap, (reclaim_at, version, key))

    def next_deadline(self) -> float | None:
        """Earliest deadline still in the heap, or ``None`` if empty.

        May belong to a tombstone, so this is a lower bound on the next real
        expiry — which is exactly what a "should I bother sweeping?" check needs.
        """
        return self._heap[0][0] if self._heap else None

    def has_due(self, now: float) -> bool:
        return bool(self._heap) and self._heap[0][0] <= now

    def pop_due(self, now: float, budget: int | None = None) -> Iterator[tuple[str, int]]:
        """Yield ``(key, version)`` for every record whose deadline has passed.

        Records are removed from the heap as they are yielded, so a caller that
        abandons the iterator early loses the remaining popped record. The generator
        is therefore always drained by the store. ``budget`` bounds how much work a
        single sweep does, which is what keeps the namespace lock hold time short on
        a mass-expiry event.
        """
        popped = 0
        while self._heap and self._heap[0][0] <= now:
            if budget is not None and popped >= budget:
                return
            reclaim_at, version, key = heapq.heappop(self._heap)
            popped += 1
            yield key, version

    def clear(self) -> None:
        self._heap.clear()

    def tombstone_ratio(self, live_volatile_keys: int) -> float:
        """Fraction of heap records that are known to be garbage."""
        if not self._heap:
            return 0.0
        garbage = max(0, len(self._heap) - live_volatile_keys)
        return garbage / len(self._heap)

    def compact(self, is_live: Callable[[str, int], bool]) -> int:
        """Drop tombstones and re-heapify. Returns the number of records removed.

        O(n): one pass to filter plus ``heapify``, which is cheaper than n pops.
        Called by the janitor only when the tombstone ratio justifies it, so the
        amortised cost per write stays negligible.
        """
        before = len(self._heap)
        kept = [rec for rec in self._heap if is_live(rec[2], rec[1])]
        heapq.heapify(kept)
        self._heap = kept
        return before - len(kept)
