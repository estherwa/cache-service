"""LFU with frequency buckets and periodic aging.

Data structure
--------------
Naive LFU stores a counter per key and scans for the minimum at eviction time: O(1)
increment but O(n) eviction. A min-heap keyed by frequency gets O(log n) eviction but
O(log n) increments *and* needs sift-up/down on every read, which makes reads write to
the index — the worst possible property for a cache. Neither is good enough.

This is the bucketed design (the one behind LeetCode 460, and structurally what
Redis' LFU approximates):

* ``_freq``    — ``key -> frequency``
* ``_buckets`` — ``frequency -> OrderedDict[key]``, insertion-ordered
* ``_min_freq`` — a pointer to the smallest non-empty bucket

Increment: unlink from bucket *f*, link into bucket *f+1*; if bucket *f* emptied and
it was the minimum, the new minimum is provably *f+1*. Eviction: take the first key
of ``_buckets[_min_freq]``. Every operation is O(1).

Ties inside a bucket are broken by recency because each bucket is an ``OrderedDict``.
That matters more than it looks: without it, LFU's behaviour among the (very common)
mass of frequency-1 keys is arbitrary.

Aging (time decay)
------------------
Plain LFU has no forgetting: a key that was hammered during a batch job at 03:00
outranks everything for the rest of the day, and eventually nothing new can ever be
admitted — classic cache pollution. So counters are periodically halved.

Why halving actively, and not lazily on access: lazy decay only ever decays keys that
are *accessed*, and eviction candidates are precisely the keys nobody accesses. Their
stale, inflated counters would keep them in high buckets forever — the decay would
protect exactly the entries it is supposed to demote. It looks like a cheap
optimisation and it inverts the policy. So the janitor rebuilds all buckets every
``lfu_decay_interval_seconds``: O(n) per round, amortised to a fraction of a
comparison per operation, and it preserves relative order.

The alternative is Redis' 8-bit logarithmic counter with a per-object decay
timestamp: O(1) and constant memory, at the cost of being probabilistic and much
harder to reason about or test. Trade-off recorded in DECISIONS.md.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, ClassVar

from cacheservice.core.clock import Clock
from cacheservice.core.entry import Entry
from cacheservice.core.policies.base import EvictionPolicy, PolicyOptions, PolicyState


class LFUPolicy(EvictionPolicy):
    """Least Frequently Used, O(1) everywhere, with periodic counter halving."""

    name: ClassVar[str] = "lfu"
    __slots__ = ("_buckets", "_decay_rounds", "_freq", "_last_decay", "_min_freq")

    def __init__(self, options: PolicyOptions, clock: Clock) -> None:
        super().__init__(options, clock)
        self._freq: dict[str, int] = {}
        self._buckets: dict[int, OrderedDict[str, None]] = {}
        self._min_freq = 0
        self._last_decay = clock.monotonic()
        self._decay_rounds = 0

    # ----------------------------------------------------------------- internals

    def _attach(self, key: str, freq: int) -> None:
        bucket = self._buckets.get(freq)
        if bucket is None:
            bucket = self._buckets[freq] = OrderedDict()
        bucket[key] = None
        self._freq[key] = freq

    def _detach(self, key: str) -> int:
        freq = self._freq.pop(key)
        bucket = self._buckets[freq]
        del bucket[key]
        if not bucket:
            del self._buckets[freq]
        return freq

    # -------------------------------------------------------------------- hooks

    def insert(self, key: str, entry: Entry, prior: PolicyState | None = None) -> None:
        """Register a key.

        ``prior`` is the frequency carried over from an overwrite. It is incremented
        rather than reset, because a write is an access — resetting it would let a
        write-heavy client repeatedly launder a hot key back down to the eviction
        front.

        New keys start at ``lfu_initial_freq`` (default 1). Redis starts its counter
        at 5 to stop brand-new entries from being evicted before they have had any
        chance to prove themselves; that is exposed as a knob rather than baked in,
        since the right value depends on the workload's admission rate.
        """
        if prior is None:
            freq = max(1, self._options.lfu_initial_freq)
        else:
            freq = min(int(prior) + 1, self._options.lfu_max_freq)
        self._attach(key, freq)
        if len(self._freq) == 1 or freq < self._min_freq:
            self._min_freq = freq

    def touch(self, key: str) -> None:
        freq = self._freq.get(key)
        if freq is None:
            return
        if freq >= self._options.lfu_max_freq:
            # Counter saturated. Still refresh position inside the bucket so
            # tie-breaking among saturated keys stays recency-based.
            self._buckets[freq].move_to_end(key)
            return
        self._detach(key)
        self._attach(key, freq + 1)
        if self._min_freq == freq and freq not in self._buckets:
            # The minimum bucket just emptied; the key we moved created f+1, so f+1
            # is provably the smallest non-empty bucket.
            self._min_freq = freq + 1

    def remove(self, key: str) -> PolicyState | None:
        freq = self._freq.get(key)
        if freq is None:
            return None
        self._detach(key)
        if self._min_freq == freq and freq not in self._buckets:
            # Removal (unlike increment) gives no guarantee about the next minimum:
            # buckets are sparse, so scan. O(number of distinct frequencies), which
            # is bounded by the counter range and tiny in practice — and this only
            # runs when the minimum bucket's last member leaves.
            self._min_freq = min(self._buckets) if self._buckets else 0
        return freq

    def victim(self) -> str | None:
        if not self._freq:
            return None
        bucket = self._buckets.get(self._min_freq)
        if bucket is None:  # pragma: no cover - defensive against pointer drift
            self._min_freq = min(self._buckets)
            bucket = self._buckets[self._min_freq]
        return next(iter(bucket))

    def clear(self) -> None:
        self._freq.clear()
        self._buckets.clear()
        self._min_freq = 0

    def __len__(self) -> int:
        return len(self._freq)

    # -------------------------------------------------------------------- aging

    def maintain(self, now: float) -> int:
        interval = self._options.lfu_decay_interval_seconds
        if interval <= 0:
            return 0
        if now - self._last_decay < interval:
            return 0
        return self.decay(now)

    def decay(self, now: float) -> int:
        """Halve every counter and rebuild the buckets. Returns keys affected.

        Buckets are walked in ascending frequency so that when two source buckets
        collapse into one (``f`` and ``f+1`` both map to ``f//2``), the colder keys
        land first and stay closer to the eviction front. Relative order is therefore
        preserved, not scrambled.

        The floor of 1 keeps a resident key's counter meaningful: a decayed key sits
        in the same bucket as a freshly inserted one, and the recency tie-break
        inside the bucket correctly evicts the old cold key first.
        """
        self._last_decay = now
        self._decay_rounds += 1
        if not self._freq:
            return 0
        new_buckets: dict[int, OrderedDict[str, None]] = {}
        new_freq: dict[str, int] = {}
        for freq in sorted(self._buckets):
            decayed = max(1, freq // 2)
            target = new_buckets.get(decayed)
            if target is None:
                target = new_buckets[decayed] = OrderedDict()
            for key in self._buckets[freq]:
                target[key] = None
                new_freq[key] = decayed
        self._buckets = new_buckets
        self._freq = new_freq
        self._min_freq = min(new_buckets)
        return len(new_freq)

    # ------------------------------------------------------------ introspection

    def frequency(self, key: str) -> int | None:
        return self._freq.get(key)

    def eviction_order(self) -> list[str]:
        order: list[str] = []
        for freq in sorted(self._buckets):
            order.extend(self._buckets[freq])
        return order

    def snapshot(self) -> dict[str, Any]:
        return {
            "policy": self.name,
            "tracked_keys": len(self._freq),
            "min_freq": self._min_freq,
            "buckets": {str(f): len(b) for f, b in sorted(self._buckets.items())},
            "decay_rounds": self._decay_rounds,
            "decay_interval_seconds": self._options.lfu_decay_interval_seconds,
        }
