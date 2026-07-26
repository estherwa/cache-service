"""Eviction policy contract.

A policy is *only* an ordering index. It never owns entries, never deletes anything,
and never looks at values. The store owns the data and asks the policy one question:
"if I have to drop something, which key goes first?". Keeping the responsibility that
narrow is what makes it possible to swap LRU for LFU at runtime and to unit-test
eviction order without a cache, a clock or an HTTP layer.

Lifecycle hooks
---------------
``insert``  — key became resident (new write, or a re-write after ``remove``)
``touch``   — key was read and hit
``remove``  — key is gone (deleted, evicted, expired, or being overwritten)
``victim``  — peek the next eviction candidate; must not change relative ordering
              (discarding internal tombstones is fine)

Overwrites are modelled as ``remove`` followed by ``insert``. That is what keeps
eviction correct: while the store is making room for a write, the key being written
is not in the index, so it can never be chosen as its own victim. The ``prior``
value returned by ``remove`` and handed back to ``insert`` lets a policy carry state
across that boundary — LFU uses it to preserve (and increment) the frequency counter
so a rewrite does not reset a hot key's history.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

from cacheservice.core.clock import Clock
from cacheservice.core.entry import Entry

PolicyState = Any
"""Opaque, policy-private state carried across an overwrite."""


@dataclass(frozen=True, slots=True)
class PolicyOptions:
    """Tunables shared by the policy implementations."""

    lfu_initial_freq: int = 1
    lfu_max_freq: int = 65_535
    lfu_decay_interval_seconds: float = 60.0
    random_seed: int | None = None


class EvictionPolicy(ABC):
    """Ordering index over resident keys."""

    name: ClassVar[str] = "abstract"
    __slots__ = ("_clock", "_options")

    def __init__(self, options: PolicyOptions, clock: Clock) -> None:
        self._options = options
        self._clock = clock

    @abstractmethod
    def insert(self, key: str, entry: Entry, prior: PolicyState | None = None) -> None:
        """Register a newly resident key."""

    @abstractmethod
    def touch(self, key: str) -> None:
        """Record a read hit on a resident key."""

    @abstractmethod
    def remove(self, key: str) -> PolicyState | None:
        """Deregister a key, returning state to carry into a re-``insert``."""

    @abstractmethod
    def victim(self) -> str | None:
        """Next key to evict, or ``None`` if the index is empty. Non-mutating."""

    @abstractmethod
    def clear(self) -> None:
        """Drop all ordering state."""

    @abstractmethod
    def __len__(self) -> int: ...

    def maintain(self, now: float) -> int:
        """Periodic upkeep driven by the janitor. Returns items touched."""
        return 0

    def reindex_expiry(self, key: str, entry: Entry) -> None:
        """The key's TTL changed without its value changing.

        Only expiry-ordered policies care. It is a separate hook rather than a
        ``remove``/``insert`` pair precisely so that an EXPIRE call does not look like
        an access to LRU, LFU or FIFO — a metadata write must not promote a key.
        """
        return None

    def reconfigure(self, options: PolicyOptions) -> None:
        """Apply new tunables in place.

        In place, because rebuilding the index to change (say) the LFU decay interval
        would throw away every frequency counter — losing the exact state the tuning
        is meant to act on.
        """
        self._options = options

    def eviction_order(self) -> list[str]:
        """Keys in the order they would be evicted.

        O(n) and used by tests and the namespace-detail endpoint for introspection,
        never on a hot path.
        """
        raise NotImplementedError

    def snapshot(self) -> dict[str, Any]:
        """Policy-specific internals, exposed for debugging and tests."""
        return {"policy": self.name, "tracked_keys": len(self)}
