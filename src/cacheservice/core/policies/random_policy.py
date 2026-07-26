"""Random replacement.

Worth having for two reasons beyond ticking the "three policies" box:

1. It is the honest baseline. Random replacement is only modestly worse than LRU on
   many real workloads and is immune to LRU's scan-eviction pathology, so it is the
   control any eviction benchmark should be measured against.
2. It is O(1) with *zero* per-read bookkeeping, which makes it the right choice when
   read amplification on the index is the bottleneck.

Data structure: a dense array of keys plus ``key -> position``. Sampling is one
``randrange``; removal is swap-with-last-then-pop, which keeps the array dense so
sampling stays uniform. Both O(1). (The naive ``random.choice(list(dict))`` builds an
O(n) list on every eviction.)

The RNG is a private, optionally seeded ``random.Random`` instance rather than the
``random`` module globals: seeding the global RNG from a library is antisocial, and a
private instance is what makes eviction reproducible in tests.
"""

from __future__ import annotations

import random
from typing import Any, ClassVar

from cacheservice.core.clock import Clock
from cacheservice.core.entry import Entry
from cacheservice.core.policies.base import EvictionPolicy, PolicyOptions, PolicyState


class RandomPolicy(EvictionPolicy):
    """Uniformly random victim selection in O(1) time and O(1) per-op overhead."""

    name: ClassVar[str] = "random"
    __slots__ = ("_keys", "_position", "_rng")

    def __init__(self, options: PolicyOptions, clock: Clock) -> None:
        super().__init__(options, clock)
        self._keys: list[str] = []
        self._position: dict[str, int] = {}
        self._rng = random.Random(options.random_seed)

    def insert(self, key: str, entry: Entry, prior: PolicyState | None = None) -> None:
        if key in self._position:  # pragma: no cover - store removes before insert
            return
        self._position[key] = len(self._keys)
        self._keys.append(key)

    def touch(self, key: str) -> None:
        return None

    def remove(self, key: str) -> PolicyState | None:
        index = self._position.pop(key, None)
        if index is None:
            return None
        last = self._keys.pop()
        if last != key:
            # Move the tail element into the hole so the array stays dense.
            self._keys[index] = last
            self._position[last] = index
        return None

    def victim(self) -> str | None:
        if not self._keys:
            return None
        return self._keys[self._rng.randrange(len(self._keys))]

    def clear(self) -> None:
        self._keys.clear()
        self._position.clear()

    def __len__(self) -> int:
        return len(self._keys)

    def eviction_order(self) -> list[str]:
        """Random replacement has no deterministic order; this is arrival order."""
        return list(self._keys)

    def snapshot(self) -> dict[str, Any]:
        return {
            "policy": self.name,
            "tracked_keys": len(self._keys),
            "seeded": self._options.random_seed is not None,
        }
