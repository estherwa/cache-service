"""LRU and FIFO — both are "an ordered set of keys", they differ only in what reorders it.

Data structure: ``collections.OrderedDict``
------------------------------------------
It is tempting to hand-roll an intrusive doubly-linked list plus a dict, because
that is the textbook LRU. ``OrderedDict`` *is* that structure — a hash table whose
values are nodes in a doubly-linked list — except the pointer surgery happens in C.
``move_to_end`` is O(1), ``next(iter(od))`` is O(1), ``popitem(last=False)`` is O(1).
A pure-Python linked list has the same asymptotics and is several times slower per
operation while adding ~40 lines of code that can get the pointer updates wrong.

So: same complexity, less code, faster in practice. The one thing a hand-rolled list
would buy is O(1) removal given a node reference without a dict lookup, which is
irrelevant here because the store addresses everything by key anyway.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import ClassVar

from cacheservice.core.clock import Clock
from cacheservice.core.entry import Entry
from cacheservice.core.policies.base import EvictionPolicy, PolicyOptions, PolicyState


class _OrderedKeyIndex(EvictionPolicy):
    """Shared machinery: insertion at the MRU end, eviction from the LRU end."""

    __slots__ = ("_order",)

    def __init__(self, options: PolicyOptions, clock: Clock) -> None:
        super().__init__(options, clock)
        self._order: OrderedDict[str, None] = OrderedDict()

    def insert(self, key: str, entry: Entry, prior: PolicyState | None = None) -> None:
        self._order[key] = None
        self._order.move_to_end(key)

    def remove(self, key: str) -> PolicyState | None:
        self._order.pop(key, None)
        return None

    def victim(self) -> str | None:
        return next(iter(self._order), None)

    def clear(self) -> None:
        self._order.clear()

    def __len__(self) -> int:
        return len(self._order)

    def eviction_order(self) -> list[str]:
        return list(self._order)


class LRUPolicy(_OrderedKeyIndex):
    """Least Recently Used.

    Recency is defined by *any* access: a read hit and a write both promote the key
    to the MRU end, matching the task's "track last access time on every GET/SET".

    Note there is no timestamp comparison anywhere — position in the list *is* the
    ordering. Storing ``last_access`` and sorting by it would be O(n log n) per
    eviction; the list makes it O(1).

    Known weakness (worth naming out loud): a single large scan over cold keys
    evicts the entire hot working set, because every scanned key looks
    "recently used". Segmented LRU / SLRU or an admission filter such as TinyLFU is
    the standard fix; see DECISIONS.md.
    """

    name: ClassVar[str] = "lru"
    __slots__ = ()

    def touch(self, key: str) -> None:
        if key in self._order:
            self._order.move_to_end(key)


class FIFOPolicy(_OrderedKeyIndex):
    """First In, First Out — evicts by write order, ignoring reads entirely.

    ``touch`` is a deliberate no-op: that is the whole point of FIFO, and it makes
    reads cheaper than LRU (no list mutation, so no write contention on the index).

    Semantic decision: an **overwrite counts as a new arrival** and moves the key to
    the back of the queue. Rationale — the previous value no longer exists, so the
    time it arrived is not a property of anything the cache still holds. The
    alternative (pin the key to its original position) is defensible for modelling
    "age of the key" rather than "age of the value"; it is one line to change and is
    called out in DECISIONS.md.
    """

    name: ClassVar[str] = "fifo"
    __slots__ = ()

    def touch(self, key: str) -> None:
        return None
