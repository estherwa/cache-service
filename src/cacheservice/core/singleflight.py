"""Single-flight: collapse concurrent work on the same key into one execution.

This is the fix for the cache stampede (a.k.a. thundering herd / dogpile). A popular
key expires; 500 concurrent requests all miss; all 500 call the origin. The origin
falls over precisely because the cache was doing its job well until a millisecond ago.
Naive cache-aside has this failure mode built in, and it is the single most common
production incident caused by a cache.

With single-flight, the first caller executes and the other 499 wait on the same
result.

Why no lock
-----------
There is deliberately no ``asyncio.Lock`` around the dictionary. The check-and-insert
below contains no ``await``, and an asyncio task cannot be pre-empted between
statements without one — so that sequence is already atomic with respect to every
other task on this event loop. Adding a lock would be pure overhead and would suggest
a race that does not exist.

The precondition is that one instance belongs to one event loop. That holds for this
service (a single uvicorn worker owns one loop). It is *not* thread-safe, and it must
not be: the store's ``threading.RLock`` protects cache state, while this protects
duplicated *outbound* work, which is inherently per-loop. Multiple workers each
deduplicate within themselves, so N workers means at most N origin calls instead of
one — the classic reason a stampede guard belongs next to the origin client too.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class _Flight:
    """One in-progress execution and its outcome."""

    event: asyncio.Event = field(default_factory=asyncio.Event)
    result: Any = None
    error: BaseException | None = None
    waiters: int = 0


class SingleFlight:
    """Deduplicates concurrent async calls sharing a key."""

    __slots__ = ("_deduplicated", "_executed", "_flights")

    def __init__(self) -> None:
        self._flights: dict[str, _Flight] = {}
        self._executed = 0
        self._deduplicated = 0

    def in_flight(self, key: str) -> bool:
        return key in self._flights

    async def run(self, key: str, factory: Callable[[], Awaitable[T]]) -> T:
        """Run ``factory()`` unless an identical call is already running.

        An ``asyncio.Event`` plus a result box is used instead of a shared ``Future``
        on purpose: a Future whose exception nobody retrieves logs a noisy
        "exception was never retrieved" warning at GC time, which is exactly what
        happens when a background refresh fails with no waiters attached.
        """
        flight = self._flights.get(key)
        if flight is not None:
            flight.waiters += 1
            self._deduplicated += 1
            await flight.event.wait()
            if flight.error is not None:
                raise flight.error
            return flight.result  # type: ignore[no-any-return]

        flight = _Flight()
        self._flights[key] = flight  # atomic with the lookup above: no await between
        self._executed += 1
        try:
            flight.result = await factory()
        except BaseException as exc:  # noqa: BLE001 - re-raised after fan-out
            flight.error = exc
            raise
        finally:
            # Remove before waking waiters so a retry can start a fresh flight
            # immediately instead of joining one that is already finished.
            self._flights.pop(key, None)
            flight.event.set()
        return flight.result  # type: ignore[no-any-return]

    def snapshot(self) -> dict[str, int]:
        return {
            "in_flight": len(self._flights),
            "executed": self._executed,
            "deduplicated": self._deduplicated,
        }
