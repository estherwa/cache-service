"""Time sources.

Two distinct notions of time are needed and conflating them is a real bug:

* **monotonic** — used for every TTL/expiry decision. ``time.monotonic()`` cannot
  jump: an NTP correction, a DST change or a manual clock adjustment will not make
  live entries expire early or expired entries linger. Using ``time.time()`` for
  expiry (the obvious/AI-default choice) silently breaks the cache when the wall
  clock steps backwards.
* **wall** — used only to *report* absolute timestamps (``expires_at`` in API
  responses, ``created_at`` in stats). Never used for comparisons.

Both are behind a tiny protocol so tests can drive time deterministically instead
of sleeping, which is what makes the TTL suite fast and non-flaky.
"""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from typing import Protocol


class Clock(Protocol):
    """Time source used by the whole engine."""

    def monotonic(self) -> float:
        """Seconds from an arbitrary origin; never decreases, never jumps."""

    def wall(self) -> float:
        """Unix epoch seconds; may jump. Reporting only."""


class SystemClock:
    """Real time. The production clock."""

    __slots__ = ()

    def monotonic(self) -> float:
        return time.monotonic()

    def wall(self) -> float:
        return time.time()


class ManualClock:
    """Test clock: time only moves when a test says so.

    Advancing both readings together keeps the reported wall-clock timestamps
    consistent with the monotonic deadlines, so assertions on ``expires_at`` stay
    meaningful. Guarded by a lock because concurrency tests share it across threads.
    """

    __slots__ = ("_lock", "_monotonic", "_wall")

    def __init__(self, monotonic: float = 10_000.0, wall: float = 1_767_225_600.0) -> None:
        self._monotonic = monotonic
        self._wall = wall
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            return self._monotonic

    def wall(self) -> float:
        with self._lock:
            return self._wall

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("a monotonic clock cannot go backwards")
        with self._lock:
            self._monotonic += seconds
            self._wall += seconds

    def step_wall_clock(self, seconds: float) -> None:
        """Move *only* the wall clock, simulating an NTP correction.

        Used by a regression test that proves TTL decisions are unaffected.
        """
        with self._lock:
            self._wall += seconds


def to_iso(wall_seconds: float) -> str:
    """Format epoch seconds as an RFC 3339 / ISO 8601 UTC timestamp."""
    return datetime.fromtimestamp(wall_seconds, tz=UTC).isoformat().replace("+00:00", "Z")


def monotonic_deadline_to_iso(clock: Clock, deadline: float) -> str:
    """Project a monotonic deadline onto the wall clock, for reporting only.

    The offset is computed at read time so a wall-clock correction after the write
    is reflected in what clients see, while the actual expiry stays monotonic.
    """
    return to_iso(clock.wall() + (deadline - clock.monotonic()))
