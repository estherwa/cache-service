"""``CacheStore`` — one namespace: the data, its eviction index, its expiry index,
its accounting and its lock.

Concurrency model
=================
One ``threading.RLock`` per namespace. Every mutation of ``_data``, the policy index,
the expiry index and the counters happens inside it, which makes each public
operation atomic and keeps the four structures consistent with each other.

*Why a lock at all, given the GIL?* The GIL makes individual bytecodes atomic, not
sequences of them. A ``set`` is "look up the old entry, subtract its size, choose
victims, evict, insert, add the new size" — a dozen dict operations that must not
interleave. Two concurrent writers without a lock can both decide there is room, both
insert, and leave the namespace permanently over its memory limit with a memory
counter that no longer matches its contents. That is the eviction race the task asks
about, and it is a real bug in CPython today, not a theoretical one for a future
free-threaded build.

*Why per-namespace rather than one global lock?* Not for CPU parallelism — the GIL
caps that. For **isolation of latency**: a `KEYS` scan or a policy rebuild in one
namespace must not stall unrelated namespaces. It also removes a single contention
point ahead of free-threaded CPython, where per-namespace locks do become real
parallelism.

*Why ``RLock`` rather than ``Lock``?* ``mset`` and ``update_config`` legitimately
re-enter locked helpers. Re-entrancy is cheap insurance against a self-deadlock that
would otherwise only show up under load.

*Reads take the lock too.* A reader mutates shared state — the LRU/LFU ordering, the
hit counter, lazy expiration of the key it just found — so "reads are safe without a
lock" is false for a cache. What reads *do* avoid is holding the lock across
deserialization: the critical section copies out the (immutable) payload reference and
decoding happens after release.

*Lock ordering.* The only rule needed to stay deadlock-free: a store never calls the
registry or the memory manager while holding its own lock. Global order is
registry → memory-manager reclaim → store, never the reverse.
"""

from __future__ import annotations

import fnmatch
import logging
import re
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import islice
from typing import Any

from cacheservice.core.clock import Clock, to_iso
from cacheservice.core.codec import ValueCodec, entry_size
from cacheservice.core.entry import Entry
from cacheservice.core.expiry import ExpiryIndex
from cacheservice.core.namespace import (
    NO_EXPIRY,
    NamespaceConfig,
    validate_key,
    validate_pattern,
)
from cacheservice.core.policies import EvictionPolicy, create_policy
from cacheservice.core.stats import NamespaceCounters, RateTracker
from cacheservice.errors import (
    BatchTooLargeError,
    InsufficientCapacityError,
    ValueTooLargeError,
)

logger = logging.getLogger("cacheservice.store")


@lru_cache(maxsize=512)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a glob to a *case-sensitive* regex.

    ``fnmatch.fnmatch`` is the obvious choice and it is wrong here: it runs the
    pattern and the name through ``os.path.normcase``, which lowercases on Windows.
    That would make ``KEYS user:*`` match ``USER:1`` on one platform and not another,
    for keys that are byte strings with no filesystem semantics at all.
    ``fnmatch.translate`` does the glob-to-regex conversion without the normcase step.
    """
    return re.compile(fnmatch.translate(pattern))


@dataclass(slots=True)
class SetOutcome:
    key: str
    stored: bool
    size_bytes: int
    ttl_seconds: float | None
    expires_at: float | None
    expires_at_iso: str | None
    replaced: bool
    evicted_keys: list[str] = field(default_factory=list)
    evicted_bytes: int = 0


@dataclass(slots=True)
class GetOutcome:
    found: bool
    value: Any = None
    ttl_remaining: float | None = None
    expires_at: float | None = None
    expires_at_iso: str | None = None
    ttl_seconds: float | None = None
    size_bytes: int = 0
    hits: int = 0
    stale: bool = False
    refresh_ahead: bool = False
    expired: bool = False


@dataclass(slots=True)
class TtlOutcome:
    found: bool
    ttl_remaining: float | None = None
    expires_at_iso: str | None = None


@dataclass(slots=True)
class KeysPage:
    keys: list[str]
    cursor: int
    complete: bool
    scanned: int
    total_keys: int


@dataclass(slots=True)
class MaintenanceReport:
    namespace: str
    expired: int = 0
    aged: int = 0
    compacted: int = 0

    def did_work(self) -> bool:
        return bool(self.expired or self.aged or self.compacted)


@dataclass(slots=True)
class _Snapshot:
    """Metadata copied out of the critical section so decoding happens after unlock."""

    payload: bytes
    ttl_remaining: float | None
    expires_at: float | None
    ttl_seconds: float | None
    size_bytes: int
    hits: int
    stale: bool
    refresh_ahead: bool


class CacheStore:
    """A single namespace. Thread-safe; every public method is atomic."""

    def __init__(
        self,
        name: str,
        config: NamespaceConfig,
        clock: Clock,
        codec: ValueCodec,
    ) -> None:
        self.name = name
        self._config = config
        self._clock = clock
        self._codec = codec
        self._lock = threading.RLock()

        self._data: dict[str, Entry] = {}
        self._policy: EvictionPolicy = create_policy(
            config.eviction_policy, config.policy_options(), clock
        )
        self._expiry = ExpiryIndex()
        self._counters = NamespaceCounters()
        self._rate = RateTracker(clock, config.rate_window_seconds)

        self._memory_bytes = 0
        self._volatile_keys = 0
        self._created_at_wall = clock.wall()

    # ------------------------------------------------------------------ properties

    @property
    def config(self) -> NamespaceConfig:
        with self._lock:
            return self._config

    @property
    def memory_bytes(self) -> int:
        """Accounted usage. An ``int`` read is atomic, so no lock is needed for a
        monitoring-grade value; callers that need it consistent with ``key_count``
        should use ``stats_snapshot``."""
        return self._memory_bytes

    @property
    def key_count(self) -> int:
        return len(self._data)

    @property
    def policy_name(self) -> str:
        with self._lock:
            return self._policy.name

    # ---------------------------------------------------------------- TTL helpers

    def _resolve_ttl(self, ttl_seconds: float | None) -> float | None:
        """Map the request's TTL onto an effective TTL.

        ``None`` -> namespace default (which may itself be "no expiry").
        ``NO_EXPIRY`` (-1) -> explicitly never expires, overriding the default.
        Anything else must be positive; a zero TTL is rejected at the schema layer
        because "expires immediately" is almost always a caller bug, not an intent.
        """
        if ttl_seconds is None:
            return self._config.default_ttl_seconds
        if ttl_seconds <= NO_EXPIRY:
            return None
        return float(ttl_seconds)

    def _needs_refresh(self, entry: Entry, now: float) -> bool:
        """Is this entry inside its refresh-ahead window?

        The window is a fraction of the TTL the entry was *written* with, so a
        1-hour entry gets a proportionally larger warning than a 10-second one, with
        an absolute floor for very short TTLs.
        """
        if entry.expires_at is None or entry.ttl_seconds is None:
            return False
        cfg = self._config
        threshold = max(entry.ttl_seconds * cfg.refresh_ahead_ratio, cfg.refresh_ahead_min_seconds)
        if threshold <= 0:
            return False
        return (entry.expires_at - now) <= threshold

    def _iso(self, monotonic_deadline: float | None) -> str | None:
        if monotonic_deadline is None:
            return None
        offset = monotonic_deadline - self._clock.monotonic()
        return to_iso(self._clock.wall() + offset)

    # ------------------------------------------------------------------- mutation

    def set(self, key: str, value: Any, ttl_seconds: float | None = None) -> SetOutcome:
        """Store a value, evicting if needed to stay inside the memory limit."""
        key = validate_key(key, self._config.max_key_bytes)
        payload = self._codec.encode(value)  # CPU work, deliberately outside the lock
        size = entry_size(key, payload, self._config.entry_overhead_bytes)
        self._reject_if_oversized(key, payload, size)
        ttl = self._resolve_ttl(ttl_seconds)
        with self._lock:
            return self._set_locked(key, payload, size, ttl)

    def _reject_if_oversized(self, key: str, payload: bytes, size: int) -> None:
        """Refuse entries that could never fit, *before* evicting anything.

        This ordering is the whole point. The natural implementation — evict until
        the new entry fits — will happily empty an entire namespace for a write that
        is mathematically impossible, turning one oversized request into a total
        cache flush and a stampede on the origin. Rejecting first makes an oversized
        write a local 413 with no collateral damage.
        """
        cfg = self._config
        limit = min(cfg.max_value_bytes + cfg.entry_overhead_bytes, cfg.max_memory_bytes)
        if len(payload) > cfg.max_value_bytes or size > cfg.max_memory_bytes:
            with self._lock:
                self._counters.rejected_too_large += 1
            raise ValueTooLargeError(
                namespace=self.name, key=key, size_bytes=size, limit_bytes=limit
            )

    def _set_locked(
        self, key: str, payload: bytes, size: int, ttl: float | None
    ) -> SetOutcome:
        now = self._clock.monotonic()
        cfg = self._config

        # Reclaim what is already dead before deciding to evict anything alive.
        self._purge_due_locked(now, cfg.inline_purge_budget)

        # Model an overwrite as remove-then-insert. Besides keeping the accounting
        # honest, it takes the key out of the eviction index for the duration of the
        # admission decision, so it cannot be selected as its own victim.
        old = self._data.pop(key, None)
        prior_state = None
        if old is not None:
            prior_state = self._policy.remove(key)
            self._memory_bytes -= old.size_bytes
            if old.is_volatile():
                self._volatile_keys -= 1

        evicted_keys: list[str] = []
        evicted_bytes = 0
        if self._memory_bytes + size > cfg.max_memory_bytes:
            need = self._memory_bytes + size - cfg.low_watermark_bytes()
            keys, freed = self._evict_locked(now, bytes_to_free=need)
            evicted_keys += keys
            evicted_bytes += freed
        if cfg.max_keys is not None and len(self._data) + 1 > cfg.max_keys:
            keys, freed = self._evict_locked(
                now, keys_to_free=len(self._data) + 1 - cfg.max_keys, by_key_count=True
            )
            evicted_keys += keys
            evicted_bytes += freed

        if self._memory_bytes + size > cfg.max_memory_bytes:  # pragma: no cover
            raise InsufficientCapacityError(
                namespace=self.name,
                needed_bytes=self._memory_bytes + size - cfg.max_memory_bytes,
                limit_bytes=cfg.max_memory_bytes,
            )

        expires_at = None if ttl is None else now + ttl
        reclaim_at = (
            None if expires_at is None else expires_at + cfg.stale_while_revalidate_seconds
        )
        entry = Entry(
            key=key,
            payload=payload,
            size_bytes=size,
            version=(old.version + 1) if old is not None else 1,
            created_at=now,
            created_at_wall=self._clock.wall(),
            last_access=now,
            expires_at=expires_at,
            reclaim_at=reclaim_at,
            ttl_seconds=ttl,
            hits=old.hits if old is not None else 0,
        )
        self._data[key] = entry
        self._policy.insert(key, entry, prior_state)
        self._memory_bytes += size
        if expires_at is not None:
            self._volatile_keys += 1
            assert reclaim_at is not None
            self._expiry.add(key, reclaim_at, entry.version)

        self._counters.set_count += 1
        self._rate.record()
        return SetOutcome(
            key=key,
            stored=True,
            size_bytes=size,
            ttl_seconds=ttl,
            expires_at=expires_at,
            expires_at_iso=self._iso(expires_at),
            replaced=old is not None,
            evicted_keys=evicted_keys,
            evicted_bytes=evicted_bytes,
        )

    def mset(self, items: Sequence[tuple[str, Any, float | None]]) -> dict[str, SetOutcome]:
        """Set many keys atomically.

        "Atomically" here means two things, and both are enforced:

        * **All or nothing.** Validation and serialization happen before the lock is
          taken, so a bad key or an unserializable value in item 40 of 50 raises
          without item 1 having been written.
        * **Isolated.** All writes land inside a single lock acquisition, so no other
          client can observe the batch half-applied.

        A batch whose total size exceeds the namespace limit is rejected outright.
        Otherwise the tail of the batch would evict its own head, and the caller would
        get 50 successes and ~30 surviving keys — technically "atomic", operationally
        a lie.
        """
        cfg = self._config
        prepared: list[tuple[str, bytes, int, float | None]] = []
        total = 0
        for key, value, ttl in items:
            checked_key = validate_key(key, cfg.max_key_bytes)
            payload = self._codec.encode(value)
            size = entry_size(checked_key, payload, cfg.entry_overhead_bytes)
            self._reject_if_oversized(checked_key, payload, size)
            prepared.append((checked_key, payload, size, self._resolve_ttl(ttl)))
            total += size
        if total > cfg.max_memory_bytes:
            raise BatchTooLargeError(
                namespace=self.name,
                size_bytes=total,
                limit_bytes=cfg.max_memory_bytes,
                items=len(prepared),
            )
        with self._lock:
            return {
                key: self._set_locked(key, payload, size, ttl)
                for key, payload, size, ttl in prepared
            }

    def delete(self, key: str) -> bool:
        """Remove a key. ``False`` if it was absent or already expired.

        An already-expired key is reclaimed but reported as absent and counted as a
        TTL expiration rather than a delete: the client did not delete anything that
        was still visible, and counting it as a delete would quietly inflate
        ``delete_count`` with the janitor's backlog.
        """
        with self._lock:
            now = self._clock.monotonic()
            entry = self._data.get(key)
            if entry is None:
                return False
            if entry.is_reclaimable(now):
                self._reclaim_locked(key, entry, lazy=True)
                return False
            self._unlink_locked(key, entry)
            self._counters.delete_count += 1
            self._rate.record()
            return True

    def mdelete(self, keys: Iterable[str]) -> dict[str, bool]:
        with self._lock:
            return {key: self.delete(key) for key in keys}

    def expire(self, key: str, ttl_seconds: float | None) -> bool:
        """Set or replace the TTL of an existing key (the EXPIRE operation).

        Bumping ``version`` is what makes this safe: the key's old record in the
        expiry heap is now a tombstone and can never delete the re-dated entry.
        """
        with self._lock:
            now = self._clock.monotonic()
            self._rate.record()
            entry = self._data.get(key)
            if entry is None:
                return False
            if entry.is_reclaimable(now):
                self._reclaim_locked(key, entry, lazy=True)
                return False

            ttl = self._resolve_ttl(ttl_seconds)
            was_volatile = entry.is_volatile()
            entry.version += 1
            entry.ttl_seconds = ttl
            entry.expires_at = None if ttl is None else now + ttl
            entry.reclaim_at = (
                None
                if entry.expires_at is None
                else entry.expires_at + self._config.stale_while_revalidate_seconds
            )
            if entry.expires_at is not None:
                assert entry.reclaim_at is not None
                self._expiry.add(key, entry.reclaim_at, entry.version)
                if not was_volatile:
                    self._volatile_keys += 1
            elif was_volatile:
                self._volatile_keys -= 1
            # Only expiry-ordered policies care; this is a metadata write, so it must
            # not look like an access to LRU/LFU/FIFO.
            self._policy.reindex_expiry(key, entry)
            return True

    def flush(self) -> int:
        """Drop every key, keep the configuration and the lifetime counters.

        Counters survive on purpose: hit rate is a property of the workload, and
        zeroing it on an operational flush would erase the very history an operator
        is looking at when they decide to flush.
        """
        with self._lock:
            count = len(self._data)
            self._data.clear()
            self._policy.clear()
            self._expiry.clear()
            self._memory_bytes = 0
            self._volatile_keys = 0
            self._counters.flushes += 1
            return count

    def reset_stats(self) -> None:
        with self._lock:
            self._counters = NamespaceCounters()
            self._rate = RateTracker(self._clock, self._config.rate_window_seconds)

    # ---------------------------------------------------------------------- reads

    def get(self, key: str) -> GetOutcome:
        """Read a key, counting a hit or a miss and updating the eviction ordering."""
        with self._lock:
            now = self._clock.monotonic()
            snapshot, expired = self._get_locked(key, now)
        if snapshot is None:
            return GetOutcome(found=False, expired=expired)
        return self._materialise(snapshot)

    def mget(self, keys: Iterable[str]) -> dict[str, GetOutcome]:
        """Read many keys under a single lock acquisition.

        One acquisition rather than N means the batch sees a consistent view of the
        namespace, and pays the lock cost once.
        """
        requested = list(dict.fromkeys(keys))  # de-duplicate, preserve order
        snapshots: dict[str, tuple[_Snapshot | None, bool]] = {}
        with self._lock:
            now = self._clock.monotonic()
            for key in requested:
                snapshots[key] = self._get_locked(key, now)
        return {
            key: (
                GetOutcome(found=False, expired=expired)
                if snap is None
                else self._materialise(snap)
            )
            for key, (snap, expired) in snapshots.items()
        }

    def _get_locked(self, key: str, now: float) -> tuple[_Snapshot | None, bool]:
        """Returns ``(snapshot, was_expired)``; ``snapshot`` is ``None`` on a miss."""
        entry = self._data.get(key)
        if entry is None:
            self._counters.miss_count += 1
            self._rate.record()
            return None, False
        if entry.is_reclaimable(now):
            # Lazy expiration: the read is what discovered this corpse, so the read
            # is what buries it. Without this, an expired key would keep answering
            # until the janitor's next pass.
            self._reclaim_locked(key, entry, lazy=True)
            self._counters.miss_count += 1
            self._rate.record()
            return None, True

        fresh = entry.is_fresh(now)
        entry.last_access = now
        entry.hits += 1
        self._policy.touch(key)
        self._counters.hit_count += 1
        if not fresh:
            self._counters.stale_hit_count += 1
        refresh_ahead = not fresh or self._needs_refresh(entry, now)
        if refresh_ahead:
            self._counters.refresh_ahead_signals += 1
        self._rate.record()
        snapshot = _Snapshot(
            payload=entry.payload,
            ttl_remaining=entry.ttl_remaining(now),
            expires_at=entry.expires_at,
            ttl_seconds=entry.ttl_seconds,
            size_bytes=entry.size_bytes,
            hits=entry.hits,
            stale=not fresh,
            refresh_ahead=refresh_ahead,
        )
        return snapshot, False

    def _materialise(self, snap: _Snapshot) -> GetOutcome:
        return GetOutcome(
            found=True,
            value=self._codec.decode(snap.payload),
            ttl_remaining=snap.ttl_remaining,
            expires_at=snap.expires_at,
            expires_at_iso=self._iso(snap.expires_at),
            ttl_seconds=snap.ttl_seconds,
            size_bytes=snap.size_bytes,
            hits=snap.hits,
            stale=snap.stale,
            refresh_ahead=snap.refresh_ahead,
        )

    def get_or_set(
        self, key: str, value: Any, ttl_seconds: float | None = None
    ) -> tuple[GetOutcome, bool]:
        """Atomic cache-aside with a caller-supplied fallback value.

        Returns ``(outcome, computed)``. The read and the conditional write happen in
        one critical section, so two clients racing on a cold key cannot both write:
        one stores, both read back the same value, and the second is told
        ``computed=false``. Doing this as a client-side GET-then-PUT instead would let
        the second client's write clobber the first, which matters as soon as the
        fallback is expensive to produce or has side effects.

        The miss is counted as a miss. A get-or-set that had to compute *is* a cache
        miss, and hiding that would flatter the hit rate.
        """
        key = validate_key(key, self._config.max_key_bytes)
        payload = self._codec.encode(value)
        size = entry_size(key, payload, self._config.entry_overhead_bytes)
        self._reject_if_oversized(key, payload, size)
        ttl = self._resolve_ttl(ttl_seconds)
        with self._lock:
            now = self._clock.monotonic()
            snapshot, _ = self._get_locked(key, now)
            if snapshot is not None:
                return self._materialise(snapshot), False
            written = self._set_locked(key, payload, size, ttl)
            return (
                GetOutcome(
                    found=True,
                    value=self._codec.decode(payload),
                    ttl_remaining=written.ttl_seconds,
                    expires_at=written.expires_at,
                    expires_at_iso=written.expires_at_iso,
                    ttl_seconds=written.ttl_seconds,
                    size_bytes=written.size_bytes,
                    hits=0,
                ),
                True,
            )

    def exists(self, key: str) -> bool:
        """Presence check.

        Deliberately does **not** count as a hit or a miss and does **not** promote
        the key in the eviction ordering. ``hit_rate`` is meant to answer "how often
        did the cache save a trip to the origin", and an EXISTS probe never saves a
        trip. (Redis counts EXISTS in ``keyspace_hits``; this service does not, and
        the choice is documented rather than accidental.)
        """
        with self._lock:
            now = self._clock.monotonic()
            self._rate.record()  # an operation for throughput purposes, just not a lookup
            entry = self._data.get(key)
            if entry is None:
                return False
            if entry.is_reclaimable(now):
                self._reclaim_locked(key, entry, lazy=True)
                return False
            return True

    def ttl(self, key: str) -> TtlOutcome:
        """Remaining TTL. Like EXISTS, a metadata read: no hit/miss, no promotion."""
        with self._lock:
            now = self._clock.monotonic()
            self._rate.record()
            entry = self._data.get(key)
            if entry is None:
                return TtlOutcome(found=False)
            if entry.is_reclaimable(now):
                self._reclaim_locked(key, entry, lazy=True)
                return TtlOutcome(found=False)
            return TtlOutcome(
                found=True,
                ttl_remaining=entry.ttl_remaining(now),
                expires_at_iso=self._iso(entry.expires_at),
            )

    def keys(self, pattern: str = "*", cursor: int = 0, limit: int | None = None) -> KeysPage:
        """Paginated, pattern-filtered key listing.

        Guarantees, stated plainly because they are weaker than they look: a page is
        internally consistent (taken under one lock), but the cursor is a *position*
        in the namespace's insertion-ordered dict. If keys are added or removed
        between pages, positions shift, so a full walk may miss or repeat a key.
        Redis' SCAN avoids this with a reverse-binary cursor over hash buckets, which
        guarantees every key present for the whole scan is returned at least once;
        that requires access to the table's bucket layout, which Python's dict does
        not expose. For a cache — where entries can be evicted mid-scan anyway — a
        best-effort walk is the honest contract.

        ``scanned`` is reported so a client can tell "no matches on this page" from
        "end of namespace", and the scan budget bounds how long the lock is held when
        a pattern matches almost nothing.
        """
        cfg = self._config
        validate_pattern(pattern)
        page_size = min(limit or cfg.keys_page_default, cfg.keys_page_max)
        max_scan = page_size * cfg.keys_scan_multiplier
        matcher = _compile_glob(pattern)
        cursor = max(0, cursor)

        with self._lock:
            now = self._clock.monotonic()
            self._purge_due_locked(now, None)  # exact listing, no expired keys
            total = len(self._data)
            matches: list[str] = []
            scanned = 0
            exhausted = True
            for key, entry in islice(self._data.items(), cursor, None):
                scanned += 1
                if not entry.is_reclaimable(now) and matcher.match(key):
                    matches.append(key)
                if len(matches) >= page_size or scanned >= max_scan:
                    exhausted = (cursor + scanned) >= total
                    break

        return KeysPage(
            keys=matches,
            cursor=0 if exhausted else cursor + scanned,
            complete=exhausted,
            scanned=scanned,
            total_keys=total,
        )

    # ------------------------------------------------------------------- eviction

    def _unlink_locked(self, key: str, entry: Entry) -> None:
        """Remove an entry from every structure and fix the accounting."""
        del self._data[key]
        self._policy.remove(key)
        self._memory_bytes -= entry.size_bytes
        if entry.is_volatile():
            self._volatile_keys -= 1

    def _reclaim_locked(self, key: str, entry: Entry, *, lazy: bool) -> None:
        self._unlink_locked(key, entry)
        self._counters.evictions.ttl_expired += 1
        if lazy:
            self._counters.expired.lazy += 1
        else:
            self._counters.expired.active += 1

    def _evict_locked(
        self,
        now: float,
        *,
        bytes_to_free: int = 0,
        keys_to_free: int = 0,
        by_key_count: bool = False,
    ) -> tuple[list[str], int]:
        """Ask the policy for victims until enough space is free.

        Runs inside the caller's critical section, which is what makes admission
        race-free: there is no window between "decide to evict" and "insert" for
        another writer to slip into.
        """
        victims: list[str] = []
        freed = 0
        while freed < bytes_to_free or len(victims) < keys_to_free:
            key = self._policy.victim()
            if key is None:
                break
            entry = self._data.get(key)
            if entry is None:  # pragma: no cover - defensive
                logger.error(
                    "eviction index out of sync with data",
                    extra={"namespace": self.name, "cache_key": key},
                )
                self._policy.remove(key)
                continue
            self._unlink_locked(key, entry)
            freed += entry.size_bytes
            victims.append(key)
            if entry.is_reclaimable(now):
                # Already dead; classify it truthfully rather than blaming memory.
                self._counters.evictions.ttl_expired += 1
                self._counters.expired.active += 1
            elif by_key_count:
                self._counters.evictions.max_keys += 1
            else:
                self._counters.evictions.memory_pressure += 1

        if len(self._policy) == 0 and self._memory_bytes != 0:  # pragma: no cover
            logger.error(
                "memory accounting drifted; resynchronising",
                extra={"namespace": self.name, "residual_bytes": self._memory_bytes},
            )
            self._memory_bytes = 0
        return victims, freed

    def evict_bytes(self, bytes_to_free: int) -> tuple[list[str], int]:
        """Public hook used by the global memory manager to reclaim from here.

        Expired entries are reclaimed first and *count towards the request*. Ignoring what
        the sweep freed would evict live entries to satisfy a deficit that no longer
        exists — the caller asked for N bytes, not for N bytes of eviction.
        """
        if bytes_to_free <= 0:
            return [], 0
        with self._lock:
            now = self._clock.monotonic()
            before = self._memory_bytes
            self._purge_due_locked(now, None)
            reclaimed = before - self._memory_bytes
            remaining = bytes_to_free - reclaimed
            if remaining <= 0:
                return [], reclaimed
            victims, freed = self._evict_locked(now, bytes_to_free=remaining)
            return victims, freed + reclaimed

    # -------------------------------------------------------------- TTL machinery

    def _purge_due_locked(self, now: float, budget: int | None) -> int:
        """Active expiration: drain the expiry heap of everything now due.

        Cost is O(k log n) in the number of keys actually due — the heap means a
        namespace with a million live keys and nothing expiring pays a single
        comparison. Each popped record is validated against the live entry's
        ``version``, so records left behind by deletes and overwrites are discarded
        instead of deleting the wrong generation of a key.
        """
        if not self._expiry.has_due(now):
            return 0
        removed = 0
        for key, version in self._expiry.pop_due(now, budget):
            entry = self._data.get(key)
            if entry is None or entry.version != version:
                continue  # tombstone from a delete or an overwrite
            if not entry.is_reclaimable(now):
                continue  # TTL was extended after this record was written
            self._reclaim_locked(key, entry, lazy=False)
            removed += 1
        return removed

    def purge_expired(self, budget: int | None = None) -> int:
        with self._lock:
            return self._purge_due_locked(self._clock.monotonic(), budget)

    def _is_live_expiry_record(self, key: str, version: int) -> bool:
        entry = self._data.get(key)
        return entry is not None and entry.version == version and entry.is_volatile()

    def maintain(self, budget: int | None = None) -> MaintenanceReport:
        """One janitor pass: expire, age counters, compact the expiry heap."""
        with self._lock:
            now = self._clock.monotonic()
            expired = self._purge_due_locked(now, budget)
            aged = self._policy.maintain(now)
            compacted = 0
            if (
                len(self._expiry) > 64
                and self._expiry.tombstone_ratio(self._volatile_keys) > 0.5
            ):
                compacted = self._expiry.compact(self._is_live_expiry_record)
            return MaintenanceReport(
                namespace=self.name, expired=expired, aged=aged, compacted=compacted
            )

    def next_expiry_deadline(self) -> float | None:
        return self._expiry.next_deadline()

    # -------------------------------------------------------------- reconfiguring

    def update_config(self, config: NamespaceConfig) -> None:
        """Swap in a new configuration, enforcing any tightened limits immediately.

        Shrinking ``max_memory_bytes`` has to evict here and now. Deferring it to the
        next write would leave the namespace over its stated limit for an unbounded
        time, which makes the limit a suggestion.
        """
        with self._lock:
            previous = self._config
            self._config = config
            if config.eviction_policy != previous.eviction_policy:
                self._rebuild_policy_locked(config)
            elif config.policy_options() != previous.policy_options():
                # Same policy, different tunables: apply in place so LFU frequencies
                # and LRU ordering survive a retune.
                self._policy.reconfigure(config.policy_options())
            if config.rate_window_seconds != previous.rate_window_seconds:
                self._rate = RateTracker(self._clock, config.rate_window_seconds)

            now = self._clock.monotonic()
            if self._memory_bytes > config.max_memory_bytes:
                self._evict_locked(
                    now, bytes_to_free=self._memory_bytes - config.low_watermark_bytes()
                )
            if config.max_keys is not None and len(self._data) > config.max_keys:
                self._evict_locked(
                    now, keys_to_free=len(self._data) - config.max_keys, by_key_count=True
                )

    def _rebuild_policy_locked(self, config: NamespaceConfig) -> None:
        """Re-index every resident key under a new policy.

        Keys are re-inserted oldest-access-first so the new index starts with a
        sensible ordering instead of dictionary order. Frequency history cannot be
        reconstructed from a non-LFU index and is therefore lost — switching *to* LFU
        starts every key at the initial counter. That is called out in DECISIONS.md;
        the alternative (tracking frequency for every policy, all the time) makes
        every other policy pay for a feature it does not use.
        """
        policy = create_policy(config.eviction_policy, config.policy_options(), self._clock)
        for key, entry in sorted(self._data.items(), key=lambda item: item[1].last_access):
            policy.insert(key, entry)
        self._policy = policy

    # ---------------------------------------------------------------------- stats

    def stats_snapshot(self) -> dict[str, Any]:
        """Exact, self-consistent statistics for this namespace.

        Due expirations are drained first (bounded by what is actually due, so it is
        cheap) which is what makes ``keys`` and ``memory_bytes`` *exact* rather than
        "correct once the janitor catches up". A stats endpoint that reports keys the
        cache would refuse to serve is worse than useless during an incident.
        """
        with self._lock:
            now = self._clock.monotonic()
            self._purge_due_locked(now, None)
            cfg = self._config
            payload: dict[str, Any] = {
                "namespace": self.name,
                "keys": len(self._data),
                "memory_bytes": self._memory_bytes,
                "memory_limit_bytes": cfg.max_memory_bytes,
                "memory_utilization": (
                    round(self._memory_bytes / cfg.max_memory_bytes, 6)
                    if cfg.max_memory_bytes
                    else 0.0
                ),
                "volatile_keys": self._volatile_keys,
                "expiry_index_records": len(self._expiry),
                "ops_per_second": round(self._rate.per_second(), 3),
                "total_operations": self._rate.total,
                "eviction_policy": self._policy.name,
                "created_at": to_iso(self._created_at_wall),
                "config": cfg.as_dict(),
                "policy_state": self._policy.snapshot(),
            }
            payload.update(self._counters.as_dict())
            return payload

    def eviction_order(self) -> list[str]:
        with self._lock:
            return self._policy.eviction_order()

    def verify_integrity(self) -> list[str]:
        """Check every internal invariant and return the violations found.

        Four structures have to agree with each other — the data dict, the eviction
        index, the volatile-key counter and the byte counter — and the eviction race
        this class is designed to prevent would show up precisely as a disagreement
        between them. Rather than asserting scattered pieces of that in tests, the
        invariants are stated once, here, and the concurrency tests hammer the store
        and then ask whether they still hold.

        Returns an empty list when the store is consistent.
        """
        with self._lock:
            problems: list[str] = []
            counted = sum(entry.size_bytes for entry in self._data.values())
            if counted != self._memory_bytes:
                problems.append(
                    f"memory counter {self._memory_bytes} != sum of entries {counted}"
                )
            if len(self._policy) != len(self._data):
                problems.append(
                    f"policy tracks {len(self._policy)} keys, data holds {len(self._data)}"
                )
            tracked = set(self._policy.eviction_order())
            if tracked != set(self._data):
                missing = sorted(set(self._data) - tracked)[:5]
                extra = sorted(tracked - set(self._data))[:5]
                problems.append(f"policy/data key mismatch (missing={missing}, extra={extra})")
            volatile = sum(1 for entry in self._data.values() if entry.is_volatile())
            if volatile != self._volatile_keys:
                problems.append(
                    f"volatile counter {self._volatile_keys} != actual {volatile}"
                )
            if self._memory_bytes > self._config.max_memory_bytes:
                problems.append(
                    f"memory {self._memory_bytes} exceeds limit {self._config.max_memory_bytes}"
                )
            if self._config.max_keys is not None and len(self._data) > self._config.max_keys:
                problems.append(
                    f"key count {len(self._data)} exceeds max_keys {self._config.max_keys}"
                )
            if self._memory_bytes < 0:
                problems.append(f"memory counter went negative: {self._memory_bytes}")
            return problems

    def counters(self) -> NamespaceCounters:
        with self._lock:
            return self._counters
