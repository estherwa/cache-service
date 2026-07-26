# Design decisions

The four questions the task asks to document are sections 1–4. Sections 5–8 cover the rest
of the design, and section 9 is the honest list of what this does *not* do.

---

## 1. Memory tracking

### How the size of an entry is computed

```
entry_size = len(key.encode("utf-8")) + len(serialized_value) + ENTRY_OVERHEAD_BYTES
```

**Values are stored serialized, as `bytes`.** This is the decision everything else follows
from, and there were two candidates:

| | Store the decoded object | Store serialized bytes ✅ |
|---|---|---|
| Sizing | `sys.getsizeof` is **shallow** — for `{"a": [1,2,3]}` it returns the dict's own size and ignores the list and the integers entirely. A deep walk is O(size), needs cycle detection, and still misses interned/shared objects | `len(payload)`, exact, O(1) |
| Aliasing | The caller holds a reference to the object the cache holds. Mutating the dict you just wrote silently rewrites cache contents with no `SET` involved | Impossible; every read decodes a fresh object |
| CPU | No serialization cost | One encode per write, one decode per read |

The aliasing point is the one that decided it. A shared-reference cache is a data-corruption
bug that stays invisible until two callers disagree about what is cached, and no amount of
careful sizing fixes it. `tests/unit/test_store_basic.py::test_stored_values_are_isolated_from_caller_objects`
pins it down.

The codec is a protocol (`ValueCodec`), so msgpack or pickle can be substituted without the
store changing.

### The overhead constant

`ENTRY_OVERHEAD_BYTES` covers what the cache spends *around* the data: the `Entry` object,
its slot in the namespace dict, its node in the eviction index, and — for keys with a TTL —
its record in the expiry heap.

It is **measured, not guessed**. `scripts/measure_overhead.py` fills a namespace with
50,000 entries of known size under `tracemalloc` and subtracts the accounted data bytes:

| policy | without TTL | with TTL |
|---|---|---|
| lru | 372 B | 517 B |
| lfu | 410 B | 555 B |
| fifo | 372 B | 517 B |
| ttl | 372 B | 569 B |
| random | 356 B | 501 B |

Default: **400 bytes**. A single constant cannot be exact for both volatile and permanent
entries (the expiry-heap record is ~145 B), and charging two different constants would add a
config knob for a second-order effect. The script is committed so an operator can retune it
for their own key and value shapes.

Why this matters: a namespace holding a million 20-byte values does not use 20 MB, it uses
~420 MB. A limit that ignores bookkeeping is not a limit — it is a number that makes the
process get OOM-killed while the dashboard says 5% utilisation.

### When eviction triggers, and how much it frees

* **Trigger**: on write, when `current + new_entry > max_memory_bytes`.
* **Target**: free down to `max_memory_bytes × eviction_low_watermark_ratio` (default 0.95).

Freeing exactly enough would leave the namespace sitting on the limit, so the *next* write
evicts again — one eviction per write, forever, precisely when the cache is hottest. The
low watermark amortises it into batches. 0.95 is a deliberate compromise: lower means fewer,
larger eviction batches but more usable capacity thrown away.

### Two ordering rules that are easy to get backwards

**Reclaim the dead before evicting the living.** A write first drains due expirations
(bounded by `inline_purge_budget`, and cheap because the expiry heap only surfaces keys that
are actually due), and only then evicts live entries. The reverse order throws away good
data while corpses sit in memory.

**Reject impossible writes before evicting anything.** If a single entry is larger than the
whole namespace budget, it is rejected with `413` *before* any eviction runs. The natural
implementation — "evict until it fits" — will happily empty an entire namespace for a write
that is arithmetically impossible, then still fail: one bad request becomes a total cache
flush and a stampede on the origin.
(`test_an_entry_too_large_to_ever_fit_is_rejected_without_evicting_anything`)

### Two tiers of limit

Per-namespace limits alone do not bound the process: ten namespaces at 64 MiB each still put
640 MiB in a 512 MiB container. `MemoryManager` adds an optional global cap and reclaims from
the **largest** namespace in chunks until the total is back under it.

Largest-first is a fairness heuristic: the biggest consumer is the one causing the pressure,
and repeatedly picking the maximum converges towards balance without needing a quota model.
Rejected alternatives: proportional reclaim from everyone (spreads damage to namespaces that
were within budget) and reclaiming from the worst hit rate (optimal for aggregate hit rate,
but starves a cold-but-critical cache).

`CacheStore.verify_integrity()` states every accounting invariant in one place; the
concurrency tests hammer the store and then assert it still holds.

---

## 2. TTL expiration

### Hybrid, because each half covers the other's blind spot

| | Guarantees | Blind spot |
|---|---|---|
| **Lazy** (on access) | **Correctness** — an expired value is never served. Zero background work, zero delay | A key nobody reads again is never noticed |
| **Active** (janitor) | **Bounded memory** — dead entries are reclaimed whether or not anyone asks | Runs on an interval, so it is never instantaneous |

### "What about keys that are never accessed again?"

This is the question that makes active expiration mandatory rather than an optimisation.

A session cache writes a million sessions with a 30-minute TTL. The users never come back.
With lazy expiration only, nothing ever reads those keys, so nothing ever notices they are
dead: memory stays pinned forever, and the next *live* write has to evict good data to make
room, because the cache is full of corpses. The hit rate collapses for a reason that looks
nothing like its cause.

The janitor reclaims them without anyone asking.
(`test_never_accessed_expired_keys_are_reclaimed_without_being_read`)

### The data structure: a min-heap of deadlines, not random sampling

Redis expires actively by sampling 20 random volatile keys, deleting the expired ones, and
repeating while more than 25% of the sample was expired. O(1) memory, adaptively cheap, and
**probabilistic**: expired keys can linger arbitrarily long.

This service keeps one `(reclaim_at, version, key)` record per volatile key in a binary
min-heap:

* **Precise** — a sweep pops exactly the keys that are due. O(k log n) in the number of keys
  *actually expired*, not in the size of the keyspace. A namespace with a million live keys
  and three due expiries does three pops.
* **Free idle check** — `next_deadline()` is one array read, so hot paths can ask "is
  anything due?" for nothing.
* **Exact statistics** — because draining is cheap and bounded by what is genuinely due,
  `/namespaces/{ns}/stats` drains first and reports the true key count. A stats endpoint
  showing keys the cache would 404 on is worst exactly when someone is reading it.

Cost: one heap record per volatile key (accounted for in the overhead constant) and O(log n)
per write.

### Lazy deletion, and the bug it would cause without versioning

Removing an arbitrary element from a binary heap is O(n), so deletes and overwrites do not
touch it — the old record is left behind as a tombstone.

Every entry carries a `version` that is bumped on every write. A popped record is only acted
on if the live entry still has the same version. Without that check:

```
SET k v1 TTL=5      → heap record (t+5, k)
SET k v2 TTL=100    → heap record (t+100, k)
... t+6 ...         → the first record fires and deletes the *second* entry
```

Silent data loss, triggered only by "rewrite with a longer TTL" — which is what every
refresh-ahead and cache-warming pattern does.
(`test_overwriting_with_a_longer_ttl_survives_the_stale_heap_record`)

The janitor compacts the heap when tombstones outnumber live records by 2×, which bounds the
wasted memory without paying for compaction on every write.

### Monotonic time, not wall-clock time

Every expiry decision uses `time.monotonic()`. The wall clock is used only to *report*
absolute timestamps.

`time.time()` is the intuitive choice and it is wrong: it can jump. An NTP correction
stepping the clock back one hour makes a 5-second entry live for an hour; stepping it forward
expires the entire cache at once. `ManualClock.step_wall_clock()` exists specifically so this
is a test rather than a hope.
(`test_a_backwards_wall_clock_jump_does_not_affect_expiry`)

### Where the janitor runs

In a worker thread via `asyncio.to_thread`, not on the event loop. It is synchronous CPU work
that takes namespace locks; running it inline would stall every in-flight request for the
duration of the sweep, and a mass-expiry event would surface as a latency spike on unrelated
requests. The store's locks are `threading` locks precisely so this is safe.

Per-namespace budgets (`janitor_expiry_budget`, default 5000) bound one pass, so ten million
simultaneous expirations are spread over several sweeps rather than held under one lock.

### Two deadlines per entry

`expires_at` is when an entry stops being **fresh**; `reclaim_at` is when it may be
**physically dropped**. They differ only when `stale_while_revalidate_seconds` is set, which
is what allows a stale value to be served while a refresh runs. With the default of 0 they
are identical and TTL semantics are hard.

---

## 3. Eviction data structures

Requirement: O(1) for cache operations, O(1) or O(log n) to find a victim.

| Policy | Structure | insert | access | remove | victim |
|---|---|---|---|---|---|
| **LRU** | `OrderedDict` | O(1) | O(1) `move_to_end` | O(1) | O(1) |
| **LFU** | frequency buckets + `min_freq` pointer | O(1) | O(1) | O(1)* | O(1) |
| **FIFO** | `OrderedDict`, no reorder on read | O(1) | O(1) no-op | O(1) | O(1) |
| **TTL** | min-heap + lazy deletion | O(log n) | O(1) no-op | O(1) | O(1) amortised |
| **RANDOM** | dense array + `key → index` | O(1) | O(1) no-op | O(1) swap-remove | O(1) |

\* except when the minimum bucket's last member is removed, which costs a scan over the
distinct frequencies present — bounded by the counter range and tiny in practice.

### LRU / FIFO: why `OrderedDict` instead of a hand-rolled linked list

The textbook LRU is an intrusive doubly-linked list plus a hash map. `OrderedDict` **is**
that structure — a hash table whose values are nodes in a doubly-linked list — with the
pointer surgery implemented in C. Same asymptotics, several times faster per operation, and
about forty fewer lines that could get the pointer updates wrong.

Note there is no timestamp comparison anywhere: *position in the list is the ordering*.
Storing `last_access` and sorting by it at eviction time would be O(n log n) per eviction.
(`last_access` is stored, but only for reporting and for warm-starting a rebuilt index.)

### LFU: buckets, not a heap

Three candidates:

* **Counter + scan for the minimum** — O(1) increment, **O(n) eviction**.
* **Min-heap by frequency** — O(log n) eviction, but O(log n) sift on *every read*. Reads
  writing to the index is the worst possible property for a cache.
* **Frequency buckets** ✅ — `freq → OrderedDict[key]` plus a `min_freq` pointer. Increment
  unlinks from bucket *f* and links into *f+1*; if *f* emptied and it was the minimum, the
  new minimum is provably *f+1*. Eviction takes the first key of `buckets[min_freq]`.
  **O(1) everywhere.**

Each bucket is an `OrderedDict`, so ties inside a frequency break by recency. That matters
more than it looks: the common case is a large mass of frequency-1 keys, and without a
tie-break the choice among them is arbitrary.

### LFU aging, and the lazy-decay trap

Plain LFU never forgets. A key hammered by a 03:00 batch job outranks everything for the rest
of the day, and eventually nothing new can be admitted — classic cache pollution. So counters
are halved every `lfu_decay_interval_seconds`.

**The decay must be active, and this is the subtle part.** Decaying lazily on access looks
like the obvious optimisation and it *inverts the policy*: lazy decay only ever decays keys
that are accessed, and eviction candidates are by definition the keys nobody accesses. Their
stale, inflated counters would keep them in high buckets forever — the decay would protect
exactly the entries it exists to demote.

So the janitor rebuilds all buckets: O(n) per round, amortised to a fraction of a comparison
per operation. Buckets are walked in ascending frequency so that when two collapse into one,
the colder keys land first and relative order is preserved.

Alternative considered: Redis's 8-bit logarithmic counter with a per-object decay timestamp.
O(1) and constant memory, but probabilistic and much harder to reason about or test.

### TTL policy: heap with tombstones

Same structure and reasoning as the expiry index. Keys with no TTL cannot be ordered by
expiry at all, so rather than pretending (`expires_at = inf` makes them all tie arbitrarily)
they live in a separate insertion-ordered index and are only considered once every volatile
key is gone — matching Redis's `volatile-ttl` semantics.

### RANDOM: worth having

Not filler. Random replacement is the honest baseline any eviction benchmark should be
measured against, it is immune to LRU's scan-eviction pathology, and it has **zero per-read
bookkeeping**. The dense array with swap-remove keeps sampling uniform and O(1);
`random.choice(list(dict))` — the obvious implementation — builds an O(n) list per eviction.

### Overwrite is modelled as remove-then-insert

This is what guarantees a key can never be selected as its own eviction victim: while the
store is making room, the key being written is not in the index. The `prior` state returned
by `remove` and handed back to `insert` lets LFU carry (and increment) its counter across the
boundary, so a rewrite does not launder a hot key back to the eviction front.

FIFO treats an overwrite as a new arrival. The old value no longer exists, so its arrival time
is not a property of anything the cache still holds. The alternative (pin the key to its
original position, modelling "age of key" rather than "age of value") is one line away.

---

## 4. Concurrent access

### One `threading.RLock` per namespace

**Why a lock at all, given the GIL?** The GIL makes individual bytecodes atomic, not
sequences of them. A `set` is "find the old entry, subtract its size, choose victims, evict,
insert, add the new size" — a dozen dict operations that must not interleave. Two concurrent
writers without a lock can both decide there is room, both insert, and leave the namespace
permanently over its memory limit with a byte counter that no longer matches its contents.
That is the eviction race, it is silent, and it is a real bug in CPython today — not a
theoretical one for a future free-threaded build.

**Why per-namespace rather than one global lock?** Not for CPU parallelism; the GIL caps
that. For **latency isolation**: a `KEYS` scan or a policy rebuild in one namespace must not
stall unrelated namespaces. It also removes a single contention point ahead of free-threaded
CPython, where per-namespace locks do become real parallelism.

**Why `RLock` rather than `Lock`?** `mset` and `update_config` legitimately re-enter locked
helpers. Cheap insurance against a self-deadlock that would only appear under load.

### Concurrent reads

**Reads take the lock too.** A reader mutates shared state: the LRU/LFU ordering, the hit
counter, and the lazy expiration of the key it just found. "Reads are safe without a lock" is
false for a cache.

What reads *do* avoid is holding the lock across deserialization. The critical section copies
out the immutable `bytes` reference and decoding happens after release — so the expensive
part of a read is not serialised against other readers.

### Concurrent writes to the same key

Serialised by the namespace lock: last write wins, and the accounting charges for one entry.
`test_concurrent_writes_to_the_same_key_leave_exactly_one_value` runs eight threads writing
the same key 200 times each and then checks the byte counter equals the size of the single
surviving entry.

Readers never see a torn value: entries hold immutable `bytes`, swapped under the lock, so a
reader gets either the whole old payload or the whole new one.

### Preventing eviction races

Admission and eviction happen **inside the same critical section**. There is no window
between "decide to evict" and "insert" for another writer to slip into. Combined with
remove-then-insert for overwrites, a write either completes entirely or not at all.

### Lock ordering

Three locks exist. The rule that keeps them deadlock-free:

```
NamespaceRegistry._lock  →  MemoryManager._reclaim_lock  →  CacheStore._lock
```

Acquire only in that order. Concretely: **a store never calls the registry or the memory
manager while holding its own lock.** The memory manager reads each store's byte counter
without taking its lock (an `int` read is atomic in CPython) — a slightly smudged instant
across namespaces, which is the right trade for a threshold check that would otherwise
serialise the whole service on every write.

### Single-flight is a separate, per-event-loop mechanism

`SingleFlight` deliberately has **no lock**. The check-and-insert into its dictionary contains
no `await`, and an asyncio task cannot be pre-empted between statements without one, so the
sequence is already atomic with respect to every other task on that loop. Adding a lock would
be overhead that implies a race that does not exist.

It guards duplicated *outbound* work, which is inherently per-loop; the store's `threading`
lock guards cache state. Two different problems, two different mechanisms.

### How this is verified

`CacheStore.verify_integrity()` states all the invariants — byte counter equals the sum of
entry sizes, the policy index and the data dict hold the same keys, the volatile counter
matches reality, no limit is exceeded. `tests/unit/test_concurrency.py` runs eight threads
through mixed sets/gets/deletes/scans/policy-rebuilds/flushes with a barrier for maximum
contention, then asserts the invariants still hold. That is the check that would fail if the
locking were wrong.

---

## 5. Namespace isolation

Isolation is **structural, not conventional**. Each namespace is a separate `CacheStore` with
its own dict, eviction index, expiry index, lock, counters and memory budget. There is no
shared keyspace and no key prefixing, so there is no code path by which one namespace can
read, evict or account for another's data.

`sessions/user:1` and `profiles/user:1` are unrelated objects. A namespace hammered until it
thrashes cannot touch a quiet neighbour's hit rate.
(`test_memory_pressure_in_one_namespace_never_evicts_from_another`)

**Reads and writes resolve namespaces differently, on purpose:**

* Writes may auto-create (the specified API is `PUT /cache/{namespace}/{key}` with no create
  step). Disable with `CACHE_AUTO_CREATE_NAMESPACES=false`.
* **Reads never create.** A `GET` against a typo'd namespace is a clean miss. Otherwise every
  typo permanently adds an empty namespace to the registry, the namespace list, and every
  dashboard.

Reconfiguration is a frozen config object swapped under the store's lock, so an in-flight
operation can never observe half a config change. Tightened limits are enforced
**immediately** — lowering `max_memory_bytes` evicts before the response returns, because a
limit enforced "at some point later" is not a limit.

Changing the policy rebuilds the index over existing keys, ordered by last access.
**Frequency history is lost when switching to LFU**: a non-LFU index carries none, and
tracking frequency in every policy all the time would make four policies pay for a feature
they do not use.

---

## 6. Cache patterns

### Get-or-Set (cache-aside)

Exposed as `POST /cache/{ns}/_get_or_set`, and the read plus conditional write are one atomic
operation. A client-side `GET`-then-`PUT` cannot promise this: two clients racing on a cold
key both miss, both compute, and the second write clobbers the first — which matters as soon
as the fallback is expensive or has side effects. Here exactly one caller stores, and the
loser is told `computed: false`.

A get-or-set that computed **counts as a miss**. Hiding it would flatter the hit rate.

### Refresh-ahead

When remaining TTL drops below `max(ttl × refresh_ahead_ratio, refresh_ahead_min_seconds)`,
the read still returns immediately with the current value and flags
`refresh_ahead: true` (also as an `X-Cache-Refresh-Ahead` header). If the namespace has an
`origin_url`, a background task refreshes it; if not, the flag lets the client do it.

The window is a *fraction of the entry's own TTL*, so a one-hour entry gets a proportionally
larger warning than a ten-second one.

Two details that are easy to miss:

* **The refresh writes with the entry's original TTL.** Using the namespace default would
  silently change the entry's lifetime — and with no default configured, the refresh would
  turn an expiring key into a permanent one, which then stops being refreshed at all.
* **A failed refresh changes nothing.** It runs detached from any request and the entry it
  would have replaced is still there and still valid, so failure degrades to "it expires
  normally". It never becomes an unhandled task exception or a deleted entry. It is retried
  on the next read inside the window.

### Serving stale while revalidating

Refresh-ahead alone acts *before* expiry, so clients never see stale data. To genuinely
"return the stale value while refreshing", set `stale_while_revalidate_seconds`: past its TTL
but inside that grace window, an entry is served with `stale: true`, counted as a hit and as a
`stale_hit`, and a refresh is triggered. Default 0, so plain TTL semantics hold unless asked
for.

### Stampede protection

This is the incident a cache actually causes in production. A popular key expires; 500
concurrent requests all miss; all 500 hit the origin, which falls over precisely because the
cache had been doing its job until a millisecond ago. Naive cache-aside has this built in.

`SingleFlight` collapses concurrent work on the same key into one execution — 100 concurrent
misses become one origin call and one write, and all 100 callers get that value. It also
guards refresh-ahead, so a hot key in its refresh window does not become its own stampede.

Honest limitation: it deduplicates *within one event loop*. N uvicorn workers means at most N
origin calls, not one. Cross-process coalescing needs a distributed lock, which is a network
round trip on the hot path — the wrong trade at this tier.

`asyncio.Event` plus a result box is used rather than a shared `Future`, because a Future
whose exception nobody retrieves logs a "never retrieved" warning at GC time — exactly what
happens when a background refresh fails with no waiters attached.

---

## 7. API design

**Keys use `{key:path}`** so `user:1/profile` works without double-encoding. A `:path`
converter is greedy, so every underscore-prefixed operation is declared *before* the
catch-all in `routes/cache.py`; reordering that module silently breaks the bulk endpoints.

The documented consequence: `GET /cache/{ns}/_keys` is the scan endpoint, so a key with that
exact name is not readable through the single-key path. It remains writable and readable via
`_mget`. Stated in the README rather than hidden.

**Multi-key operations put the key in the body**, not in a path suffix. With a greedy key,
`/cache/ns/a/b/_ttl` is genuinely ambiguous between key `a/b` + operation `_ttl` and key
`a/b/_ttl`. So EXPIRE is `PATCH` on the key itself, TTL comes back from `GET`/`HEAD`, and
get-or-set takes its key in the body. No suffix routes exist.

**`extra="forbid"` on every request body.** Sending `ttl` instead of `ttl_seconds` fails with
422 rather than silently storing a permanent entry while the caller believes they set 30
seconds — a data-lifetime bug that surfaces days later.

**TTL sentinels.** `null`/omitted = namespace default; `-1` = never expires (needed because
`null` is already taken, so a namespace with a default TTL would otherwise have no way to
store a permanent key); `0` = **rejected**, because nobody writes a value intending it to be
immediately unreadable, so it is a caller bug — usually an uninitialised variable. An absurdly
large TTL is rejected for the same reason (milliseconds passed where seconds were expected).

**A stored `null` is not a miss.** `mget` reports `found` separately, and `GET` distinguishes
by status code. Collapsing the two is the classic cache-aside bug: the caller recomputes an
expensive value on every request because the answer happens to be null.

**`KEYS` pagination is SCAN-like and says so.** A page is internally consistent, but the
cursor is a position in an insertion-ordered dict, so concurrent writes shift it and a full
walk may miss or repeat a key. Redis avoids this with a reverse-binary cursor over hash
buckets, which needs access to the table's bucket layout that Python's dict does not expose.
For a keyspace whose entries can be evicted mid-scan anyway, best-effort is the honest
contract. `scanned` is returned so "no matches on this page" is distinguishable from "end of
namespace".

**Liveness and readiness are separate.** Liveness restarts the process and therefore checks
nothing external — a liveness probe that goes red under load gets the instance killed exactly
when capacity is scarce. Readiness drains the instance and *does* check that the janitor is
sweeping: an instance whose active expiration has stopped is no longer memory-bounded and will
keep serving correct answers right up until it OOMs.

**Statistics semantics, chosen and documented rather than accidental:** only value reads
(`GET`, `MGET`, get-or-set) move hit/miss. `EXISTS`, `TTL` and `KEYS` do not, because
`hit_rate` answers "how often did the cache save a trip to the origin" and a metadata probe
never saves one. (Redis counts `EXISTS` in `keyspace_hits`; this service does not.) They *do*
count towards `ops_per_second`, which measures load.

Evictions are broken down by cause because the three demand different responses:
`ttl_expired` is the cache working as designed, `memory_pressure` means live data is being
thrown away, `max_keys` means the key-count cap bound first and is usually a
misconfiguration.

---

## 8. Where the obvious (and AI-suggested) implementation is wrong

The task says it is looking for the ability to recognise subtly incorrect advice. These are
the places where the first-draft answer is plausible and broken, each with a test that fails
if the naive version is restored:

1. **`time.time()` for TTL.** Breaks on any clock adjustment. → `time.monotonic()`.
2. **`fnmatch.fnmatch` for `KEYS`.** It runs both arguments through `os.path.normcase`, which
   lowercases on Windows — so `KEYS user:*` would match `USER:1` on one platform and not on
   another, for keys that have no filesystem semantics at all. → `fnmatch.translate` + `re`.
3. **Evict until the new entry fits.** Empties the namespace for a write that can never
   succeed. → reject oversized entries first.
4. **Lazy LFU decay.** Only decays keys that are accessed, i.e. never the eviction
   candidates, so it protects exactly what it should demote. → active periodic halving.
5. **`sys.getsizeof` for value size.** Shallow; under-reports nested containers by orders of
   magnitude. → measure the serialized form.
6. **Storing the decoded object.** Caller and cache share a reference; mutating either
   corrupts the other. → store immutable bytes.
7. **Deleting the key from the expiry heap on overwrite.** O(n), so it gets skipped — and
   without version validation the stale record then deletes the *new* entry. → tombstones +
   `version`.
8. **"Reads don't need a lock."** Reads mutate the LRU order, the hit counter and expire keys
   lazily. → reads take the lock, but release it before deserializing.
9. **`json.dumps` defaults.** Emits non-standard `NaN`/`Infinity` that this service would
   accept and then hand to a client that cannot parse it. → `allow_nan=False`, 422.
10. **`asyncio.create_task` without keeping a reference.** asyncio holds tasks weakly, so a
    fire-and-forget refresh can be garbage-collected mid-await and silently vanish. → a
    strong set with a done-callback.
11. **A shared `Future` for single-flight.** Logs "exception was never retrieved" when a
    background refresh fails with no waiters. → `Event` + result box.
12. **Refreshing with the namespace default TTL.** Silently changes the entry's lifetime, or
    makes it permanent and therefore never refreshed again. → carry the original TTL.
13. **Counting a get-or-set that computed as a hit.** Flatters the hit rate. → it is a miss.
14. **Treating a stored `null` as a miss.** Causes permanent recomputation of null answers.
15. **Running the janitor on the event loop.** Turns a mass expiry into a latency spike on
    every unrelated request. → `asyncio.to_thread` with per-pass budgets.

---

## 9. Known limitations, and what I would do next

**This is a single-node service.** The task's architecture diagram is one process with
multiple namespaces, and that is what is built. The naming ("distributed cache") would, at the
next tier, mean: consistent hashing with virtual nodes to route keys across instances, a
replication factor for availability, and invalidation propagation between peers. The engine is
already structured for it — `NamespaceRegistry` is the only thing that maps a name to a store,
so a routing layer slots in above it without touching the eviction or TTL code. I did not
build it, because a half-implemented cluster is worse than an honest single node.

**No persistence.** Deliberate: this is a cache. A cold start is a miss storm, which
single-flight bounds.

**No authentication.** Out of scope for the task; this belongs behind a gateway or needs an
API-key dependency and per-namespace ACLs.

**One process, one event loop.** Multiple uvicorn workers would each hold an independent
cache (not a shared one) and would deduplicate stampedes only within themselves.

**`hit_rate` is lifetime, not windowed.** After a week of uptime a current incident barely
moves it. `ops_per_second` is windowed; hit rate should get the same ring-buffer treatment.

**`KEYS` is O(scanned) under the namespace lock.** Bounded per page, but it is an operator
tool, not something to put on a request path.

**Sizing assumes JSON.** A binary-heavy workload should swap the codec for msgpack — the
`ValueCodec` protocol is the seam.

Next, in priority order: a windowed hit rate; per-namespace quotas in the global memory
manager instead of largest-first; TinyLFU admission (LRU's scan-eviction pathology is its
worst real-world weakness and an admission filter fixes it more cheaply than switching
policy); then the clustering tier.
