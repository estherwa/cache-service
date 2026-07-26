"""Measure the real per-entry bookkeeping overhead.

``CACHE_ENTRY_OVERHEAD_BYTES`` decides how much memory the cache charges for everything
*around* the data: the ``Entry`` object, its slot in the namespace dict, its node in the
eviction index, and its record in the expiry heap. Guessing that number makes the memory
limit fiction, so this script measures it.

Method: fill a namespace with entries whose key and payload sizes are known, take a
``tracemalloc`` reading before and after, subtract the data bytes, and divide by the entry
count. Run it per policy, since the index node differs between them.

    python scripts/measure_overhead.py

The default in ``config.py`` is set from the worst case this reports, rounded up.
"""

from __future__ import annotations

import gc
import tracemalloc

from cacheservice.core.clock import SystemClock
from cacheservice.core.codec import JsonCodec
from cacheservice.core.namespace import NamespaceConfig
from cacheservice.core.store import CacheStore

ENTRIES = 50_000
KEY_TEMPLATE = "namespace:entity:{:08d}"
PAYLOAD = "v" * 64


def measure(policy: str, *, with_ttl: bool) -> tuple[int, int]:
    """Return (accounted data bytes per entry, measured overhead bytes per entry)."""
    codec = JsonCodec()
    config = NamespaceConfig(
        eviction_policy=policy,
        max_memory_bytes=1 << 40,  # effectively unlimited: we are measuring, not evicting
        entry_overhead_bytes=0,
    )
    store = CacheStore("measure", config, SystemClock(), codec)

    gc.collect()
    tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]

    for index in range(ENTRIES):
        store.set(KEY_TEMPLATE.format(index), PAYLOAD, ttl_seconds=3600 if with_ttl else None)

    gc.collect()
    used = tracemalloc.get_traced_memory()[0] - baseline
    tracemalloc.stop()

    data_bytes = store.memory_bytes  # key + payload only, overhead configured to 0
    overhead = (used - data_bytes) / ENTRIES
    return round(data_bytes / ENTRIES), round(overhead)


def main() -> None:
    print(f"{ENTRIES:,} entries, {len(KEY_TEMPLATE.format(0))}-byte keys, "
          f"{len(PAYLOAD) + 2}-byte payloads\n")
    print(f"{'policy':<10} {'ttl':<5} {'data/entry':>11} {'overhead/entry':>15}")
    print("-" * 45)
    worst = 0
    for policy in ("lru", "lfu", "fifo", "ttl", "random"):
        for with_ttl in (False, True):
            data, overhead = measure(policy, with_ttl=with_ttl)
            worst = max(worst, overhead)
            print(f"{policy:<10} {str(with_ttl):<5} {data:>11} {overhead:>15}")
    print("-" * 45)
    print(f"\nworst case: {worst} bytes/entry")
    print(f"suggested CACHE_ENTRY_OVERHEAD_BYTES: {((worst // 25) + 1) * 25}")


if __name__ == "__main__":
    main()
