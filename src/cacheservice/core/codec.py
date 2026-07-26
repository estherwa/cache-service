"""Value serialization and entry size accounting.

The codec is the single place that decides "how many bytes does this cost?", which
is what makes the memory limit meaningful. It is a protocol so an embedder can swap
JSON for msgpack/pickle without touching the store.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from cacheservice.errors import InvalidValueError


class ValueCodec(Protocol):
    """Turns API values into bytes and back."""

    name: str

    def encode(self, value: Any) -> bytes: ...

    def decode(self, payload: bytes) -> Any: ...


class JsonCodec:
    """Compact, canonical-ish JSON.

    ``allow_nan=False`` is deliberate: Python's ``json`` module happily emits the
    non-standard ``NaN`` / ``Infinity`` literals, which then round-trip through this
    service but blow up in a strict JSON client (Go, Java, most JS parsers). We
    reject them at the door with a 422 instead of storing a payload we cannot hand
    back safely.

    Object keys are *not* sorted: preserving the client's key order means a value
    reads back exactly as it was written. The cost is that two semantically equal
    objects with different key order have different byte sizes, which is fine —
    size is a property of the stored representation, not of the abstract value.
    """

    name = "json"
    __slots__ = ()

    def encode(self, value: Any) -> bytes:
        try:
            return json.dumps(
                value,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        except ValueError as exc:  # NaN / Infinity / circular reference
            raise InvalidValueError(
                "value is not representable as strict JSON", reason=str(exc)
            ) from exc
        except TypeError as exc:  # unsupported object type
            raise InvalidValueError("value type is not JSON-serializable", reason=str(exc)) from exc

    def decode(self, payload: bytes) -> Any:
        return json.loads(payload)


def entry_size(key: str, payload: bytes, overhead_bytes: int) -> int:
    """Accounted cost of one entry: key bytes + payload bytes + fixed overhead.

    ``overhead_bytes`` covers everything the cache spends *around* the data: the
    ``Entry`` object itself, its slot in the namespace dict, its node in the policy
    index, and (for volatile keys) its record in the expiry heap. It is a single
    configurable constant rather than a per-entry measurement because measuring real
    heap usage per write (``tracemalloc``/``getsizeof`` traversal) would cost more
    than the write itself. ``scripts/measure_overhead.py`` measures the true value
    empirically so the default is evidence-based rather than a guess.
    """
    return len(key.encode("utf-8")) + len(payload) + overhead_bytes
