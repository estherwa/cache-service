"""Request and response models.

Two conventions worth calling out:

* ``extra="forbid"`` on every request body. A cache API is easy to typo (``ttl`` for
  ``ttl_seconds``, ``val`` for ``value``), and silently ignoring an unknown field means
  the caller believes they set a TTL that was never applied. Failing with a 422 turns a
  silent data-lifetime bug into an obvious client error.
* Batch sizes are bounded. Every bulk endpoint caps its list, because the work happens
  inside a namespace lock and an unbounded batch is a trivial way to stall a namespace.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cacheservice.core.namespace import NO_EXPIRY
from cacheservice.core.policies import POLICY_NAMES

MAX_BATCH_KEYS = 1_000
MAX_TTL_SECONDS = 10 * 365 * 24 * 3600  # ~10 years; anything larger is a unit mistake


def _validate_ttl(value: float | None) -> float | None:
    """Shared TTL rule.

    ``None`` means "use the namespace default". ``-1`` explicitly means "never
    expires", which is needed because ``None`` is already taken and a namespace with a
    default TTL otherwise has no way to store a permanent key.

    ``0`` is rejected rather than treated as "expire immediately": nobody writes a
    value intending it to be unreadable, so a zero TTL is a caller bug — usually an
    uninitialised variable — and it should surface as one. An absurdly large TTL is
    rejected for the same reason (milliseconds passed where seconds were expected).
    """
    if value is None:
        return None
    if not math.isfinite(value):
        raise ValueError("ttl_seconds must be a finite number")
    if value == NO_EXPIRY:
        return value
    if value <= 0:
        raise ValueError(f"ttl_seconds must be > 0, or exactly {NO_EXPIRY} for no expiry")
    if value > MAX_TTL_SECONDS:
        raise ValueError(f"ttl_seconds must be <= {MAX_TTL_SECONDS}")
    return value


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- single key


class SetRequest(_Body):
    value: Any = Field(
        ...,
        description="Any JSON value. `null` is a legitimate cached value and is stored "
        "as such — it is distinguishable from a miss, which returns 404.",
    )
    ttl_seconds: float | None = Field(
        default=None,
        description="Seconds until expiry. Omit for the namespace default; -1 for no expiry.",
    )

    _check_ttl = field_validator("ttl_seconds")(_validate_ttl)


class SetResponse(BaseModel):
    stored: bool
    key: str
    expires_at: str | None = Field(default=None, description="ISO 8601 UTC, null if permanent")
    ttl_seconds: float | None = None
    size_bytes: int = Field(description="Accounted cost: key + serialized value + overhead")
    replaced: bool = Field(description="True when an existing key was overwritten")
    evicted_keys: list[str] = Field(
        default_factory=list, description="Keys evicted to make room for this write"
    )
    evicted_bytes: int = 0


class GetResponse(BaseModel):
    value: Any = None
    ttl_remaining: float | None = None
    expires_at: str | None = None
    stale: bool = Field(
        default=False,
        description="Served past its TTL from the stale-while-revalidate window",
    )
    refresh_ahead: bool = Field(
        default=False, description="Entry is inside its refresh window; a refresh may be running"
    )
    size_bytes: int = 0
    hits: int = Field(default=0, description="Lifetime hits on this key")


class ExpireRequest(_Body):
    ttl_seconds: float | None = Field(
        default=None, description="New TTL; -1 removes the expiry, null applies the default"
    )

    _check_ttl = field_validator("ttl_seconds")(_validate_ttl)


class ExpireResponse(BaseModel):
    updated: bool
    key: str
    ttl_seconds: float | None = None
    expires_at: str | None = None


class TtlItem(BaseModel):
    found: bool
    ttl_remaining: float | None = None
    expires_at: str | None = None


# -------------------------------------------------------------------------------- bulk


class MGetRequest(_Body):
    keys: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_KEYS)


class MGetItem(BaseModel):
    value: Any = None
    found: bool
    ttl_remaining: float | None = None


class MGetResponse(BaseModel):
    results: dict[str, MGetItem]
    found_count: int
    missing_count: int


class MSetItem(_Body):
    key: str = Field(..., min_length=1)
    value: Any = Field(...)
    ttl_seconds: float | None = None

    _check_ttl = field_validator("ttl_seconds")(_validate_ttl)


class MSetRequest(_Body):
    items: list[MSetItem] = Field(..., min_length=1, max_length=MAX_BATCH_KEYS)


class MSetResponse(BaseModel):
    stored: dict[str, bool]
    count: int
    evicted_keys: list[str] = Field(default_factory=list)


class MDeleteRequest(_Body):
    keys: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_KEYS)


class MDeleteResponse(BaseModel):
    deleted: dict[str, bool]
    count: int = Field(description="Number of keys that existed and were removed")


class TtlBulkRequest(_Body):
    keys: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_KEYS)


class TtlBulkResponse(BaseModel):
    results: dict[str, TtlItem]


class GetOrSetRequest(_Body):
    key: str = Field(
        ...,
        min_length=1,
        description="In the body rather than the path so keys containing '/' stay unambiguous",
    )
    value: Any = Field(..., description="Fallback stored only if the key is absent")
    ttl_seconds: float | None = None

    _check_ttl = field_validator("ttl_seconds")(_validate_ttl)


class GetOrSetResponse(BaseModel):
    key: str
    value: Any = None
    computed: bool = Field(description="True when the fallback was stored (i.e. a cache miss)")
    ttl_remaining: float | None = None
    expires_at: str | None = None


class KeysResponse(BaseModel):
    keys: list[str]
    pattern: str
    cursor: int = Field(description="Pass back to continue; 0 means the walk is finished")
    complete: bool
    scanned: int = Field(description="Positions examined, so an empty page is not ambiguous")
    total_keys: int


# -------------------------------------------------------------------------- namespaces


class NamespaceSettings(_Body):
    """Remotely tunable namespace configuration."""

    eviction_policy: str | None = Field(default=None, examples=list(POLICY_NAMES))
    max_memory_bytes: int | None = Field(default=None, ge=1024)
    max_keys: int | None = Field(default=None, ge=1)
    default_ttl_seconds: float | None = Field(default=None, gt=0)
    stale_while_revalidate_seconds: float | None = Field(default=None, ge=0)
    refresh_ahead_ratio: float | None = Field(default=None, ge=0, le=1)
    refresh_ahead_min_seconds: float | None = Field(default=None, ge=0)
    origin_url: str | None = Field(
        default=None, description="Base URL for refresh-ahead; the key is appended as a path segment"
    )
    lfu_initial_freq: int | None = Field(default=None, ge=1)
    lfu_decay_interval_seconds: float | None = Field(
        default=None, ge=0, description="0 disables LFU aging"
    )

    @field_validator("eviction_policy")
    @classmethod
    def _known_policy(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalised = value.strip().lower()
        if normalised not in POLICY_NAMES:
            raise ValueError(f"eviction_policy must be one of: {', '.join(POLICY_NAMES)}")
        return normalised


class NamespaceCreateRequest(NamespaceSettings):
    name: str = Field(..., min_length=1, max_length=64, examples=["sessions"])


class NamespaceUpdateRequest(NamespaceSettings):
    pass


# ------------------------------------------------------------------------------ errors


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
