"""Namespace configuration and name/key validation.

``NamespaceConfig`` is the complete contract for one namespace: every limit the store
enforces is on this object, so the store never reaches back into global settings. The
registry is what turns process-wide defaults into a concrete per-namespace config.

It is frozen. Reconfiguring a namespace builds a new config and swaps it in under the
store's lock, which means an in-flight operation can never observe half of a config
change (e.g. the new memory limit but the old watermark).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

from cacheservice.core.policies import PolicyOptions
from cacheservice.errors import InvalidNameError

_NAMESPACE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

MAX_PATTERN_LENGTH = 256
MAX_PATTERN_WILDCARDS = 16

#: ``ttl_seconds`` value meaning "store this entry without an expiry", needed because
#: ``None`` already means "fall back to the namespace default TTL".
NO_EXPIRY = -1.0


def validate_namespace(name: str) -> str:
    """Check a namespace name against the accepted character set."""
    if not _NAMESPACE_RE.match(name):
        raise InvalidNameError(
            "namespace names must be 1-64 characters of [A-Za-z0-9_.:-] and start "
            "with a letter or digit",
            namespace=name,
        )
    return name


def validate_key(key: str, max_key_bytes: int) -> str:
    """Check a cache key.

    Control characters are rejected because keys are echoed into structured logs and
    error bodies; a key containing a newline could forge log records. The limit is in
    *bytes* rather than characters since that is what the memory accounting charges
    for.
    """
    if not key:
        raise InvalidNameError("key must not be empty")
    if _CONTROL_CHARS.search(key):
        raise InvalidNameError("key must not contain control characters", key=key[:64])
    encoded_length = len(key.encode("utf-8"))
    if encoded_length > max_key_bytes:
        raise InvalidNameError(
            f"key is {encoded_length} bytes, limit is {max_key_bytes}",
            key=key[:64],
            key_bytes=encoded_length,
            limit_bytes=max_key_bytes,
        )
    return key


def validate_pattern(pattern: str) -> str:
    """Bound glob patterns.

    ``fnmatch`` patterns compile to regexes, and a pattern like ``*a*a*a*a*a*b`` makes
    that regex backtrack exponentially. Capping length and wildcard count turns a
    potential CPU-exhaustion request into a 422.
    """
    if len(pattern) > MAX_PATTERN_LENGTH:
        raise InvalidNameError(
            f"pattern longer than {MAX_PATTERN_LENGTH} characters", length=len(pattern)
        )
    wildcards = pattern.count("*") + pattern.count("?")
    if wildcards > MAX_PATTERN_WILDCARDS:
        raise InvalidNameError(
            f"pattern uses more than {MAX_PATTERN_WILDCARDS} wildcards", wildcards=wildcards
        )
    return pattern


@dataclass(frozen=True, slots=True)
class NamespaceConfig:
    """Everything one namespace needs to enforce its own limits."""

    eviction_policy: str = "lru"
    max_memory_bytes: int = 64 * 1024 * 1024
    max_keys: int | None = None
    default_ttl_seconds: float | None = None
    stale_while_revalidate_seconds: float = 0.0
    refresh_ahead_ratio: float = 0.2
    refresh_ahead_min_seconds: float = 0.0
    origin_url: str | None = None

    # Guard rails, defaulted from global settings by the registry.
    max_value_bytes: int = 1024 * 1024
    max_key_bytes: int = 512
    entry_overhead_bytes: int = 200
    eviction_low_watermark_ratio: float = 0.95
    inline_purge_budget: int = 64
    rate_window_seconds: int = 60
    keys_page_default: int = 100
    keys_page_max: int = 1_000
    keys_scan_multiplier: int = 10

    # Policy tunables.
    lfu_initial_freq: int = 1
    lfu_max_freq: int = 65_535
    lfu_decay_interval_seconds: float = 60.0
    random_seed: int | None = None

    def policy_options(self) -> PolicyOptions:
        return PolicyOptions(
            lfu_initial_freq=self.lfu_initial_freq,
            lfu_max_freq=self.lfu_max_freq,
            lfu_decay_interval_seconds=self.lfu_decay_interval_seconds,
            random_seed=self.random_seed,
        )

    def low_watermark_bytes(self) -> int:
        """Usage level eviction frees down to, so writes evict in batches."""
        return int(self.max_memory_bytes * self.eviction_low_watermark_ratio)

    def with_overrides(self, **overrides: Any) -> NamespaceConfig:
        clean = {k: v for k, v in overrides.items() if v is not None}
        return replace(self, **clean)

    def as_dict(self) -> dict[str, Any]:
        """The operationally meaningful subset, for API responses."""
        return {
            "eviction_policy": self.eviction_policy,
            "max_memory_bytes": self.max_memory_bytes,
            "max_keys": self.max_keys,
            "default_ttl_seconds": self.default_ttl_seconds,
            "stale_while_revalidate_seconds": self.stale_while_revalidate_seconds,
            "refresh_ahead_ratio": self.refresh_ahead_ratio,
            "refresh_ahead_min_seconds": self.refresh_ahead_min_seconds,
            "origin_url": self.origin_url,
            "max_value_bytes": self.max_value_bytes,
            "eviction_low_watermark_ratio": self.eviction_low_watermark_ratio,
            "lfu_decay_interval_seconds": self.lfu_decay_interval_seconds,
        }
