"""Namespace registry — creation, lookup, reconfiguration, deletion.

This is where namespace *isolation* is actually enforced. Every namespace gets its
own ``CacheStore``, and a store has no reference to any other store: separate dict,
separate eviction index, separate lock, separate counters, separate memory budget.
There is no shared keyspace to collide in, so key ``user:1`` in ``sessions`` and key
``user:1`` in ``profiles`` are unrelated objects that cannot evict or overwrite each
other. Isolation is a structural property here, not a key-prefixing convention that
a bug could leak through.

Read vs write lookups are deliberately different operations:

* ``get_or_create`` — write path. May materialise a namespace on first use, because
  requiring a create call before the first PUT is friction the task's API shape
  (``PUT /cache/{namespace}/{key}``) clearly does not intend.
* ``find`` — read path. Never creates. A GET against a typo'd namespace must be a
  clean miss, not a new empty namespace that then shows up in the namespace list and
  in monitoring forever.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from cacheservice.config import Settings
from cacheservice.core.clock import Clock
from cacheservice.core.codec import ValueCodec
from cacheservice.core.namespace import NamespaceConfig, validate_namespace
from cacheservice.core.policies import POLICY_NAMES
from cacheservice.core.store import CacheStore
from cacheservice.errors import (
    NamespaceExistsError,
    NamespaceNotFoundError,
    UnknownPolicyError,
)

logger = logging.getLogger("cacheservice.registry")

#: Config fields a client may change through the API. Everything else is a
#: process-level guard rail and is not remotely tunable, so a single request cannot
#: raise its own value-size ceiling or disable the overhead accounting.
MUTABLE_CONFIG_FIELDS = frozenset(
    {
        "eviction_policy",
        "max_memory_bytes",
        "max_keys",
        "default_ttl_seconds",
        "stale_while_revalidate_seconds",
        "refresh_ahead_ratio",
        "refresh_ahead_min_seconds",
        "origin_url",
        "lfu_initial_freq",
        "lfu_decay_interval_seconds",
    }
)


class NamespaceRegistry:
    """Owns the set of namespaces."""

    def __init__(self, settings: Settings, clock: Clock, codec: ValueCodec) -> None:
        self._settings = settings
        self._clock = clock
        self._codec = codec
        self._stores: dict[str, CacheStore] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------- defaults

    def default_config(self, **overrides: Any) -> NamespaceConfig:
        """Build a namespace config from global defaults plus explicit overrides."""
        settings = self._settings
        base = NamespaceConfig(
            eviction_policy=settings.default_eviction_policy,
            max_memory_bytes=int(settings.default_max_memory_bytes),
            max_keys=settings.default_max_keys,
            default_ttl_seconds=settings.default_ttl_seconds,
            stale_while_revalidate_seconds=settings.default_stale_while_revalidate_seconds,
            refresh_ahead_ratio=settings.refresh_ahead_ratio,
            refresh_ahead_min_seconds=settings.refresh_ahead_min_seconds,
            max_value_bytes=int(settings.max_value_bytes),
            max_key_bytes=settings.max_key_bytes,
            entry_overhead_bytes=settings.entry_overhead_bytes,
            eviction_low_watermark_ratio=settings.eviction_low_watermark_ratio,
            inline_purge_budget=settings.inline_purge_budget,
            rate_window_seconds=settings.rate_window_seconds,
            keys_page_default=settings.keys_page_default,
            keys_page_max=settings.keys_page_max,
            keys_scan_multiplier=settings.keys_scan_multiplier,
            lfu_initial_freq=settings.lfu_initial_freq,
            lfu_max_freq=settings.lfu_max_freq,
            lfu_decay_interval_seconds=settings.lfu_decay_interval_seconds,
            random_seed=settings.random_seed,
        )
        return base.with_overrides(**self._sanitise(overrides))

    @staticmethod
    def _sanitise(overrides: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for name, value in overrides.items():
            if value is None or name not in MUTABLE_CONFIG_FIELDS:
                continue
            if name == "eviction_policy":
                policy = str(value).strip().lower()
                if policy not in POLICY_NAMES:
                    raise UnknownPolicyError(policy, POLICY_NAMES)
                clean[name] = policy
            else:
                clean[name] = value
        return clean

    # ------------------------------------------------------------------ lifecycle

    def create(self, name: str, *, exist_ok: bool = False, **overrides: Any) -> CacheStore:
        """Create a namespace with an explicit configuration."""
        validate_namespace(name)
        config = self.default_config(**overrides)
        with self._lock:
            existing = self._stores.get(name)
            if existing is not None:
                if not exist_ok:
                    raise NamespaceExistsError(name)
                return existing
            store = CacheStore(name, config, self._clock, self._codec)
            self._stores[name] = store
        logger.info(
            "namespace created",
            extra={
                "namespace": name,
                "eviction_policy": config.eviction_policy,
                "max_memory_bytes": config.max_memory_bytes,
            },
        )
        return store

    def get(self, name: str) -> CacheStore:
        """Look up a namespace, raising if it does not exist."""
        store = self.find(name)
        if store is None:
            raise NamespaceNotFoundError(name)
        return store

    def find(self, name: str) -> CacheStore | None:
        """Look up a namespace without ever creating one. Used by all read paths."""
        with self._lock:
            return self._stores.get(name)

    def get_or_create(self, name: str) -> CacheStore:
        """Write-path lookup: materialise the namespace with defaults if allowed."""
        store = self.find(name)
        if store is not None:
            return store
        if not self._settings.auto_create_namespaces:
            raise NamespaceNotFoundError(name)
        return self.create(name, exist_ok=True)

    def delete(self, name: str) -> bool:
        """Remove a namespace and everything in it.

        The store is dropped from the registry first and only then flushed. A request
        that already resolved the store keeps operating on a detached object which is
        no longer reachable by name — it finishes safely and is then garbage
        collected, rather than failing mid-flight.
        """
        with self._lock:
            store = self._stores.pop(name, None)
        if store is None:
            return False
        store.flush()
        logger.info("namespace deleted", extra={"namespace": name})
        return True

    def update(self, name: str, **overrides: Any) -> CacheStore:
        """Reconfigure an existing namespace, applying tightened limits immediately."""
        store = self.get(name)
        clean = self._sanitise(overrides)
        if not clean:
            return store
        with self._lock:
            new_config = store.config.with_overrides(**clean)
            store.update_config(new_config)
        logger.info("namespace reconfigured", extra={"namespace": name, "changes": sorted(clean)})
        return store

    def list(self) -> list[CacheStore]:
        with self._lock:
            return sorted(self._stores.values(), key=lambda store: store.name)

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._stores)

    def __len__(self) -> int:
        with self._lock:
            return len(self._stores)
