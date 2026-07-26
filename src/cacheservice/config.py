"""Configuration.

Every operational knob is here and every one is overridable by environment variable
with the ``CACHE_`` prefix, so the container needs no config file. Byte-valued
settings accept human units (``CACHE_DEFAULT_MAX_MEMORY_BYTES=64MiB``) because a
docker-compose file full of ``67108864`` is a review hazard.

Defaults are deliberately small enough that the limits are exercised in a demo run
rather than being theoretical.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import ByteSize, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cacheservice.core.policies import POLICY_NAMES

Ratio = Annotated[float, Field(gt=0.0, le=1.0)]


class Settings(BaseSettings):
    """Service-wide settings and per-namespace defaults."""

    model_config = SettingsConfigDict(
        env_prefix="CACHE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------- server
    host: str = "0.0.0.0"  # noqa: S104 - containerised service must bind all interfaces
    port: int = Field(default=8000, ge=1, le=65535)

    # ------------------------------------------------------------------ logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "text"] = "json"
    log_access: bool = True

    # -------------------------------------------------------- namespace defaults
    default_eviction_policy: str = "lru"
    default_max_memory_bytes: ByteSize = ByteSize(64 * 1024 * 1024)
    default_max_keys: int | None = Field(default=None, ge=1)
    default_ttl_seconds: float | None = Field(default=None, gt=0)
    default_stale_while_revalidate_seconds: float = Field(default=0.0, ge=0)
    auto_create_namespaces: bool = True

    # ---------------------------------------------------------- memory accounting
    global_max_memory_bytes: ByteSize | None = None
    entry_overhead_bytes: int = Field(default=400, ge=0)
    """Bytes charged per entry for bookkeeping (Entry object, dict slot, index node,
    expiry record). Not a guess: ``scripts/measure_overhead.py`` measures 356-569 bytes
    depending on policy and whether the entry carries a TTL. See DECISIONS.md."""
    max_value_bytes: ByteSize = ByteSize(1024 * 1024)
    max_key_bytes: int = Field(default=512, ge=1)
    eviction_low_watermark_ratio: Ratio = 0.95
    """Eviction frees down to this fraction of the limit instead of stopping at the
    limit itself, so a hot namespace evicts in batches rather than once per write."""

    # ------------------------------------------------------------- TTL / janitor
    janitor_enabled: bool = True
    janitor_interval_seconds: float = Field(default=0.5, gt=0)
    janitor_expiry_budget: int = Field(default=5_000, ge=1)
    """Max keys one janitor pass reclaims per namespace, bounding lock hold time."""
    inline_purge_budget: int = Field(default=64, ge=0)
    """Max expired keys reclaimed inline during a write, before making room."""

    # ----------------------------------------------------------------- LFU aging
    lfu_initial_freq: int = Field(default=1, ge=1)
    lfu_max_freq: int = Field(default=65_535, ge=2)
    lfu_decay_interval_seconds: float = Field(default=60.0, ge=0)
    """0 disables aging (pure LFU)."""

    # ------------------------------------------------------------ refresh-ahead
    refresh_ahead_ratio: float = Field(default=0.2, ge=0, le=1)
    """Flag an entry for refresh once remaining TTL drops below this fraction of the
    TTL it was written with. 0 disables refresh-ahead."""
    refresh_ahead_min_seconds: float = Field(default=0.0, ge=0)
    """Absolute floor for the refresh window, for entries with very short TTLs."""
    origin_timeout_seconds: float = Field(default=2.0, gt=0)

    # ------------------------------------------------------------- key listing
    keys_page_default: int = Field(default=100, ge=1)
    keys_page_max: int = Field(default=1_000, ge=1)
    keys_scan_multiplier: int = Field(default=10, ge=1)
    """How many positions a single page may scan, relative to the page size. Bounds
    the lock hold time when a pattern matches almost nothing."""

    # -------------------------------------------------------------------- stats
    rate_window_seconds: int = Field(default=60, ge=1)
    random_seed: int | None = None

    @field_validator("default_eviction_policy")
    @classmethod
    def _known_policy(cls, value: str) -> str:
        normalised = value.strip().lower()
        if normalised not in POLICY_NAMES:
            raise ValueError(
                f"unknown eviction policy {value!r}; supported: {', '.join(POLICY_NAMES)}"
            )
        return normalised

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value


def get_settings() -> Settings:
    """Load settings from the environment. Used by the uvicorn entrypoint."""
    return Settings()
