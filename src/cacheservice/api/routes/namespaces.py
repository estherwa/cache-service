"""Namespace lifecycle and statistics."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, status

from cacheservice.api.deps import get_service
from cacheservice.api.schemas import (
    ErrorResponse,
    NamespaceCreateRequest,
    NamespaceUpdateRequest,
)
from cacheservice.core.service import CacheService

router = APIRouter(prefix="/namespaces", tags=["namespaces"])

ServiceDep = Annotated[CacheService, Depends(get_service)]
NamespacePath = Annotated[str, Path(description="Namespace name", examples=["sessions"])]

STATS_EXAMPLE = {
    "namespace": "sessions",
    "keys": 15420,
    "memory_bytes": 52428800,
    "memory_limit_bytes": 104857600,
    "memory_utilization": 0.5,
    "hit_count": 1548930,
    "miss_count": 234521,
    "hit_rate": 0.868,
    "evictions": {"ttl_expired": 12340, "memory_pressure": 5420, "max_keys": 0},
    "expirations": {"lazy": 8100, "active": 4240},
    "ops_per_second": 1832.4,
    "eviction_policy": "lru",
}

STATS_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {"content": {"application/json": {"example": STATS_EXAMPLE}}},
    404: {"model": ErrorResponse, "description": "Namespace not found"},
}


def _describe(service: CacheService, name: str) -> dict[str, Any]:
    store = service.registry.get(name)
    return {
        "name": store.name,
        "config": store.config.as_dict(),
        "stats": store.stats_snapshot(),
    }


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    summary="Create a namespace with an explicit configuration",
    responses={
        409: {"model": ErrorResponse, "description": "Namespace already exists"},
        422: {"model": ErrorResponse, "description": "Invalid name or eviction policy"},
    },
)
async def create_namespace(body: NamespaceCreateRequest, service: ServiceDep) -> dict[str, Any]:
    """Create a namespace.

    Explicit creation is how a namespace gets a non-default eviction policy, memory
    budget or default TTL. Writing to an unknown namespace also creates one (with
    defaults) unless `CACHE_AUTO_CREATE_NAMESPACES=false`; this endpoint is the way to
    choose the configuration up front instead of inheriting it.

    Only fields that make sense per namespace are accepted. Process-level guard rails
    (maximum value size, per-entry overhead accounting) are deliberately not remotely
    tunable, so one request cannot raise its own limits.
    """
    overrides = body.model_dump(exclude={"name"}, exclude_none=True)
    service.registry.create(body.name, **overrides)
    return _describe(service, body.name)


@router.get("", summary="List namespaces with their configuration and statistics")
async def list_namespaces(service: ServiceDep) -> dict[str, Any]:
    stores = service.registry.list()
    return {
        "namespaces": [
            {"name": store.name, "config": store.config.as_dict(), "stats": store.stats_snapshot()}
            for store in stores
        ],
        "count": len(stores),
    }


@router.get(
    "/{namespace}",
    summary="Namespace configuration, statistics and eviction-index state",
    responses={404: {"model": ErrorResponse, "description": "Namespace not found"}},
)
async def get_namespace(namespace: NamespacePath, service: ServiceDep) -> dict[str, Any]:
    """Full detail for one namespace, including the policy's internal state.

    `stats.policy_state` exposes what the eviction index currently believes — the LFU
    frequency-bucket histogram, the LRU/FIFO tracked-key count, the TTL heap's tombstone
    load. That is the difference between "the cache is evicting too much" and knowing
    *why*.
    """
    return _describe(service, namespace)


@router.patch(
    "/{namespace}",
    summary="Reconfigure a namespace",
    responses={
        404: {"model": ErrorResponse, "description": "Namespace not found"},
        422: {"model": ErrorResponse, "description": "Invalid eviction policy"},
    },
)
async def update_namespace(
    namespace: NamespacePath, body: NamespaceUpdateRequest, service: ServiceDep
) -> dict[str, Any]:
    """Change a namespace's configuration in place.

    Tightened limits are enforced immediately: lowering `max_memory_bytes` evicts down to
    the new budget before returning, rather than leaving the namespace over its stated
    limit until the next write happens to arrive.

    Changing `eviction_policy` rebuilds the eviction index over the existing keys,
    ordered by last access. Frequency history cannot be reconstructed from a non-LFU
    index, so switching *to* LFU restarts every counter — see DECISIONS.md.
    """
    overrides = body.model_dump(exclude_none=True)
    service.registry.update(namespace, **overrides)
    return _describe(service, namespace)


@router.delete(
    "/{namespace}",
    summary="Delete a namespace and every key in it",
    responses={404: {"model": ErrorResponse, "description": "Namespace not found"}},
)
async def delete_namespace(namespace: NamespacePath, service: ServiceDep) -> dict[str, Any]:
    store = service.registry.get(namespace)  # 404 rather than a silent no-op
    keys = store.key_count
    service.registry.delete(namespace)
    return {"deleted": True, "namespace": namespace, "keys_removed": keys}


@router.post(
    "/{namespace}/_flush",
    summary="Remove every key but keep the configuration",
    responses={404: {"model": ErrorResponse, "description": "Namespace not found"}},
)
async def flush_namespace(namespace: NamespacePath, service: ServiceDep) -> dict[str, Any]:
    """Empty a namespace.

    Lifetime counters survive on purpose. Hit rate describes the workload, and zeroing it
    during an incident would erase the history the operator is looking at when they
    decide to flush.
    """
    removed = await service.flush(namespace)
    return {"flushed": True, "namespace": namespace, "keys_removed": removed}


@router.get(
    "/{namespace}/stats",
    summary="Namespace statistics",
    responses=STATS_RESPONSES,
)
async def namespace_stats(namespace: NamespacePath, service: ServiceDep) -> dict[str, Any]:
    """Exact statistics for one namespace.

    Due expirations are reclaimed before the numbers are taken, so `keys` and
    `memory_bytes` are exact rather than "right once the janitor catches up". Reporting
    keys the cache would refuse to serve is worse than useless during an incident.

    `evictions` is broken down by cause: `ttl_expired` means entries reached their TTL,
    `memory_pressure` means live entries were dropped to stay inside the budget, and
    `max_keys` means the key-count cap was hit. Those three call for very different
    responses.
    """
    return service.namespace_stats(namespace)
