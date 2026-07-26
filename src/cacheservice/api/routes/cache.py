"""Cache key operations.

Route ordering is load-bearing
------------------------------
Single-key routes use ``{key:path}`` so that keys containing ``/`` (``user:1/profile``,
an S3-style path) work without the client having to double-encode. A ``:path`` converter
is greedy and matches slashes, so it would also swallow ``/_mget`` and ``/_keys``.
FastAPI matches in declaration order, so every underscore-prefixed operation is declared
*before* the catch-all. Reordering this module silently breaks the bulk endpoints, hence
this comment.

The consequence, stated rather than hidden: a key named exactly ``_keys`` cannot be read
through ``GET /cache/{ns}/{key}``, because that path is claimed by the scan endpoint. It
can still be written, read via ``_mget`` and deleted, and no other reserved token
shadows a method that keys use.

Multi-key operations put the key in the *body* rather than in a path suffix for the same
reason: with a greedy key, ``/cache/ns/a/b/_ttl`` is genuinely ambiguous between the key
``a/b`` plus operation ``_ttl`` and the key ``a/b/_ttl``. EXPIRE is a ``PATCH`` on the
key itself and TTL is returned by ``GET``/``HEAD``, so no suffix routes are needed at all.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Query, Response, status

from cacheservice.api.deps import get_service
from cacheservice.api.schemas import (
    ErrorResponse,
    ExpireRequest,
    ExpireResponse,
    GetOrSetRequest,
    GetOrSetResponse,
    GetResponse,
    KeysResponse,
    MDeleteRequest,
    MDeleteResponse,
    MGetItem,
    MGetRequest,
    MGetResponse,
    MSetRequest,
    MSetResponse,
    SetRequest,
    SetResponse,
    TtlBulkRequest,
    TtlBulkResponse,
    TtlItem,
)
from cacheservice.core.service import CacheService
from cacheservice.errors import KeyNotFoundError

router = APIRouter(prefix="/cache", tags=["cache"])

ServiceDep = Annotated[CacheService, Depends(get_service)]
NamespacePath = Annotated[str, Path(description="Namespace name", examples=["sessions"])]
KeyPath = Annotated[str, Path(description="Cache key; may contain '/'", examples=["user:42"])]

COMMON_ERRORS: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "Key or namespace not found"},
    413: {"model": ErrorResponse, "description": "Entry larger than the namespace limit"},
    422: {"model": ErrorResponse, "description": "Invalid key, TTL or value"},
}


# ============================================================== bulk / scan operations
# Declared first: see the module docstring.


@router.post(
    "/{namespace}/_mget",
    response_model=MGetResponse,
    summary="MGET - read many keys in one call",
)
async def mget(namespace: NamespacePath, body: MGetRequest, service: ServiceDep) -> MGetResponse:
    """Read many keys under a single lock acquisition.

    Each key is counted individually in the hit/miss statistics, so a batch of 10 with
    7 hits moves the hit rate exactly as 10 separate GETs would. `found` distinguishes
    a missing key from a key whose stored value is `null`.
    """
    outcomes = await service.mget(namespace, body.keys)
    results = {
        key: MGetItem(
            value=outcome.value if outcome.found else None,
            found=outcome.found,
            ttl_remaining=outcome.ttl_remaining,
        )
        for key, outcome in outcomes.items()
    }
    found = sum(1 for item in results.values() if item.found)
    return MGetResponse(
        results=results, found_count=found, missing_count=len(results) - found
    )


@router.post(
    "/{namespace}/_mset",
    response_model=MSetResponse,
    summary="MSET - store many keys atomically",
    responses=COMMON_ERRORS,
)
async def mset(namespace: NamespacePath, body: MSetRequest, service: ServiceDep) -> MSetResponse:
    """Store many keys atomically: either every item is written or none is.

    Validation and serialization happen before any state changes, so a malformed item
    anywhere in the batch rejects the whole request. A batch whose combined size exceeds
    the namespace's memory limit is refused with 413 rather than allowed to evict its own
    earlier items.
    """
    items = [(item.key, item.value, item.ttl_seconds) for item in body.items]
    outcomes = await service.mset(namespace, items)
    evicted = [key for outcome in outcomes.values() for key in outcome.evicted_keys]
    return MSetResponse(
        stored={key: outcome.stored for key, outcome in outcomes.items()},
        count=len(outcomes),
        evicted_keys=evicted,
    )


@router.post(
    "/{namespace}/_mdelete",
    response_model=MDeleteResponse,
    summary="Delete many keys",
)
async def mdelete(
    namespace: NamespacePath, body: MDeleteRequest, service: ServiceDep
) -> MDeleteResponse:
    deleted = await service.mdelete(namespace, body.keys)
    return MDeleteResponse(deleted=deleted, count=sum(1 for ok in deleted.values() if ok))


@router.post(
    "/{namespace}/_ttl",
    response_model=TtlBulkResponse,
    summary="TTL - remaining lifetime of many keys",
)
async def ttl_bulk(
    namespace: NamespacePath, body: TtlBulkRequest, service: ServiceDep
) -> TtlBulkResponse:
    """Remaining TTL per key.

    A metadata read: it does not count as a hit or a miss and does not promote keys in
    the eviction ordering, so polling TTLs cannot distort the hit rate or keep a cold key
    alive.
    """
    results = {}
    for key in dict.fromkeys(body.keys):
        outcome = await service.ttl(namespace, key)
        results[key] = TtlItem(
            found=outcome.found,
            ttl_remaining=outcome.ttl_remaining,
            expires_at=outcome.expires_at_iso,
        )
    return TtlBulkResponse(results=results)


@router.post(
    "/{namespace}/_get_or_set",
    response_model=GetOrSetResponse,
    summary="Get-or-Set (cache-aside) with a caller-supplied fallback",
    responses=COMMON_ERRORS,
)
async def get_or_set(
    namespace: NamespacePath, body: GetOrSetRequest, service: ServiceDep
) -> GetOrSetResponse:
    """Return the cached value, or store and return the supplied fallback.

    The read and the conditional write are one atomic operation. Two clients racing on a
    cold key therefore produce exactly one write, and the loser is told `computed: false`
    — which a client-side GET-then-PUT cannot guarantee.
    """
    outcome, computed = await service.get_or_set(namespace, body.key, body.value, body.ttl_seconds)
    return GetOrSetResponse(
        key=body.key,
        value=outcome.value,
        computed=computed,
        ttl_remaining=outcome.ttl_remaining,
        expires_at=outcome.expires_at_iso,
    )


@router.get(
    "/{namespace}/_keys",
    response_model=KeysResponse,
    summary="KEYS - list keys matching a glob pattern, paginated",
)
async def list_keys(
    namespace: NamespacePath,
    service: ServiceDep,
    pattern: Annotated[str, Query(max_length=256, examples=["user:*"])] = "*",
    cursor: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int | None, Query(ge=1, le=1000)] = None,
) -> KeysResponse:
    """Paginated, glob-filtered listing of live keys.

    Matching is case-sensitive on every platform. Expired keys are reclaimed before the
    page is built, so the listing never shows a key that a GET would refuse.

    Pagination is SCAN-like: keep calling with the returned `cursor` until `complete` is
    true. The cursor is a position, so concurrent writes can shift it — a full walk is
    best-effort, which is the honest guarantee for a keyspace whose entries can be
    evicted mid-scan anyway.
    """
    page = await service.keys(namespace, pattern, cursor, limit)
    return KeysResponse(
        keys=page.keys,
        pattern=pattern,
        cursor=page.cursor,
        complete=page.complete,
        scanned=page.scanned,
        total_keys=page.total_keys,
    )


# ================================================================ single-key operations


@router.put(
    "/{namespace}/{key:path}",
    response_model=SetResponse,
    summary="SET - store a value with an optional TTL",
    responses=COMMON_ERRORS,
)
async def set_key(
    namespace: NamespacePath, key: KeyPath, body: SetRequest, service: ServiceDep
) -> SetResponse:
    """Store a value, creating the namespace with defaults if it does not exist.

    Returns `evicted_keys` so a client can see the memory pressure its own write caused
    instead of having to infer it from the statistics endpoint.
    """
    outcome = await service.set(namespace, key, body.value, body.ttl_seconds)
    return SetResponse(
        stored=outcome.stored,
        key=outcome.key,
        expires_at=outcome.expires_at_iso,
        ttl_seconds=outcome.ttl_seconds,
        size_bytes=outcome.size_bytes,
        replaced=outcome.replaced,
        evicted_keys=outcome.evicted_keys,
        evicted_bytes=outcome.evicted_bytes,
    )


@router.get(
    "/{namespace}/{key:path}",
    response_model=GetResponse,
    summary="GET - read a value",
    responses={404: {"model": ErrorResponse, "description": "Missing or expired"}},
)
async def get_key(
    namespace: NamespacePath, key: KeyPath, service: ServiceDep, response: Response
) -> GetResponse:
    """Read a value; 404 if the key is absent or expired.

    Cache metadata is mirrored into response headers (`X-Cache`, `X-Cache-TTL-Remaining`,
    `X-Cache-Refresh-Ahead`) so a proxy or a client can act on it without parsing the
    body.
    """
    outcome = await service.get(namespace, key)
    if not outcome.found:
        raise KeyNotFoundError(namespace, key)
    response.headers["X-Cache"] = "STALE" if outcome.stale else "HIT"
    if outcome.ttl_remaining is not None:
        response.headers["X-Cache-TTL-Remaining"] = f"{outcome.ttl_remaining:.3f}"
    if outcome.refresh_ahead:
        response.headers["X-Cache-Refresh-Ahead"] = "1"
    return GetResponse(
        value=outcome.value,
        ttl_remaining=outcome.ttl_remaining,
        expires_at=outcome.expires_at_iso,
        stale=outcome.stale,
        refresh_ahead=outcome.refresh_ahead,
        size_bytes=outcome.size_bytes,
        hits=outcome.hits,
    )


@router.head(
    "/{namespace}/{key:path}",
    summary="EXISTS - presence check without transferring the value",
)
async def head_key(namespace: NamespacePath, key: KeyPath, service: ServiceDep) -> Response:
    """200 if the key exists and is not expired, 404 otherwise.

    Like the TTL endpoints this is a metadata read: no hit/miss accounting and no
    promotion in the eviction ordering, so health probes cannot skew either.
    """
    outcome = await service.ttl(namespace, key)
    if not outcome.found:
        return Response(status_code=status.HTTP_404_NOT_FOUND)
    headers = {}
    if outcome.ttl_remaining is not None:
        headers["X-Cache-TTL-Remaining"] = f"{outcome.ttl_remaining:.3f}"
    if outcome.expires_at_iso is not None:
        headers["X-Cache-Expires-At"] = outcome.expires_at_iso
    return Response(status_code=status.HTTP_200_OK, headers=headers)


@router.patch(
    "/{namespace}/{key:path}",
    response_model=ExpireResponse,
    summary="EXPIRE - set or clear the TTL of an existing key",
    responses={404: {"model": ErrorResponse, "description": "Missing or expired"}},
)
async def expire_key(
    namespace: NamespacePath, key: KeyPath, body: ExpireRequest, service: ServiceDep
) -> ExpireResponse:
    """Re-date an existing key without rewriting its value.

    A metadata write: it does not count as an access, so it cannot be used to keep a key
    alive under LRU or to inflate its LFU counter. Send `-1` to make the key permanent.
    """
    updated = await service.expire(namespace, key, body.ttl_seconds)
    if not updated:
        raise KeyNotFoundError(namespace, key)
    current = await service.ttl(namespace, key)
    return ExpireResponse(
        updated=True,
        key=key,
        ttl_seconds=current.ttl_remaining,
        expires_at=current.expires_at_iso,
    )


@router.delete(
    "/{namespace}/{key:path}",
    summary="DELETE - remove a key",
)
async def delete_key(
    namespace: NamespacePath, key: KeyPath, service: ServiceDep
) -> dict[str, Any]:
    """Remove a key.

    `deleted` is false when the key was absent or already expired — an expired key is
    reclaimed but reported as absent, and is counted as a TTL expiration rather than a
    delete so the janitor's backlog does not inflate `delete_count`.
    """
    deleted = await service.delete(namespace, key)
    return {"deleted": deleted, "key": key}
