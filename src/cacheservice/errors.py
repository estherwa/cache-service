"""Domain errors.

Every error carries the HTTP status and machine-readable code it maps to, so the
API layer needs a single generic exception handler instead of one per error type.
Keeping the mapping next to the error definition means the core stays free of any
``fastapi`` import while still driving correct HTTP semantics.
"""

from __future__ import annotations

from typing import Any


class CacheError(Exception):
    """Base class for every error the cache raises deliberately."""

    code: str = "cache_error"
    http_status: int = 500

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = {k: v for k, v in details.items() if v is not None}

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            body["details"] = self.details
        return {"error": body}


class NamespaceNotFoundError(CacheError):
    code = "namespace_not_found"
    http_status = 404

    def __init__(self, namespace: str) -> None:
        super().__init__(f"namespace {namespace!r} does not exist", namespace=namespace)


class NamespaceExistsError(CacheError):
    code = "namespace_exists"
    http_status = 409

    def __init__(self, namespace: str) -> None:
        super().__init__(f"namespace {namespace!r} already exists", namespace=namespace)


class KeyNotFoundError(CacheError):
    code = "key_not_found"
    http_status = 404

    def __init__(self, namespace: str, key: str) -> None:
        super().__init__(
            f"key {key!r} not found in namespace {namespace!r}", namespace=namespace, key=key
        )


class InvalidNameError(CacheError):
    """A namespace name or cache key violated the accepted character set / length."""

    code = "invalid_name"
    http_status = 422


class UnknownPolicyError(CacheError):
    code = "unknown_eviction_policy"
    http_status = 422

    def __init__(self, policy: str, known: tuple[str, ...]) -> None:
        super().__init__(
            f"unknown eviction policy {policy!r}", policy=policy, supported=list(known)
        )


class InvalidValueError(CacheError):
    """The value could not be serialized (e.g. NaN/Infinity, unsupported type)."""

    code = "invalid_value"
    http_status = 422


class ValueTooLargeError(CacheError):
    """A single entry is larger than what the namespace could ever hold.

    Raised *before* any eviction happens: evicting the whole namespace for a write
    that can never succeed would be a self-inflicted outage.
    """

    code = "value_too_large"
    http_status = 413

    def __init__(self, *, namespace: str, key: str, size_bytes: int, limit_bytes: int) -> None:
        super().__init__(
            f"entry of {size_bytes} bytes exceeds the limit of {limit_bytes} bytes "
            f"for namespace {namespace!r}",
            namespace=namespace,
            key=key,
            size_bytes=size_bytes,
            limit_bytes=limit_bytes,
        )


class InsufficientCapacityError(CacheError):
    """Eviction ran out of candidates and the write still does not fit.

    Should be unreachable (oversized entries are rejected earlier); it exists so a
    latent accounting bug surfaces loudly instead of silently breaking the limit.
    """

    code = "insufficient_capacity"
    http_status = 507

    def __init__(self, *, namespace: str, needed_bytes: int, limit_bytes: int) -> None:
        super().__init__(
            f"could not free {needed_bytes} bytes in namespace {namespace!r}",
            namespace=namespace,
            needed_bytes=needed_bytes,
            limit_bytes=limit_bytes,
        )


class BatchTooLargeError(CacheError):
    """An MSET batch as a whole cannot fit, so it is rejected atomically."""

    code = "batch_too_large"
    http_status = 413

    def __init__(self, *, namespace: str, size_bytes: int, limit_bytes: int, items: int) -> None:
        super().__init__(
            f"batch of {items} items ({size_bytes} bytes) exceeds the limit of "
            f"{limit_bytes} bytes for namespace {namespace!r}",
            namespace=namespace,
            size_bytes=size_bytes,
            limit_bytes=limit_bytes,
            items=items,
        )


class LoaderNotConfiguredError(CacheError):
    code = "loader_not_configured"
    http_status = 409

    def __init__(self, namespace: str) -> None:
        super().__init__(
            f"namespace {namespace!r} has no origin loader configured", namespace=namespace
        )


class LoaderError(CacheError):
    code = "loader_failed"
    http_status = 502
