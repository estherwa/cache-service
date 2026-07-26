"""Health, readiness, aggregate statistics and Prometheus metrics.

Liveness and readiness are separate endpoints because they answer different questions
and the orchestrator does different things with the answers.

* **Liveness** — "is this process functioning?" Restart on failure. It must not depend
  on anything external, and it must not fail for load: a liveness probe that goes red
  under pressure gets the instance killed exactly when capacity is scarce.
* **Readiness** — "should this instance receive traffic?" Remove from the load balancer
  on failure. Here it checks that the janitor is actually sweeping, because an instance
  whose active expiration has stopped is no longer memory-bounded. It will keep serving
  correct answers right up to the point where it OOMs, so it should be drained first.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Response, status
from fastapi.responses import PlainTextResponse

from cacheservice import __version__
from cacheservice.api.deps import get_janitor, get_service
from cacheservice.core.janitor import Janitor
from cacheservice.core.service import CacheService

router = APIRouter(tags=["observability"])

ServiceDep = Annotated[CacheService, Depends(get_service)]
JanitorDep = Annotated[Janitor, Depends(get_janitor)]


@router.get("/health/live", summary="Liveness probe")
async def liveness() -> dict[str, Any]:
    """Always 200 while the process can serve requests.

    Intentionally checks nothing else. Coupling liveness to cache state would turn a
    recoverable condition into a restart loop.
    """
    return {"status": "alive", "version": __version__}


@router.get("/health/ready", summary="Readiness probe")
async def readiness(
    service: ServiceDep, janitor: JanitorDep, response: Response
) -> dict[str, Any]:
    """200 when this instance should receive traffic, 503 when it should be drained.

    Fails if active expiration has stopped while enabled: memory is then unbounded, so
    the instance is heading for an OOM even though every individual response is still
    correct.
    """
    janitor_health = janitor.health()
    ready = bool(janitor_health["healthy"])
    checks = {
        "janitor": janitor_health,
        "namespaces": len(service.registry),
    }
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ready" if ready else "not_ready", "version": __version__, "checks": checks}


@router.get("/stats", summary="Aggregate statistics across all namespaces")
async def global_stats(service: ServiceDep, janitor: JanitorDep) -> dict[str, Any]:
    """Service-wide totals, global memory accounting and background-work counters."""
    return {**service.global_stats(), "janitor": janitor.health()}


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


@router.get(
    "/metrics",
    response_class=PlainTextResponse,
    summary="Prometheus exposition of cache metrics",
)
async def metrics(service: ServiceDep, janitor: JanitorDep) -> PlainTextResponse:
    """Prometheus text format, hand-rolled rather than pulled in as a dependency.

    The exposition format is a dozen lines of string building; adding a client library
    for it would mean a second, parallel metrics registry alongside the counters the
    cache already maintains exactly. Every value here is read from the same snapshot the
    stats endpoints serve, so the two can never disagree.
    """
    stats = service.global_stats()
    lines: list[str] = []

    def gauge(name: str, help_text: str, value: float, labels: str = "") -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} gauge")
        lines.append(f"{name}{labels} {value}")

    per_namespace: list[dict[str, Any]] = stats["namespaces_detail"]

    lines.append("# HELP cache_namespaces Number of namespaces")
    lines.append("# TYPE cache_namespaces gauge")
    lines.append(f"cache_namespaces {stats['namespaces']}")

    metric_specs = [
        ("cache_keys", "Resident keys", "keys", "gauge"),
        ("cache_memory_bytes", "Accounted memory usage in bytes", "memory_bytes", "gauge"),
        (
            "cache_memory_limit_bytes",
            "Configured memory limit in bytes",
            "memory_limit_bytes",
            "gauge",
        ),
        ("cache_hits_total", "Cache read hits", "hit_count", "counter"),
        ("cache_misses_total", "Cache read misses", "miss_count", "counter"),
        ("cache_sets_total", "Write operations", "set_count", "counter"),
        ("cache_deletes_total", "Delete operations", "delete_count", "counter"),
        ("cache_hit_ratio", "Hits divided by lookups", "hit_rate", "gauge"),
        ("cache_ops_per_second", "Operations per second, sliding window", "ops_per_second", "gauge"),
    ]
    for name, help_text, field, kind in metric_specs:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        for item in per_namespace:
            labels = f'{{namespace="{_escape_label(item["namespace"])}"}}'
            lines.append(f"{name}{labels} {item[field]}")

    lines.append("# HELP cache_evictions_total Evictions by reason")
    lines.append("# TYPE cache_evictions_total counter")
    for item in per_namespace:
        namespace = _escape_label(item["namespace"])
        for reason, count in item["evictions"].items():
            lines.append(
                f'cache_evictions_total{{namespace="{namespace}",reason="{reason}"}} {count}'
            )

    gauge("cache_total_memory_bytes", "Memory across all namespaces", stats["total_memory_bytes"])
    if stats["global_memory_limit_bytes"] is not None:
        gauge(
            "cache_global_memory_limit_bytes",
            "Global memory cap",
            stats["global_memory_limit_bytes"],
        )
    gauge("cache_janitor_passes_total", "Maintenance passes completed", janitor.health()["passes"])
    gauge("cache_janitor_errors_total", "Maintenance passes that raised", janitor.health()["errors"])
    gauge("cache_janitor_healthy", "1 when active expiration is running", int(janitor.is_healthy()))
    gauge(
        "cache_single_flight_deduplicated_total",
        "Origin calls avoided by request coalescing",
        stats["single_flight"]["deduplicated"],
    )

    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
