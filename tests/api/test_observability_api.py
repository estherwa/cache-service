"""Health, readiness, aggregate stats and Prometheus metrics."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_liveness_is_always_ok(api: TestClient) -> None:
    """Liveness must not depend on cache state; failing it triggers a restart."""
    response = api.get("/health/live")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"
    assert "version" in response.json()


def test_readiness_reports_the_janitor(api: TestClient) -> None:
    response = api.get("/health/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["janitor"]["healthy"] is True


def test_a_disabled_janitor_still_reports_ready(api: TestClient) -> None:
    """Disabling it is a configuration choice, and lazy expiration keeps answers correct."""
    body = api.get("/health/ready").json()

    assert body["checks"]["janitor"]["enabled"] is False
    assert body["status"] == "ready"


def test_readiness_fails_when_active_expiration_has_stopped(api_factory) -> None:
    """The instance still answers correctly but is no longer memory-bounded, so it should
    be drained from the load balancer before it OOMs — which is exactly what a failing
    readiness probe does, and why this is not folded into liveness."""
    with api_factory(janitor_enabled=True, janitor_interval_seconds=0.05) as client:
        assert client.get("/health/ready").status_code == 200

        # Simulate the maintenance task having died.
        client.app.state.janitor._task = None

        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["checks"]["janitor"]["running"] is False


def test_global_stats_aggregate_every_namespace(api: TestClient) -> None:
    api.put("/cache/a/k", json={"value": 1})
    api.put("/cache/b/k", json={"value": 2})
    api.get("/cache/a/k")
    api.get("/cache/b/missing")

    body = api.get("/stats").json()

    assert body["namespaces"] == 2
    assert body["keys"] == 2
    assert body["hit_count"] == 1
    assert body["miss_count"] == 1
    assert body["hit_rate"] == 0.5
    assert body["total_memory_bytes"] > 0
    assert "janitor" in body
    assert "single_flight" in body
    assert len(body["namespaces_detail"]) == 2


def test_global_stats_report_the_global_memory_cap(api_factory) -> None:
    with api_factory(global_max_memory_bytes=1_048_576) as client:
        client.put("/cache/a/k", json={"value": 1})
        body = client.get("/stats").json()

    assert body["global_memory_limit_bytes"] == 1_048_576
    assert 0 < body["global_memory_utilization"] < 1


def test_metrics_are_exposed_in_prometheus_format(api: TestClient) -> None:
    api.put("/cache/sessions/k", json={"value": 1})
    api.get("/cache/sessions/k")
    api.get("/cache/sessions/absent")

    response = api.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert "# TYPE cache_hits_total counter" in body
    assert 'cache_hits_total{namespace="sessions"} 1' in body
    assert 'cache_misses_total{namespace="sessions"} 1' in body
    assert 'cache_evictions_total{namespace="sessions",reason="ttl_expired"} 0' in body
    assert "cache_janitor_healthy 1" in body


def test_metrics_escape_label_values(api: TestClient) -> None:
    """Namespace names are constrained, but an unescaped label breaks every scrape."""
    api.put('/cache/ns.with:punctuation/k', json={"value": 1})

    body = api.get("/metrics").text

    assert 'cache_keys{namespace="ns.with:punctuation"} 1' in body


def test_metrics_and_stats_cannot_disagree(api: TestClient) -> None:
    """Both read the same snapshot, so there is no second metrics registry to drift."""
    for index in range(5):
        api.put(f"/cache/ns/k{index}", json={"value": index})
    for index in range(3):
        api.get(f"/cache/ns/k{index}")

    stats = api.get("/namespaces/ns/stats").json()
    metrics = api.get("/metrics").text

    assert f'cache_keys{{namespace="ns"}} {stats["keys"]}' in metrics
    assert f'cache_hits_total{{namespace="ns"}} {stats["hit_count"]}' in metrics
    assert f'cache_memory_bytes{{namespace="ns"}} {stats["memory_bytes"]}' in metrics
