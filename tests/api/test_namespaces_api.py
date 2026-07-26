"""HTTP contract for namespace lifecycle and statistics."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_creating_a_namespace_returns_its_configuration(api: TestClient) -> None:
    response = api.post(
        "/namespaces",
        json={
            "name": "sessions",
            "eviction_policy": "lfu",
            "max_memory_bytes": 65536,
            "default_ttl_seconds": 300,
        },
    )

    assert response.status_code == 201
    config = response.json()["config"]
    assert config["eviction_policy"] == "lfu"
    assert config["max_memory_bytes"] == 65536
    assert config["default_ttl_seconds"] == 300


def test_creating_a_duplicate_namespace_is_a_conflict(api: TestClient) -> None:
    api.post("/namespaces", json={"name": "dup"})

    response = api.post("/namespaces", json={"name": "dup"})

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "namespace_exists"


def test_an_unknown_eviction_policy_is_rejected(api: TestClient) -> None:
    response = api.post("/namespaces", json={"name": "ns", "eviction_policy": "mru"})

    assert response.status_code == 422


def test_an_invalid_namespace_name_is_rejected(api: TestClient) -> None:
    response = api.post("/namespaces", json={"name": "has spaces"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_name"


def test_listing_namespaces_includes_configuration_and_statistics(api: TestClient) -> None:
    api.post("/namespaces", json={"name": "a", "eviction_policy": "lru"})
    api.post("/namespaces", json={"name": "b", "eviction_policy": "fifo"})
    api.put("/cache/a/k", json={"value": 1})

    body = api.get("/namespaces").json()

    assert body["count"] == 2
    by_name = {item["name"]: item for item in body["namespaces"]}
    assert by_name["a"]["stats"]["keys"] == 1
    assert by_name["b"]["config"]["eviction_policy"] == "fifo"


def test_namespace_detail_exposes_the_policy_internals(api: TestClient) -> None:
    """`policy_state` is the difference between "it evicts too much" and knowing why."""
    api.post("/namespaces", json={"name": "ns", "eviction_policy": "lfu"})
    api.put("/cache/ns/k", json={"value": 1})
    api.get("/cache/ns/k")

    state = api.get("/namespaces/ns").json()["stats"]["policy_state"]

    assert state["policy"] == "lfu"
    assert state["min_freq"] == 2
    assert state["tracked_keys"] == 1


def test_namespace_detail_for_an_unknown_namespace_is_a_404(api: TestClient) -> None:
    response = api.get("/namespaces/ghost")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "namespace_not_found"


def test_reconfiguring_a_namespace_changes_its_policy(api: TestClient) -> None:
    api.post("/namespaces", json={"name": "ns", "eviction_policy": "lru"})
    for index in range(3):
        api.put(f"/cache/ns/k{index}", json={"value": index})

    response = api.patch("/namespaces/ns", json={"eviction_policy": "fifo"})

    assert response.status_code == 200
    assert response.json()["config"]["eviction_policy"] == "fifo"
    assert response.json()["stats"]["keys"] == 3, "the keys survive the rebuild"


def test_lowering_the_memory_limit_evicts_before_the_response_returns(
    api: TestClient,
) -> None:
    """A limit that is only enforced on the next write is not a limit."""
    api.post("/namespaces", json={"name": "ns", "max_memory_bytes": 1_048_576})
    for index in range(40):
        api.put(f"/cache/ns/k{index}", json={"value": "x" * 100})
    before = api.get("/namespaces/ns/stats").json()
    assert before["memory_bytes"] > 2_048

    body = api.patch("/namespaces/ns", json={"max_memory_bytes": 2_048}).json()

    assert body["stats"]["memory_bytes"] <= 2_048
    assert body["stats"]["keys"] < before["keys"]


def test_flushing_keeps_the_configuration_and_the_counters(api: TestClient) -> None:
    api.post("/namespaces", json={"name": "ns", "eviction_policy": "lfu"})
    api.put("/cache/ns/k", json={"value": 1})
    api.get("/cache/ns/k")

    response = api.post("/namespaces/ns/_flush")

    assert response.status_code == 200
    assert response.json()["keys_removed"] == 1
    stats = api.get("/namespaces/ns/stats").json()
    assert stats["keys"] == 0
    assert stats["hit_count"] == 1, "lifetime statistics survive an operational flush"
    assert stats["eviction_policy"] == "lfu"


def test_deleting_a_namespace_removes_it_and_its_keys(api: TestClient) -> None:
    api.post("/namespaces", json={"name": "temp"})
    api.put("/cache/temp/k", json={"value": 1})

    response = api.delete("/namespaces/temp")

    assert response.status_code == 200
    assert response.json()["keys_removed"] == 1
    assert api.get("/namespaces/temp").status_code == 404
    assert api.get("/cache/temp/k").status_code == 404


def test_deleting_an_unknown_namespace_is_a_404(api: TestClient) -> None:
    assert api.delete("/namespaces/ghost").status_code == 404


def test_flushing_an_unknown_namespace_is_a_404(api: TestClient) -> None:
    assert api.post("/namespaces/ghost/_flush").status_code == 404


def test_stats_for_an_unknown_namespace_is_a_404(api: TestClient) -> None:
    assert api.get("/namespaces/ghost/stats").status_code == 404


def test_a_write_auto_creates_the_namespace_with_defaults(api: TestClient) -> None:
    api.put("/cache/implicit/k", json={"value": 1})

    body = api.get("/namespaces/implicit").json()

    assert body["config"]["eviction_policy"] == "lru"


def test_auto_creation_can_be_turned_off(api_factory) -> None:
    with api_factory(auto_create_namespaces=False) as client:
        response = client.put("/cache/undeclared/k", json={"value": 1})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "namespace_not_found"


def test_namespaces_with_different_policies_evict_differently_over_http(
    api: TestClient,
) -> None:
    """The task's architecture diagram, exercised end to end: Namespace A [LRU], B [LFU]."""
    for name, policy in (("nsa", "lru"), ("nsb", "lfu")):
        api.post("/namespaces", json={"name": name, "eviction_policy": policy, "max_keys": 3})
        for key in ("x", "y", "z"):
            api.put(f"/cache/{name}/{key}", json={"value": key})
        for _ in range(3):
            api.get(f"/cache/{name}/x")
        api.get(f"/cache/{name}/y")
        api.get(f"/cache/{name}/z")

    lru_evicted = api.put("/cache/nsa/w", json={"value": "w"}).json()["evicted_keys"]
    lfu_evicted = api.put("/cache/nsb/w", json={"value": "w"}).json()["evicted_keys"]

    assert lru_evicted == ["x"], "least recently used"
    assert lfu_evicted == ["y"], "least frequently used"


def test_keys_are_isolated_between_namespaces_over_http(api: TestClient) -> None:
    api.put("/cache/sessions/user:1", json={"value": "session"})
    api.put("/cache/profiles/user:1", json={"value": "profile"})

    assert api.get("/cache/sessions/user:1").json()["value"] == "session"
    assert api.get("/cache/profiles/user:1").json()["value"] == "profile"

    api.delete("/cache/sessions/user:1")

    assert api.get("/cache/sessions/user:1").status_code == 404
    assert api.get("/cache/profiles/user:1").status_code == 200
