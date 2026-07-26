"""HTTP contract for the cache endpoints.

The engine is already covered by the unit suite, so these tests focus on what only the
HTTP layer can get wrong: response shapes matching the specified contract, status codes,
route matching for awkward keys, and the error envelope.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


# ------------------------------------------------------------------ specified shapes


def test_set_response_matches_the_contract(api: TestClient) -> None:
    response = api.put(
        "/cache/sessions/user:42", json={"value": {"name": "esther"}, "ttl_seconds": 300}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["stored"] is True
    assert body["expires_at"].endswith("Z")
    assert body["ttl_seconds"] == 300
    assert body["size_bytes"] > 0
    assert body["replaced"] is False


def test_get_hit_returns_the_value_and_remaining_ttl(api: TestClient, clock) -> None:
    api.put("/cache/sessions/user:42", json={"value": [1, 2, 3], "ttl_seconds": 300})
    clock.advance(50)

    response = api.get("/cache/sessions/user:42")

    assert response.status_code == 200
    body = response.json()
    assert body["value"] == [1, 2, 3]
    assert body["ttl_remaining"] == 250
    assert response.headers["x-cache"] == "HIT"
    assert response.headers["x-cache-ttl-remaining"] == "250.000"


def test_get_miss_is_a_404_with_a_structured_error(api: TestClient) -> None:
    response = api.get("/cache/sessions/absent")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "key_not_found"
    assert response.json()["error"]["details"]["key"] == "absent"


def test_get_after_expiry_is_a_404(api: TestClient, clock) -> None:
    api.put("/cache/sessions/k", json={"value": 1, "ttl_seconds": 5})
    clock.advance(6)

    assert api.get("/cache/sessions/k").status_code == 404


def test_mget_response_matches_the_contract(api: TestClient) -> None:
    api.post(
        "/cache/sessions/_mset",
        json={"items": [{"key": "key1", "value": "a"}, {"key": "key3", "value": "c"}]},
    )

    response = api.post("/cache/sessions/_mget", json={"keys": ["key1", "key2", "key3"]})

    assert response.status_code == 200
    results = response.json()["results"]
    assert results["key1"] == {"value": "a", "found": True, "ttl_remaining": None}
    assert results["key2"] == {"value": None, "found": False, "ttl_remaining": None}
    assert results["key3"]["found"] is True
    assert response.json()["found_count"] == 2
    assert response.json()["missing_count"] == 1


def test_namespace_stats_response_matches_the_contract(api: TestClient) -> None:
    api.put("/cache/sessions/a", json={"value": "x"})
    api.get("/cache/sessions/a")
    api.get("/cache/sessions/missing")

    body = api.get("/namespaces/sessions/stats").json()

    for field in (
        "keys",
        "memory_bytes",
        "memory_limit_bytes",
        "hit_count",
        "miss_count",
        "hit_rate",
        "evictions",
    ):
        assert field in body, field
    assert body["keys"] == 1
    assert body["hit_count"] == 1
    assert body["miss_count"] == 1
    assert body["hit_rate"] == 0.5
    assert set(body["evictions"]) >= {"ttl_expired", "memory_pressure"}


# ------------------------------------------------------------------ single-key routes


def test_a_stored_null_is_returned_as_a_value_not_a_404(api: TestClient) -> None:
    api.put("/cache/ns/nothing", json={"value": None})

    response = api.get("/cache/ns/nothing")

    assert response.status_code == 200
    assert response.json()["value"] is None


def test_keys_containing_slashes_are_addressable(api: TestClient) -> None:
    """``{key:path}`` so a client does not have to double-encode structured keys."""
    api.put("/cache/ns/tenant/7/user/42", json={"value": "nested"})

    response = api.get("/cache/ns/tenant/7/user/42")

    assert response.json()["value"] == "nested"
    assert api.get("/cache/ns/_keys").json()["keys"] == ["tenant/7/user/42"]


def test_unicode_keys_round_trip(api: TestClient) -> None:
    api.put("/cache/ns/ключ:日本", json={"value": "ok"})

    assert api.get("/cache/ns/ключ:日本").json()["value"] == "ok"


def test_head_reports_existence_without_a_body(api: TestClient) -> None:
    api.put("/cache/ns/k", json={"value": "x", "ttl_seconds": 60})

    hit = api.head("/cache/ns/k")
    miss = api.head("/cache/ns/absent")

    assert hit.status_code == 200
    assert hit.content == b""
    assert hit.headers["x-cache-ttl-remaining"] == "60.000"
    assert miss.status_code == 404


def test_patch_updates_the_ttl_of_an_existing_key(api: TestClient) -> None:
    api.put("/cache/ns/k", json={"value": "x"})

    response = api.patch("/cache/ns/k", json={"ttl_seconds": 45})

    assert response.status_code == 200
    assert response.json()["updated"] is True
    assert api.get("/cache/ns/k").json()["ttl_remaining"] == 45


def test_patch_on_a_missing_key_is_a_404(api: TestClient) -> None:
    assert api.patch("/cache/ns/ghost", json={"ttl_seconds": 45}).status_code == 404


def test_ttl_of_minus_one_stores_a_permanent_entry(api: TestClient, clock) -> None:
    api.put("/cache/ns/forever", json={"value": "x", "ttl_seconds": -1})

    clock.advance(10_000)

    body = api.get("/cache/ns/forever").json()
    assert body["value"] == "x"
    assert body["ttl_remaining"] is None
    assert body["expires_at"] is None


def test_delete_reports_whether_the_key_existed(api: TestClient) -> None:
    api.put("/cache/ns/k", json={"value": "x"})

    assert api.delete("/cache/ns/k").json() == {"deleted": True, "key": "k"}
    assert api.delete("/cache/ns/k").json()["deleted"] is False


# ------------------------------------------------------------------------- bulk routes


def test_mset_is_rejected_atomically_when_one_item_is_invalid(api: TestClient) -> None:
    response = api.post(
        "/cache/ns/_mset",
        json={"items": [{"key": "good", "value": 1}, {"key": "bad", "ttl_seconds": 0}]},
    )

    assert response.status_code == 422
    assert api.get("/cache/ns/good").status_code == 404, "nothing was written"


def test_mdelete_reports_per_key_results(api: TestClient) -> None:
    api.put("/cache/ns/a", json={"value": 1})

    body = api.post("/cache/ns/_mdelete", json={"keys": ["a", "b"]}).json()

    assert body["deleted"] == {"a": True, "b": False}
    assert body["count"] == 1


def test_bulk_ttl_reports_per_key_lifetimes(api: TestClient) -> None:
    api.put("/cache/ns/volatile", json={"value": 1, "ttl_seconds": 30})
    api.put("/cache/ns/permanent", json={"value": 1})

    results = api.post(
        "/cache/ns/_ttl", json={"keys": ["volatile", "permanent", "absent"]}
    ).json()["results"]

    assert results["volatile"] == {
        "found": True,
        "ttl_remaining": 30.0,
        "expires_at": results["volatile"]["expires_at"],
    }
    assert results["permanent"]["ttl_remaining"] is None
    assert results["absent"]["found"] is False


def test_get_or_set_reports_whether_it_computed(api: TestClient) -> None:
    first = api.post("/cache/ns/_get_or_set", json={"key": "k", "value": "computed"}).json()
    second = api.post("/cache/ns/_get_or_set", json={"key": "k", "value": "ignored"}).json()

    assert (first["value"], first["computed"]) == ("computed", True)
    assert (second["value"], second["computed"]) == ("computed", False)


def test_bulk_reads_do_not_create_a_namespace(api: TestClient) -> None:
    response = api.post("/cache/unknown-ns/_mget", json={"keys": ["a"]})

    assert response.status_code == 200
    assert response.json()["results"]["a"]["found"] is False
    assert api.get("/namespaces").json()["count"] == 0


# ------------------------------------------------------------------------ key listing


def test_keys_filters_and_paginates(api: TestClient) -> None:
    for index in range(6):
        api.put(f"/cache/ns/user:{index}", json={"value": index})
    api.put("/cache/ns/session:1", json={"value": "s"})

    first = api.get("/cache/ns/_keys", params={"pattern": "user:*", "limit": 4}).json()

    assert len(first["keys"]) == 4
    assert first["complete"] is False
    assert all(key.startswith("user:") for key in first["keys"])

    second = api.get(
        "/cache/ns/_keys", params={"pattern": "user:*", "limit": 4, "cursor": first["cursor"]}
    ).json()

    assert second["complete"] is True
    assert sorted(first["keys"] + second["keys"]) == [f"user:{index}" for index in range(6)]


def test_the_scan_endpoint_shadows_a_key_named_underscore_keys(api: TestClient) -> None:
    """Documented consequence of following the specified URL layout.

    ``GET /cache/{ns}/_keys`` is the scan endpoint, so a key with that exact name is not
    readable through the single-key path. It is still writable and readable via the bulk
    endpoints, which is why the reservation is documented rather than enforced.
    """
    api.put("/cache/ns/_keys", json={"value": "shadowed"})

    scan = api.get("/cache/ns/_keys")
    assert "keys" in scan.json(), "the scan endpoint wins the route match"

    via_bulk = api.post("/cache/ns/_mget", json={"keys": ["_keys"]}).json()
    assert via_bulk["results"]["_keys"]["value"] == "shadowed"


def test_a_pathological_pattern_is_rejected(api: TestClient) -> None:
    response = api.get("/cache/ns/_keys", params={"pattern": "*a" * 20})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_name"


# --------------------------------------------------------------------------- validation


def test_a_missing_value_field_is_a_validation_error(api: TestClient) -> None:
    response = api.put("/cache/ns/k", json={"ttl_seconds": 30})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_an_unknown_body_field_is_rejected_rather_than_ignored(api: TestClient) -> None:
    """``ttl`` instead of ``ttl_seconds`` must fail loudly.

    Silently ignoring it would store a permanent entry while the caller believes they set
    a 30-second lifetime — a data-lifetime bug that surfaces days later.
    """
    response = api.put("/cache/ns/k", json={"value": 1, "ttl": 30})

    assert response.status_code == 422
    assert api.get("/cache/ns/k").status_code == 404


def test_zero_ttl_is_rejected(api: TestClient) -> None:
    """Nobody writes a value intending it to be immediately unreadable."""
    response = api.put("/cache/ns/k", json={"value": 1, "ttl_seconds": 0})

    assert response.status_code == 422


def test_an_absurdly_large_ttl_is_rejected(api: TestClient) -> None:
    """Usually milliseconds passed where seconds were expected."""
    response = api.put("/cache/ns/k", json={"value": 1, "ttl_seconds": 10**12})

    assert response.status_code == 422


def test_an_oversized_value_is_a_413(api_factory) -> None:
    with api_factory(default_max_memory_bytes=4096) as client:
        response = client.put("/cache/ns/big", json={"value": "x" * 8000})

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "value_too_large"
    assert response.json()["error"]["details"]["limit_bytes"] == 4096


def test_an_oversized_write_does_not_flush_the_namespace(api_factory) -> None:
    """The eviction-order guarantee, observable over HTTP."""
    with api_factory(default_max_memory_bytes=4096) as client:
        for index in range(5):
            client.put(f"/cache/ns/k{index}", json={"value": "small"})
        before = client.get("/namespaces/ns/stats").json()["keys"]

        client.put("/cache/ns/huge", json={"value": "x" * 8000})

        assert client.get("/namespaces/ns/stats").json()["keys"] == before


def test_an_invalid_key_is_a_422(api: TestClient) -> None:
    response = api.put("/cache/ns/%00null", json={"value": 1})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_name"


def test_an_empty_key_does_not_match_the_route(api: TestClient) -> None:
    assert api.put("/cache/ns/", json={"value": 1}).status_code in (404, 422)


# ------------------------------------------------------------- correlation and errors


def test_a_client_request_id_is_echoed_back(api: TestClient) -> None:
    response = api.get("/health/live", headers={"X-Request-ID": "trace-abc-123"})

    assert response.headers["x-request-id"] == "trace-abc-123"


def test_an_unsafe_request_id_is_replaced(api: TestClient) -> None:
    """The id appears in every log line for the request, so it must be constrained."""
    response = api.get("/health/live", headers={"X-Request-ID": "not a valid id"})

    assert response.headers["x-request-id"] != "not a valid id"
    assert len(response.headers["x-request-id"]) == 32


def test_every_request_gets_a_correlation_id(api: TestClient) -> None:
    first = api.get("/health/live").headers["x-request-id"]
    second = api.get("/health/live").headers["x-request-id"]

    assert first != second


def test_unknown_routes_use_the_same_error_envelope(api: TestClient) -> None:
    body = api.get("/no-such-endpoint").json()

    assert body["error"]["code"] == "http_404"


def test_the_openapi_schema_is_generated(api: TestClient) -> None:
    """Also a guard that route declaration order did not break the bulk endpoints."""
    schema = api.get("/openapi.json").json()

    assert "/cache/{namespace}/_mget" in schema["paths"]
    assert "/cache/{namespace}/_keys" in schema["paths"]
    assert "/cache/{namespace}/{key}" in schema["paths"]
    assert "/namespaces/{namespace}/stats" in schema["paths"]
