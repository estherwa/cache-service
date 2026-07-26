"""Origin loader for refresh-ahead.

A cache can only refresh itself if it knows where the authoritative value lives. A
namespace configured with ``origin_url`` gets a loader that fetches
``{origin_url}/{key}`` and stores the JSON response; a namespace without one simply
has no refresh-ahead, and its entries expire normally.

This lives outside ``core`` deliberately: it is the only component that does network
I/O, and the engine must not depend on it. Tests inject a plain async function instead,
which is why the loader is a callable rather than a class the service knows about.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import httpx

from cacheservice.core.registry import NamespaceRegistry
from cacheservice.core.service import Loader
from cacheservice.errors import LoaderError

logger = logging.getLogger("cacheservice.loaders")


class HttpOriginLoaderFactory:
    """Builds a per-namespace loader from that namespace's ``origin_url``."""

    def __init__(self, registry: NamespaceRegistry, timeout_seconds: float) -> None:
        self._registry = registry
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            # A refresh is best-effort background work. Following redirects and
            # retrying would let one slow origin tie up refresh tasks indefinitely.
            follow_redirects=False,
        )

    def __call__(self, namespace: str) -> Loader | None:
        store = self._registry.find(namespace)
        if store is None:
            return None
        origin = store.config.origin_url
        if not origin:
            return None

        async def load(ns: str, key: str) -> Any:
            # ``safe=""`` so a key containing "/" or "?" cannot escape the path segment
            # and turn a refresh into a request for a different resource.
            url = f"{origin.rstrip('/')}/{quote(key, safe='')}"
            response = await self._client.get(url)
            if response.status_code >= 400:
                # Including 404. A missing origin value is *not* treated as "delete the
                # cached entry": a transient 404 from a half-deployed origin would then
                # evict good data. The entry expires on its own schedule instead.
                raise LoaderError(
                    f"origin returned {response.status_code} for {ns}/{key}",
                    namespace=ns,
                    key=key,
                    status_code=response.status_code,
                )
            return response.json()

        return load

    async def aclose(self) -> None:
        await self._client.aclose()
