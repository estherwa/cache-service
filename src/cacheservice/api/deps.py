"""Dependency accessors.

The service graph is built once in the app factory and hung off ``app.state``. These
helpers read it back, which keeps handlers free of module-level globals and lets a test
build an app with a frozen clock or a fake loader and get a fully wired instance.
"""

from __future__ import annotations

from fastapi import Request

from cacheservice.config import Settings
from cacheservice.core.janitor import Janitor
from cacheservice.core.service import CacheService


def get_service(request: Request) -> CacheService:
    service: CacheService = request.app.state.service
    return service


def get_janitor(request: Request) -> Janitor:
    janitor: Janitor = request.app.state.janitor
    return janitor


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings
