import pytest
from fastapi.testclient import TestClient

from app.agents import FakeBackend
from app.config import Settings
from app.main import create_app


@pytest.fixture
def client():
    settings = Settings(database_url="sqlite://", llm_backend="fake", qualification_threshold=60)
    with TestClient(create_app(settings, FakeBackend())) as c:
        yield c
