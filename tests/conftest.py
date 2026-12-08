"""Shared pytest fixtures using an isolated temporary workspace."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import deps
from backend.config import Settings
from backend.main import app


@pytest.fixture()
def isolated_container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a fresh, isolated AgentMindContainer backed by a temporary directory."""
    cfg = Settings(
        data_dir=tmp_path,
        storage_mode="local",
        embedding_backend="hashing",
        llm_provider="local_rule",
        require_auth=False,
        api_keys="",
    )
    container = deps.AgentMindContainer(cfg)
    monkeypatch.setattr(deps, "settings", cfg)
    deps.get_container.cache_clear()
    app.dependency_overrides[deps.get_container] = lambda: container
    yield container
    app.dependency_overrides.clear()
    deps.get_container.cache_clear()


@pytest.fixture()
def api_client(isolated_container):
    """FastAPI TestClient wired to the isolated container."""
    with TestClient(app) as client:
        yield client
