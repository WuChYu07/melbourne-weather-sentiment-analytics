"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Shared pytest fixtures and repo paths."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def roberta_analyst_path(repo_root: Path) -> Path:
    return repo_root / "backend" / "weather_harvester" / "roberta_analyst"


@pytest.fixture
def weather_serialization_path(repo_root: Path) -> Path:
    return repo_root / "backend" / "weather_harvester" / "weather_data_serialization"


@pytest.fixture
def sentiment_service_path(repo_root: Path) -> Path:
    return repo_root / "backend" / "sentiment_service"


@pytest.fixture
def reset_region_es_client():
    """Clear cached Elasticsearch client between tests."""
    import backend.services.region_es as region_es

    region_es._es = None
    region_es._region_defaults_cache = None
    yield
    region_es._es = None
    region_es._region_defaults_cache = None


@pytest.fixture
def region_es_credentials(monkeypatch, reset_region_es_client):
    monkeypatch.setenv("ELASTICSEARCH_USER", "pytest-user")
    monkeypatch.setenv("ELASTICSEARCH_PASSWORD", "pytest-pass")
    monkeypatch.setenv("ELASTICSEARCH_URL", "http://127.0.0.1:19200")
    monkeypatch.setenv("REGION_INDEX_MAP", '{"melbourne":"melbourne_test_idx"}')
