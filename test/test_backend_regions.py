"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Regional FastAPI routes with ``region_es`` patched."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import app
from backend.services import region_es

client = TestClient(app)


@patch("backend.app.region_es.get_posts_page")
def test_region_posts_envelope(mock_page):
    mock_page.return_value = {"posts": [], "next_search_after": None}
    r = client.get("/regions/melbourne/posts?envelope=true&size=5")
    assert r.status_code == 200
    body = r.json()
    assert "posts" in body
    assert "after" in body


@patch("backend.app.region_es.sentiment_counts_overall")
def test_region_sentiment_overall(mock_agg):
    mock_agg.return_value = [{"sentiment_label": "neutral", "count": 1}]
    r = client.get("/regions/melbourne/sentiment/overall")
    assert r.status_code == 200
    assert r.json()[0]["count"] == 1


def test_region_posts_size_above_cap_returns_422():
    r = client.get(f"/regions/melbourne/posts?size={region_es.MAX_POSTS_BATCH + 1}")
    assert r.status_code == 422


@patch("backend.app.region_es.sentiment_by_day")
def test_region_sentiment_by_day(mock_agg):
    mock_agg.return_value = [{"date": "2025-01-01", "count": 2, "avg_sentiment_score": 0.3}]
    r = client.get("/regions/melbourne/sentiment/by_day")
    assert r.status_code == 200
    assert r.json()[0]["date"] == "2025-01-01"


@patch("backend.app.region_es.weather_sentiment_correlation")
def test_region_weather_correlation(mock_corr):
    mock_corr.return_value = {
        "weather_field": "temp",
        "n": 42,
        "scanned": 50,
        "correlation": 0.37,
        "note": "...",
    }
    r = client.get("/regions/melbourne/sentiment/weather_correlation?field=temp")
    assert r.status_code == 200
    body = r.json()
    assert body["correlation"] == 0.37
    mock_corr.assert_called_once_with(
        "melbourne", weather_field="temp", social_platform=None
    )


def test_region_weather_correlation_invalid_field_returns_400():
    r = client.get("/regions/melbourne/sentiment/weather_correlation?field=humidity")
    assert r.status_code == 400


def test_health_is_static_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@patch("backend.app.region_es.ping")
def test_health_ready_200_when_es_reachable(mock_ping):
    mock_ping.return_value = True
    r = client.get("/health/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"


@patch("backend.app.region_es.ping")
def test_health_ready_503_when_es_ping_false(mock_ping):
    mock_ping.return_value = False
    r = client.get("/health/ready")
    assert r.status_code == 503


@patch("backend.app.region_es.ping")
def test_health_ready_503_when_es_raises(mock_ping):
    mock_ping.side_effect = RuntimeError("Elasticsearch credentials are not configured")
    r = client.get("/health/ready")
    assert r.status_code == 503
