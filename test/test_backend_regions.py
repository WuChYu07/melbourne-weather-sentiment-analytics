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
