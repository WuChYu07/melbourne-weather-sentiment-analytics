"""ChengYuan Wu.

Note: the original also had tests for /reddit_posts and /top_keywords, which
called into a teammate-owned services.es module removed from this extract —
those routes no longer exist here, so those two tests were dropped.
"""

from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
