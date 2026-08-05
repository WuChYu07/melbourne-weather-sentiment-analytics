"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

sentiment_service FastAPI routes: /health (liveness) vs /health/ready (model-loaded
check). RobertaSentiment.warmup is always mocked here so the startup event never
loads a real transformer model in tests."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
_SVC = ROOT / "backend" / "sentiment_service"
sys.path.insert(0, str(_SVC))

import app as sentiment_service_app  # noqa: E402


def test_health_is_static_ok_regardless_of_model_state():
    with patch.object(sentiment_service_app.sentiment, "warmup", return_value=None):
        with TestClient(sentiment_service_app.app) as client:
            r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health_ready_503_when_model_not_loaded():
    with (
        patch.object(sentiment_service_app.sentiment, "warmup", return_value=None),
        patch.object(sentiment_service_app.sentiment, "is_ready", return_value=False),
    ):
        with TestClient(sentiment_service_app.app) as client:
            r = client.get("/health/ready")
    assert r.status_code == 503


def test_health_ready_200_when_model_loaded():
    with (
        patch.object(sentiment_service_app.sentiment, "warmup", return_value=None),
        patch.object(sentiment_service_app.sentiment, "is_ready", return_value=True),
    ):
        with TestClient(sentiment_service_app.app) as client:
            r = client.get("/health/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"


def test_startup_event_calls_warmup():
    with patch.object(sentiment_service_app.sentiment, "warmup") as mock_warmup:
        with TestClient(sentiment_service_app.app):
            pass
    mock_warmup.assert_called_once()
