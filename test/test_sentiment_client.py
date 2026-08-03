"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Tests for ``roberta_analyst/sentiment_client.py`` (HTTP mocked)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
_ROBERTA = ROOT / "backend" / "weather_harvester" / "roberta_analyst"
sys.path.insert(0, str(_ROBERTA))

import sentiment_client  # noqa: E402


def test_sentiment_client_headers_with_token(monkeypatch):
    monkeypatch.setenv("SENTIMENT_SERVICE_TOKEN", "secret")
    c = sentiment_client.SentimentClient(base_url="http://example", token=None)
    h = c._headers()
    assert h["X-API-Key"] == "secret"


def test_sentiment_client_headers_without_token(monkeypatch):
    monkeypatch.delenv("SENTIMENT_SERVICE_TOKEN", raising=False)
    c = sentiment_client.SentimentClient(base_url="http://example", token="")
    assert "X-API-Key" not in c._headers()


@patch.object(sentiment_client.requests, "get")
def test_sentiment_client_health(mock_get):
    mock_get.return_value = MagicMock()
    mock_get.return_value.raise_for_status = MagicMock()
    mock_get.return_value.json.return_value = {"status": "ok", "model": "m"}
    c = sentiment_client.SentimentClient(base_url="http://x")
    assert c.health()["model"] == "m"


@patch.object(sentiment_client.requests, "post")
def test_sentiment_client_score(mock_post):
    mock_post.return_value = MagicMock()
    mock_post.return_value.raise_for_status = MagicMock()
    mock_post.return_value.json.return_value = {
        "score": 0.5,
        "label": "positive",
        "probs": {"a": 1},
    }
    c = sentiment_client.SentimentClient(base_url="http://x")
    score, label, probs = c.score("hello")
    assert score == 0.5
    assert label == "positive"
    assert probs == {"a": 1}


@patch.object(sentiment_client.requests, "post")
def test_sentiment_client_score_batch(mock_post):
    mock_post.return_value = MagicMock()
    mock_post.return_value.raise_for_status = MagicMock()
    mock_post.return_value.json.return_value = {
        "results": [{"score": 0.0, "label": "neutral", "probs": {}}]
    }
    c = sentiment_client.SentimentClient(base_url="http://x")
    assert len(c.score_batch(["a"])) == 1
