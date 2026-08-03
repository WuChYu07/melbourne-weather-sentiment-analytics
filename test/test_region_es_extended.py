"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

``region_es`` query shaping and pagination guards (Elasticsearch mocked)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from backend.services import region_es


def test_resolve_index_env_map_wins(monkeypatch, reset_region_es_client):
    monkeypatch.setenv("REGION_INDEX_MAP", '{"brisbane":"idx_bne"}')
    monkeypatch.delenv("SENTIMENT_SHARED_INDEX", raising=False)
    assert region_es.resolve_index("brisbane") == "idx_bne"


def test_resolve_index_invalid_json_map(monkeypatch, reset_region_es_client):
    monkeypatch.setenv("REGION_INDEX_MAP", "not-json")
    with pytest.raises(ValueError, match="REGION_INDEX_MAP"):
        region_es.resolve_index("melbourne")


def test_get_posts_page_offset_window_error(region_es_credentials):
    with pytest.raises(ValueError, match="from_ \\+ size"):
        region_es.get_posts_page("melbourne", size=10, from_=99999)


@patch.object(region_es, "search")
def test_get_posts_page_returns_posts(mock_search, region_es_credentials):
    mock_search.return_value = {
        "hits": {
            "hits": [
                {
                    "_source": {"post_id": "1"},
                    "sort": [1700000000000, "1"],
                }
            ]
        }
    }
    out = region_es.get_posts_page("melbourne", size=1, from_=0)
    assert len(out["posts"]) == 1
    assert out["posts"][0]["post_id"] == "1"
    mock_search.assert_called_once()


@patch.object(region_es, "search")
def test_sentiment_counts_overall(mock_search, region_es_credentials):
    mock_search.return_value = {
        "aggregations": {
            "labels": {
                "buckets": [
                    {"key": "positive", "doc_count": 2},
                    {"key": "neutral", "doc_count": 1},
                ]
            }
        }
    }
    rows = region_es.sentiment_counts_overall("melbourne")
    assert rows == [
        {"sentiment_label": "positive", "count": 2},
        {"sentiment_label": "neutral", "count": 1},
    ]
