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


@patch.object(region_es, "search")
def test_sentiment_by_day(mock_search, region_es_credentials):
    mock_search.return_value = {
        "aggregations": {
            "by_day": {
                "buckets": [
                    {"key_as_string": "2025-01-01", "doc_count": 3, "avg_score": {"value": 0.2}},
                    {"key_as_string": "2025-01-02", "doc_count": 1, "avg_score": {"value": -0.1}},
                ]
            }
        }
    }
    rows = region_es.sentiment_by_day("melbourne")
    assert rows == [
        {"date": "2025-01-01", "count": 3, "avg_sentiment_score": 0.2},
        {"date": "2025-01-02", "count": 1, "avg_sentiment_score": -0.1},
    ]
    body = mock_search.call_args[0][1]
    assert body["aggs"]["by_day"]["date_histogram"]["field"] == "post_created_at"
    assert body["aggs"]["by_day"]["date_histogram"]["calendar_interval"] == "day"
    assert body["aggs"]["by_day"]["date_histogram"]["time_zone"] == "Australia/Melbourne"


@patch.object(region_es, "search")
def test_sentiment_by_day_uses_region_timezone(mock_search, region_es_credentials):
    mock_search.return_value = {"aggregations": {"by_day": {"buckets": []}}}
    region_es.sentiment_by_day("brisbane")
    body = mock_search.call_args[0][1]
    assert body["aggs"]["by_day"]["date_histogram"]["time_zone"] == "Australia/Brisbane"


class TestRegionTimezone:
    def test_default_known_cities(self, reset_region_es_client):
        assert region_es._region_timezone("melbourne") == "Australia/Melbourne"
        assert region_es._region_timezone("sydney") == "Australia/Sydney"
        assert region_es._region_timezone("brisbane") == "Australia/Brisbane"

    def test_unknown_city_falls_back_to_melbourne(self, reset_region_es_client):
        assert region_es._region_timezone("perth") == "Australia/Melbourne"

    def test_env_map_wins(self, monkeypatch, reset_region_es_client):
        monkeypatch.setenv("REGION_TIMEZONE_MAP", '{"perth":"Australia/Perth"}')
        assert region_es._region_timezone("perth") == "Australia/Perth"
        monkeypatch.delenv("REGION_TIMEZONE_MAP", raising=False)

    def test_invalid_env_json_raises(self, monkeypatch, reset_region_es_client):
        monkeypatch.setenv("REGION_TIMEZONE_MAP", "not-json")
        with pytest.raises(ValueError, match="REGION_TIMEZONE_MAP"):
            region_es._region_timezone("melbourne")
        monkeypatch.delenv("REGION_TIMEZONE_MAP", raising=False)


class TestPearson:
    def test_perfect_positive_correlation(self):
        assert region_es._pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)

    def test_perfect_negative_correlation(self):
        assert region_es._pearson([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)

    def test_no_variance_is_undefined(self):
        assert region_es._pearson([1, 1, 1], [1, 2, 3]) is None

    def test_fewer_than_two_points(self):
        assert region_es._pearson([1.0], [2.0]) is None
        assert region_es._pearson([], []) is None

    def test_mismatched_lengths(self):
        assert region_es._pearson([1, 2, 3], [1, 2]) is None


def test_weather_sentiment_correlation_invalid_field(region_es_credentials):
    with pytest.raises(ValueError, match="weather_field"):
        region_es.weather_sentiment_correlation("melbourne", weather_field="humidity")


@patch.object(region_es, "iter_posts_batches")
def test_weather_sentiment_correlation_computes_over_batches(mock_iter, region_es_credentials):
    mock_iter.return_value = iter(
        [
            [
                {"weather": {"temp": 10.0}, "sentiment_score": -0.5},
                {"weather": {"temp": 30.0}, "sentiment_score": 0.5},
            ],
            [
                {"weather": {"temp": None}, "sentiment_score": 0.1},  # skipped: null weather field
                {"weather": {"temp": 20.0}, "sentiment_score": None},  # skipped: null sentiment
            ],
        ]
    )
    out = region_es.weather_sentiment_correlation("melbourne", weather_field="temp")
    assert out["weather_field"] == "temp"
    assert out["n"] == 2
    assert out["correlation"] == pytest.approx(1.0)
    # scanned=4 < max_documents=5000 default -> every matching doc was covered, not just
    # a recent slice, so this must NOT claim to be truncated/sampled.
    assert out["truncated"] is False
    assert "sampled" not in out["note"]
    assert "all 4 matching documents" in out["note"]


@patch.object(region_es, "iter_posts_batches")
def test_weather_sentiment_correlation_truncated_when_cap_reached(mock_iter, region_es_credentials):
    batch = [{"weather": {"temp": float(i)}, "sentiment_score": 0.1} for i in range(3)]
    mock_iter.return_value = iter([batch, batch, batch])  # 9 docs total, cap below that
    out = region_es.weather_sentiment_correlation("melbourne", weather_field="temp", max_documents=5)
    assert out["scanned"] == 5
    assert out["truncated"] is True
    assert "most recently created" in out["note"]
    assert "max_documents=5" in out["note"]
