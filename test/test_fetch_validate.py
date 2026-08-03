"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Tests for ``roberta_analyst/fetch.py`` document validation (no Reddit/BOM)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_FETCH_PATH = ROOT / "backend" / "weather_harvester" / "roberta_analyst" / "fetch.py"


def _load_fetch():
    name = "reddit_roberta_fetch_validate_tests"
    if name in sys.modules:
        return sys.modules[name]
    roberta = str(_FETCH_PATH.parent)
    if roberta not in sys.path:
        sys.path.insert(0, roberta)
    spec = importlib.util.spec_from_file_location(name, _FETCH_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


reddit_fetch = _load_fetch()


def _minimal_valid_doc():
    return {
        "post_created_at": "2025-01-01T00:00:00Z",
        "ingested_at": "2025-01-01T00:00:01Z",
        "post_id": "abc",
        "location": "Melbourne",
        "sentiment_score": 0.1,
        "sentiment_label": "neutral",
        "sentiment_model": "m",
        "sentiment_probs": {"negative": 0.1, "neutral": 0.8, "positive": 0.1},
        "weather": {
            "temp": 20.0,
            "condition": "clear",
            "rainfall": 0.0,
            "bom_observed_at": "20250101120000",
        },
        "social_platform": "Reddit",
        "subreddit": "melbourne",
        "title": "t",
        "selftext": "",
        "permalink": "/p",
        "url": "https://example.com",
        "author": "u",
        "score": 1,
        "num_comments": 0,
    }


def test_validate_document_for_schema_v4_ok():
    assert reddit_fetch.validate_document_for_schema_v4(_minimal_valid_doc()) == []


def test_validate_document_for_schema_v4_missing_keys():
    d = _minimal_valid_doc()
    del d["post_id"]
    errs = reddit_fetch.validate_document_for_schema_v4(d)
    assert any("post_id" in e for e in errs)


def test_validate_document_for_schema_v4_bad_sentiment_label():
    d = _minimal_valid_doc()
    d["sentiment_label"] = "happy"
    errs = reddit_fetch.validate_document_for_schema_v4(d)
    assert any("sentiment_label" in e for e in errs)


def test_validate_document_for_schema_v4_bad_weather_rainfall():
    d = _minimal_valid_doc()
    d["weather"]["rainfall"] = "lots"
    errs = reddit_fetch.validate_document_for_schema_v4(d)
    assert any("rainfall" in e for e in errs)


def test_elasticsearch_config_raises_without_credentials(monkeypatch):
    monkeypatch.delenv("ELASTICSEARCH_USER", raising=False)
    monkeypatch.delenv("ELASTICSEARCH_PASSWORD", raising=False)
    with pytest.raises(RuntimeError):
        reddit_fetch._elasticsearch_config()
