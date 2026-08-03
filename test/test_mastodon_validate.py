"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Mastodon ``validate_document_for_schema_v4`` (isolated import)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_MOD_PATH = ROOT / "backend" / "weather_harvester" / "mastodon" / "fetch_mastodon.py"


def _load_mastodon_fetch():
    name = "mastodon_fetch_tests_mod"
    if name in sys.modules:
        return sys.modules[name]
    parent = str(_MOD_PATH.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, _MOD_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_mastodon_validate_minimal_ok():
    mf = _load_mastodon_fetch()
    doc = {
        "post_created_at": "2025-01-01T00:00:00Z",
        "ingested_at": "2025-01-01T00:00:01Z",
        "post_id": "abc",
        "location": "Melbourne",
        "sentiment_score": 0.0,
        "sentiment_label": "neutral",
        "sentiment_model": "m",
        "sentiment_probs": {"negative": 0.0, "neutral": 1.0, "positive": 0.0},
        "weather": {
            "temp": 20.0,
            "condition": "clear",
            "rainfall": 0.0,
            "bom_observed_at": "20250101120000",
        },
        "social_platform": "Mastodon",
        "subreddit": "",
        "title": "t",
        "selftext": "",
        "permalink": "/p",
        "url": "https://example.com",
        "author": "u",
        "score": 0,
        "num_comments": 0,
    }
    assert mf.validate_document_for_schema_v4(doc) == []


def test_es_config_raises_without_credentials(monkeypatch):
    mf = _load_mastodon_fetch()
    monkeypatch.delenv("ELASTICSEARCH_USER", raising=False)
    monkeypatch.delenv("ELASTICSEARCH_PASSWORD", raising=False)
    try:
        mf._es_config()
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
