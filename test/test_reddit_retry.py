"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Tests for Reddit GET retry helper (load ``fetch.py`` under a unique module name)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
_FETCH_PATH = ROOT / "backend" / "weather_harvester" / "roberta_analyst" / "fetch.py"


def _load_reddit_fetch():
    name = "reddit_roberta_fetch_for_tests"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _FETCH_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_reddit_get_with_retry_succeeds_second_attempt():
    rf = _load_reddit_fetch()
    ok = MagicMock()
    ok.status_code = 200
    bad = MagicMock()
    bad.status_code = 429
    with patch("time.sleep", MagicMock()):
        with patch.object(rf.requests, "get", side_effect=[bad, ok]) as m:
            r = rf._reddit_get_with_retry("http://u", {}, 5.0, retries=3)
    assert r.status_code == 200
    assert m.call_count == 2
