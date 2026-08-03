"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Mastodon-specific helpers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_MAST = ROOT / "backend" / "weather_harvester" / "mastodon"
sys.path.insert(0, str(_MAST))

import fetch_mastodon  # noqa: E402


def test_clean_html_strips_tags():
    assert fetch_mastodon.clean_html("<p>Hello</p>") == "Hello"
    assert fetch_mastodon.clean_html("") == ""
