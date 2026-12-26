"""Melbourne sentiment analytics (my part of a group project).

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


def test_clean_html_keeps_words_apart_and_decodes_entities():
    raw = "<p>Hello<br/>world</p><p>rain &amp; wind <a>#<span>melbourne</span></a></p>"
    assert fetch_mastodon.clean_html(raw) == "Hello world rain & wind #melbourne"
