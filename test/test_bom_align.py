"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Tests for ``roberta_analyst/bom_align.py`` (shared logic with mastodon's copy)."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_ROBERTA = ROOT / "backend" / "weather_harvester" / "roberta_analyst"
sys.path.insert(0, str(_ROBERTA))

import bom_align  # noqa: E402


def test_parse_rain_trace_mm():
    assert bom_align._parse_rain_trace_mm(None) == 0.0
    assert bom_align._parse_rain_trace_mm("") == 0.0
    assert bom_align._parse_rain_trace_mm("-") == 0.0
    assert bom_align._parse_rain_trace_mm("trace") == 0.0
    assert bom_align._parse_rain_trace_mm(1.5) == 1.5
    assert bom_align._parse_rain_trace_mm("2.25") == 2.25
    assert bom_align._parse_rain_trace_mm("not-a-number") == 0.0


def test_observation_time_utc():
    assert bom_align.observation_time_utc({}) is None
    assert bom_align.observation_time_utc({"aifstime_utc": "bad"}) is None
    t = bom_align.observation_time_utc({"aifstime_utc": "20250115120000"})
    assert t == datetime(2025, 1, 15, 12, 0, 0, tzinfo=timezone.utc)


def test_observation_row_to_weather_prefers_weather_then_cloud():
    wx = bom_align.observation_row_to_weather(
        {
            "weather": "Fine",
            "cloud": "-",
            "air_temp": 20,
            "rain_trace": "0",
            "local_date_time_full": "20250115120000",
        }
    )
    assert wx["condition"] == "Fine"
    assert wx["temp"] == 20
    assert wx["rainfall"] == 0.0
    assert wx["bom_observed_at"] == "20250115120000"

    cl = bom_align.observation_row_to_weather(
        {
            "weather": "-",
            "cloud": "Cloudy",
            "rain_trace": None,
            "aifstime_utc": "20250115120000",
        }
    )
    assert cl["condition"] == "Cloudy"

    unk = bom_align.observation_row_to_weather({"weather": "-", "cloud": "-"})
    assert unk["condition"] == "Unknown"


def test_nearest_obs_row_for_created_utc():
    rows = [
        {"aifstime_utc": "20250101000000"},
        {"aifstime_utc": "20250102000000"},
    ]
    # midpoint between two days in UTC
    post_ts = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp()
    best = bom_align.nearest_obs_row_for_created_utc(post_ts, rows)
    assert best is not None
    assert best["aifstime_utc"] == "20250101000000"


def test_nearest_obs_row_respects_max_gap(monkeypatch):
    monkeypatch.setenv("BOM_NEAREST_MAX_MINUTES", "1")
    rows = [{"aifstime_utc": "20250101000000"}]
    post_ts = datetime(2025, 6, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    assert bom_align.nearest_obs_row_for_created_utc(post_ts, rows) is None
    monkeypatch.delenv("BOM_NEAREST_MAX_MINUTES", raising=False)


def test_post_created_matches_bom_modes(monkeypatch):
    bom_local = datetime(2025, 1, 15, 14, 0, 0, tzinfo=bom_align.MEL)
    post_far = datetime(2025, 1, 10, 0, 0, 0, tzinfo=timezone.utc).timestamp()

    assert bom_align.post_created_matches_bom(post_far, bom_local, match_mode="nearest") is True
    assert bom_align.post_created_matches_bom(post_far, bom_local, match_mode="all") is True

    monkeypatch.setenv("BOM_POST_WINDOW_MINUTES", "30")
    assert bom_align.post_created_matches_bom(post_far, bom_local, match_mode="utc_window") is False

    assert bom_align.post_created_matches_bom(None, bom_local, match_mode="utc_window") is False

    # Same Melbourne calendar hour as bom_local
    post_same_hour = datetime(2025, 1, 15, 3, 30, 0, tzinfo=timezone.utc).timestamp()
    assert bom_align.post_created_matches_bom(post_same_hour, bom_local, match_mode="melbourne_hour") is True

    monkeypatch.delenv("BOM_POST_WINDOW_MINUTES", raising=False)
