"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Tests for ``migrate_enrich_to_cleaned.py`` helpers (no Elasticsearch)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_SERIAL = ROOT / "backend" / "weather_harvester" / "weather_data_serialization"
sys.path.insert(0, str(_SERIAL))

import migrate_enrich_to_cleaned as mig  # noqa: E402


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, None),
        ("2025-03-01T12:00:00", "2025-03-01"),
        ("2025-03-01", "2025-03-01"),
        ("x", None),
    ],
)
def test_bom_observed_at_to_date_key(raw, expected):
    assert mig.bom_observed_at_to_date_key(raw) == expected


def test_calendar_day_for_doc_prefers_bom_observed():
    src = {"weather": {"bom_observed_at": "2025-04-20T00:00:00"}, "post_created_at": "2025-01-01T00:00:00Z"}
    assert mig.calendar_day_for_doc(src) == "2025-04-20"


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, None),
        ("", None),
        ("clear", "clear"),
        ("RAIN", "Rain"),
        ("light showers", "Rain"),
        ("partly cloudy", "partly cloudy"),
        ("unknown", None),
    ],
)
def test_normalize_weather_condition_label(raw, expected):
    assert mig.normalize_weather_condition_label(raw) == expected


def test_finalize_weather_mutates_and_accepts():
    doc = {"weather": {"condition": "fine", "rainfall": "1.5"}}
    assert mig.finalize_weather(doc) is True
    assert doc["weather"]["condition"] == "clear"
    assert doc["weather"]["rainfall"] == 1.5


def test_finalize_weather_rejects_bad():
    assert mig.finalize_weather({"weather": {}}) is False
    assert mig.finalize_weather({}) is False


def test_apply_csv_weather():
    doc: dict = {}
    mig.apply_csv_weather(
        doc,
        {
            "temp": 19.0,
            "rainfall": 2.0,
            "condition": "Rain",
            "bom_observed_at": "2025-01-01",
        },
    )
    assert doc["weather"]["condition"] == "Rain"
    assert doc["weather"]["rainfall"] == 2.0
