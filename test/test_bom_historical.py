"""COMP90024 Team 5 —ChengYuan Wu 1733129.

Tests for ``roberta_analyst/bom_historical.py`` (DWO helpers)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_ROBERTA = ROOT / "backend" / "weather_harvester" / "roberta_analyst"
sys.path.insert(0, str(_ROBERTA))

import bom_historical  # noqa: E402


@pytest.mark.parametrize(
    "rain,ok9,ok3,expected",
    [
        (1.0, None, None, "Rain"),
        (0.0, None, None, "clear"),
        (0.0, 0.0, 0.0, "mostly clear"),
        (0.0, 2.0, 2.0, "clear"),
        (0.0, 4.0, 4.0, "partly cloudy"),
        (0.0, 6.0, 6.0, "mostly cloudy"),
        (0.0, 8.0, 8.0, "cloudy"),
    ],
)
def test_derive_dwo_condition(rain, ok9, ok3, expected):
    assert bom_historical.derive_dwo_condition(rain, ok9, ok3) == expected


def test_derive_dwo_condition_rain_threshold():
    assert bom_historical.derive_dwo_condition(0.19, 8.0, 8.0, rain_threshold_mm=0.2) != "Rain"
    assert bom_historical.derive_dwo_condition(0.2, 0.0, 0.0, rain_threshold_mm=0.2) == "Rain"


def test_iso_datetime_to_local_date_utc_z():
    d = bom_historical.iso_datetime_to_melbourne_date("2024-06-15T00:00:00Z")
    assert d is not None
    assert len(d) == 10


def test_iso_datetime_to_local_date_invalid():
    assert bom_historical.iso_datetime_to_melbourne_date("") is None
    assert bom_historical.iso_datetime_to_melbourne_date(None) is None
    assert bom_historical.iso_datetime_to_melbourne_date("not-a-date") is None


def test_parse_dwo_date_cell_private():
    assert bom_historical._parse_dwo_date_cell("2025-04-15") is not None
    assert bom_historical._parse_dwo_date_cell("2025-04-1") is not None
    assert bom_historical._parse_dwo_date_cell("") is None
