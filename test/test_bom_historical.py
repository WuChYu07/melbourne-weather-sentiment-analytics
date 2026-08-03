"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

Tests for ``roberta_analyst/bom_historical.py`` (DWO helpers)."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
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


def test_resolve_city_profile_melbourne_default():
    p = bom_historical.resolve_city_profile()
    assert p.name == "Melbourne"
    assert p.station_code == "IDCJDW3050"
    assert p.timezone_name == "Australia/Melbourne"
    assert p.filename_sep == "."


def test_resolve_city_profile_sydney_and_brisbane():
    sydney = bom_historical.resolve_city_profile("Sydney")
    assert sydney.name == "Sydney"
    assert sydney.station_code == "Sydney"
    assert sydney.timezone_name == "Australia/Sydney"
    assert sydney.filename_sep == "_"
    assert sydney.cache_dir.name == "BOM_Sydney"

    brisbane = bom_historical.resolve_city_profile("brisbane")
    assert brisbane.name == "Brisbane"
    assert brisbane.timezone_name == "Australia/Brisbane"
    assert brisbane.cache_dir.name == "BOM_Brisbane"


def test_resolve_city_profile_unknown_falls_back_to_melbourne(caplog):
    p = bom_historical.resolve_city_profile("atlantis")
    assert p.name == "Melbourne"


def test_resolve_city_profile_env_overrides_win(monkeypatch):
    monkeypatch.setenv("BOM_DWO_STATION_CODE", "CUSTOM123")
    monkeypatch.setenv("BOM_LOCAL_TIMEZONE", "Australia/Perth")
    p = bom_historical.resolve_city_profile("sydney")
    assert p.station_code == "CUSTOM123"
    assert p.timezone_name == "Australia/Perth"
    # filename_sep/cache_dir still come from the sydney profile (env doesn't override those)
    assert p.filename_sep == "_"
    monkeypatch.delenv("BOM_DWO_STATION_CODE", raising=False)
    monkeypatch.delenv("BOM_LOCAL_TIMEZONE", raising=False)


def test_resolve_city_profile_env_bom_city(monkeypatch):
    monkeypatch.setenv("BOM_CITY", "brisbane")
    p = bom_historical.resolve_city_profile()
    assert p.name == "Brisbane"
    monkeypatch.delenv("BOM_CITY", raising=False)


def test_post_created_to_local_date_with_explicit_tz():
    # Melbourne observes DST (UTC+11 in January) but Brisbane does not (UTC+10 year-round),
    # so a timestamp in the UTC+10..+11 gap lands on different calendar dates.
    brisbane_tz = bom_historical.resolve_city_profile("brisbane").tzinfo()
    ts = datetime(2025, 1, 15, 13, 30, 0, tzinfo=timezone.utc).timestamp()
    iso_default = bom_historical.post_created_to_local_date(ts)  # Melbourne: 2025-01-16 00:30
    iso_brisbane = bom_historical.post_created_to_local_date(ts, tz=brisbane_tz)  # Brisbane: 2025-01-15 23:30
    assert iso_default != iso_brisbane


def test_legacy_simple_cache_path_separator(tmp_path):
    dot_path = bom_historical._legacy_simple_cache_path(
        "IDCJDW3050", "202504", cache_dir=tmp_path, sep="."
    )
    assert dot_path.name == "IDCJDW3050.202504.csv"
    underscore_path = bom_historical._legacy_simple_cache_path(
        "Sydney", "202504", cache_dir=tmp_path, sep="_"
    )
    assert underscore_path.name == "Sydney_202504.csv"
