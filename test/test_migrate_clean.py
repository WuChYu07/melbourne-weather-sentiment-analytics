"""COMP90024 Team 5 —ChengYuan Wu 1733129."""

import sys
from pathlib import Path

import pytest

_SERIAL = (
    Path(__file__).resolve().parent.parent
    / "backend"
    / "weather_harvester"
    / "weather_data_serialization"
)
sys.path.insert(0, str(_SERIAL))
import migrate_clean  # noqa: E402


@pytest.mark.parametrize(
    "source,expect_exclude",
    [
        ({}, True),
        ({"weather": "not-a-dict"}, True),
        ({"weather": {}}, True),
        ({"weather": {"condition": None}}, True),
        ({"weather": {"condition": ""}}, True),
        ({"weather": {"condition": "unknown"}}, True),
        ({"weather": {"condition": "(blank)"}}, True),
        ({"weather": {"condition": "clear"}}, False),
        ({"weather": {"condition": "Rain"}}, False),
    ],
)
def test_should_exclude_document(source, expect_exclude):
    assert migrate_clean.should_exclude_document(source) is expect_exclude
