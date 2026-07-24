"""COMP90024 Team 5 —ChengYuan Wu 1733129."""

import pytest

from backend.services import region_es


def test_normalize_region_slug_trims_and_lowercase():
    assert region_es.normalize_region_slug("  Melbourne  ") == "melbourne"


def test_normalize_region_slug_invalid():
    with pytest.raises(ValueError):
        region_es.normalize_region_slug("1melbourne")
    with pytest.raises(ValueError):
        region_es.normalize_region_slug("")
    with pytest.raises(ValueError):
        region_es.normalize_region_slug("melbourne cbd")
