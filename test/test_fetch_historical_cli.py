"""Melbourne sentiment analytics (my part of a group project).

Tests for ``roberta_analyst/fetch_historical.py`` argument parsing / city-profile
derivation (no Reddit/BOM/ES network calls)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_FETCH_HISTORICAL_PATH = (
    ROOT / "backend" / "weather_harvester" / "roberta_analyst" / "fetch_historical.py"
)


def _load_fetch_historical():
    name = "fetch_historical_cli_tests"
    if name in sys.modules:
        return sys.modules[name]
    roberta = str(_FETCH_HISTORICAL_PATH.parent)
    if roberta not in sys.path:
        sys.path.insert(0, roberta)
    spec = importlib.util.spec_from_file_location(name, _FETCH_HISTORICAL_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fetch_historical = _load_fetch_historical()

_ENV_KEYS_TO_ISOLATE = (
    "BOM_CITY",
    "REDDIT_SUBREDDIT",
    "BOM_DWO_STATION_CODE",
    "BOM_LOCAL_TIMEZONE",
    "BOM_DWO_CACHE_DIR",
)


def _clear_city_env(monkeypatch):
    for key in _ENV_KEYS_TO_ISOLATE:
        monkeypatch.delenv(key, raising=False)


def test_parse_args_defaults_to_melbourne(monkeypatch):
    _clear_city_env(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["fetch_historical.py"])
    args = fetch_historical.parse_args()
    assert args.city == "melbourne"
    assert args.subreddit == "melbourne"
    assert args.location == "Melbourne"
    assert args.station_code == "IDCJDW3050"


def test_parse_args_city_sydney_derives_defaults(monkeypatch):
    _clear_city_env(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["fetch_historical.py", "--city", "sydney"])
    args = fetch_historical.parse_args()
    assert args.city == "sydney"
    assert args.subreddit == "sydney"
    assert args.location == "Sydney"
    assert args.station_code == "Sydney"


def test_parse_args_city_brisbane_with_explicit_subreddit_override(monkeypatch):
    _clear_city_env(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["fetch_historical.py", "--city", "brisbane", "--subreddit", "queensland"]
    )
    args = fetch_historical.parse_args()
    assert args.city == "brisbane"
    assert args.subreddit == "queensland"
    assert args.location == "Brisbane"


def test_parse_args_env_bom_city(monkeypatch):
    _clear_city_env(monkeypatch)
    monkeypatch.setenv("BOM_CITY", "sydney")
    monkeypatch.setattr(sys, "argv", ["fetch_historical.py"])
    args = fetch_historical.parse_args()
    assert args.city == "sydney"
    assert args.location == "Sydney"


def test_elasticsearch_config_raises_without_credentials(monkeypatch):
    monkeypatch.delenv("ELASTICSEARCH_USER", raising=False)
    monkeypatch.delenv("ELASTICSEARCH_PASSWORD", raising=False)
    try:
        fetch_historical._elasticsearch_config()
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_until_date_is_inclusive(monkeypatch):
    _clear_city_env(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["fetch_historical.py", "--until", "2023-05-02"])
    seen = {}

    def fake_collect(*args, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(fetch_historical, "collect_reddit_history", fake_collect)
    fetch_historical.main()
    # 2023-05-02T23:59:59Z
    assert seen["until_epoch"] == 1683071999
