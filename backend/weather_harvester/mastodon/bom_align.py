"""
COMP90024 Team 5 — data harvester for Mastodon (ChengYuan Wu & student IDs:1733129).
Align Reddit post times with BOM observation time series.

The IDV60901 JSON feed returns multiple observations in one response
(typically dozens to hundreds of rows, around every 30 minutes depending
on station/product behavior).

By default, each Reddit post is matched to the nearest BOM observation
based on the post's `created_utc` timestamp.

Environment variables:
- BOM_POST_MATCH_MODE=nearest (default): no pre-filter; each post is
  matched to its nearest BOM row.
- BOM_POST_MATCH_MODE=melbourne_hour | utc_window | all:
  - melbourne_hour / utc_window: filter posts first, then match the
    remaining posts to nearest BOM rows.
  - all: no filtering; every post uses the latest BOM row (legacy/debug).
- BOM_NEAREST_MAX_MINUTES: optional integer max gap in minutes between
  post time and nearest observation. Posts beyond this threshold are skipped.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import requests

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        MEL = ZoneInfo("Australia/Melbourne")
    except ZoneInfoNotFoundError:  # e.g., Windows without tzdata installed.
        import tzdata  # noqa: F401

        MEL = ZoneInfo("Australia/Melbourne")

    def _to_mel(dt_naive: datetime) -> datetime:
        return dt_naive.replace(tzinfo=MEL)
except ImportError:
    import pytz

    MEL = pytz.timezone("Australia/Melbourne")

    def _to_mel(dt_naive: datetime) -> datetime:
        return MEL.localize(dt_naive)


def _nearest_max_gap_seconds() -> float | None:
    raw = os.environ.get("BOM_NEAREST_MAX_MINUTES", "").strip()
    if not raw:
        return None
    return float(raw) * 60.0


def _parse_rain_trace_mm(value):
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if s in ("", "-") or s.lower() == "trace":
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def observation_time_utc(obs: dict) -> datetime | None:
    """Convert BOM row `aifstime_utc` into a timezone-aware UTC datetime."""
    aif = obs.get("aifstime_utc")
    if not aif:
        return None
    try:
        return datetime.strptime(str(aif), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def bom_local_from_obs_row(obs: dict) -> datetime | None:
    local_full = obs.get("local_date_time_full")
    aif = obs.get("aifstime_utc")
    if local_full:
        try:
            return _to_mel(datetime.strptime(str(local_full), "%Y%m%d%H%M%S"))
        except ValueError:
            pass
    if aif:
        utc = observation_time_utc(obs)
        if utc is None:
            return None
        return utc.astimezone(MEL)
    return None


def observation_row_to_weather(obs: dict) -> dict:
    wx = obs.get("weather")
    cloud = obs.get("cloud")
    if wx and wx != "-":
        condition = wx
    elif cloud and cloud != "-":
        condition = cloud
    else:
        condition = "Unknown"

    return {
        "temp": obs.get("air_temp"),
        "condition": condition,
        "rainfall": _parse_rain_trace_mm(obs.get("rain_trace")),
        "bom_observed_at": obs.get("local_date_time_full") or obs.get("aifstime_utc"),
    }


def fetch_bom_observation_series(
    bom_url: str = "http://www.bom.gov.au/fwo/IDV60901/IDV60901.94866.json",
    user_agent: str = "Mozilla/5.0 (Unimelb CCC Assignment)",
):
    """Fetch full BOM observations.data time series; return None on failure."""
    headers = {"User-Agent": user_agent}
    try:
        res = requests.get(bom_url, headers=headers, timeout=15)
        data = res.json()
        rows = data.get("observations", {}).get("data")
        if not isinstance(rows, list) or len(rows) == 0:
            return None
        return rows
    except Exception:
        return None


def nearest_obs_row_for_created_utc(
    created_utc: float | int | None,
    observations: list[dict],
) -> dict | None:
    """Return the BOM row nearest to a post's UTC creation time."""
    if created_utc is None or not observations:
        return None
    post_utc = datetime.fromtimestamp(float(created_utc), tz=timezone.utc)
    max_gap = _nearest_max_gap_seconds()

    best_obs: dict | None = None
    best_gap_sec: float | None = None

    for obs in observations:
        t = observation_time_utc(obs)
        if t is None:
            continue
        gap = abs((post_utc - t).total_seconds())
        if best_gap_sec is None or gap < best_gap_sec:
            best_gap_sec = gap
            best_obs = obs

    if best_obs is None:
        return None
    if max_gap is not None and best_gap_sec is not None and best_gap_sec > max_gap:
        return None
    return best_obs


def post_created_matches_bom(
    created_utc: float | int | None,
    bom_local: datetime,
    *,
    match_mode: str | None = None,
    window_minutes: int | None = None,
) -> bool:
    """Evaluate whether a post time matches the latest BOM row under match_mode."""
    mode = (match_mode or os.environ.get("BOM_POST_MATCH_MODE", "nearest")).strip().lower()
    if mode in ("nearest", "all"):
        return True
    if created_utc is None:
        return False

    post_utc = datetime.fromtimestamp(float(created_utc), tz=timezone.utc)

    if mode == "utc_window":
        w = window_minutes
        if w is None:
            w = int(os.environ.get("BOM_POST_WINDOW_MINUTES", "30"))
        bom_utc = bom_local.astimezone(timezone.utc)
        delta_sec = abs((post_utc - bom_utc).total_seconds())
        return delta_sec <= w * 60

    if mode == "melbourne_hour":
        post_local = post_utc.astimezone(MEL)
        return post_local.date() == bom_local.date() and post_local.hour == bom_local.hour

    return True
