"""
ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
Historical BOM weather fetcher (Daily Weather Observations / DWO).

Why this file exists:
- The realtime BOM JSON (used by `bom_align.py`) only covers the last ~72 hours.
- BOM publishes per-month CSV "Daily Weather Observations" per station, going back many years.
- This module downloads those monthly CSVs and builds an in-memory date->weather index,
  so historical Reddit posts can be daily-aligned to BOM weather.

URL pattern:
    http://www.bom.gov.au/climate/dwo/{YYYYMM}/text/{STATION}.{YYYYMM}.csv

Multi-city support: ``CITY_PROFILES`` bundles the station code / timezone / local CSV
cache directory / cache-filename separator that used to be forked into separate
``bom_historical_Sydney.py`` / ``bom_historical_Brisbane.py`` copies. Call
``resolve_city_profile("sydney")`` (or set env ``BOM_CITY=sydney``) and pass the
result as ``profile=`` to `fetch_dwo_csv` / `build_daily_index` / the date-alignment
helpers below. Every function's ``profile=None`` default reproduces today's Melbourne
behaviour exactly (module-level ``DEFAULT_STATION_CODE`` / ``LOCAL_TZ`` /
``LOCAL_CACHE_DIR``, unchanged) so existing single-city callers need no changes.

Explicit env vars still win over a profile's built-in defaults, same precedence as
before: BOM_DWO_STATION_CODE, BOM_LOCAL_TIMEZONE, BOM_DWO_CACHE_DIR.

Other env vars:
    BOM_DWO_CACHE_DIR — folder containing pre-downloaded {STATION}.{YYYYMM}.csv files.
    BOM_LOCAL_TIMEZONE — IANA tz for aligning post timestamps to calendar days (default
        Australia/Melbourne). Use Australia/Sydney when matching Sydney BOM CSVs.
    BOM_CITY — melbourne (default) | sydney | brisbane. Selects a CITY_PROFILES entry
        for resolve_city_profile() when no explicit city is passed.

Daily CSV columns we care about:
    "Date" (YYYY-MM-DD)
    "Minimum temperature (°C)"
    "Maximum temperature (°C)"
    "Rainfall (mm)"

Output shape (compatible with bom_align.observation_row_to_weather):
    {
        "temp": float | None,        # daily average of min/max
        "rainfall": float,
        "condition": str,  # Rain | clear | cloudy | partly cloudy | mostly clear | mostly cloudy
        "bom_observed_at": "YYYY-MM-DD",
    }
"""

from __future__ import annotations

import csv
import io
import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import requests

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None  # type: ignore[assignment]

import pytz

logger = logging.getLogger(__name__)

DEFAULT_STATION_CODE = os.environ.get("BOM_DWO_STATION_CODE", "IDCJDW3050")
BOM_USER_AGENT = os.environ.get(
    "BOM_USER_AGENT",
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
)
BOM_DWO_BASE = "http://www.bom.gov.au/climate/dwo"
_THIS_DIR = Path(__file__).resolve().parent
LOCAL_CACHE_DIR = Path(
    os.environ.get("BOM_DWO_CACHE_DIR", str(_THIS_DIR / "_bom_dwo_cache"))
)


def _bom_headers(station_code: str) -> dict:
    """Browser-like headers; BOM 403s on bare 'requests' UA without Accept/Referer."""
    return {
        "User-Agent": BOM_USER_AGENT,
        "Accept": "text/csv,text/plain,*/*;q=0.9",
        "Accept-Language": "en-AU,en;q=0.9",
        "Referer": f"http://www.bom.gov.au/climate/dwo/{station_code}.shtml",
        "Connection": "keep-alive",
    }


def _resolve_tzinfo(tz_name: str, fallback_name: str = "Australia/Melbourne"):
    """Resolve an IANA tz name (zoneinfo, falling back to pytz), else fallback_name."""
    if ZoneInfo is not None:
        try:
            return ZoneInfo(tz_name)
        except Exception:
            logger.warning("Invalid timezone %r; falling back to %s", tz_name, fallback_name)
            try:
                return ZoneInfo(fallback_name)
            except Exception:
                pass
    try:
        return pytz.timezone(tz_name)
    except Exception:
        logger.warning("Invalid timezone %r; falling back to %s", tz_name, fallback_name)
        return pytz.timezone(fallback_name)


def _local_tz():
    """Australia/Melbourne by default; set BOM_LOCAL_TIMEZONE for Sydney or other cities."""
    tz_name = (os.environ.get("BOM_LOCAL_TIMEZONE") or "Australia/Melbourne").strip()
    return _resolve_tzinfo(tz_name)


LOCAL_TZ = _local_tz()


@dataclass(frozen=True)
class CityProfile:
    """Bundles the per-city defaults that used to be forked into separate
    bom_historical_{Sydney,Brisbane}.py files: station code, timezone, local CSV
    cache directory, and the legacy cache-filename separator."""

    name: str
    station_code: str
    timezone_name: str
    cache_dir: Path
    filename_sep: str  # "." for Melbourne's legacy cache naming, "_" for Sydney/Brisbane

    def tzinfo(self):
        return _resolve_tzinfo(self.timezone_name)


CITY_PROFILES: Dict[str, CityProfile] = {
    "melbourne": CityProfile(
        name="Melbourne",
        station_code="IDCJDW3050",
        timezone_name="Australia/Melbourne",
        cache_dir=_THIS_DIR / "_bom_dwo_cache",
        filename_sep=".",
    ),
    "sydney": CityProfile(
        name="Sydney",
        station_code="Sydney",
        timezone_name="Australia/Sydney",
        cache_dir=_THIS_DIR.parent / "BOM_Sydney",
        filename_sep="_",
    ),
    "brisbane": CityProfile(
        name="Brisbane",
        station_code="Brisbane",
        timezone_name="Australia/Brisbane",
        cache_dir=_THIS_DIR.parent / "BOM_Brisbane",
        filename_sep="_",
    ),
}


def resolve_city_profile(city: Optional[str] = None) -> CityProfile:
    """Look up a CityProfile by slug (case-insensitive); unknown cities log a warning
    and fall back to Melbourne. ``city`` defaults to env BOM_CITY, then "melbourne".

    Explicit env vars (BOM_DWO_STATION_CODE / BOM_LOCAL_TIMEZONE / BOM_DWO_CACHE_DIR)
    still override the resolved profile's fields, same precedence the single-city
    module globals have always had.
    """
    key = (city or os.environ.get("BOM_CITY") or "melbourne").strip().lower()
    base = CITY_PROFILES.get(key)
    if base is None:
        logger.warning("Unknown BOM city %r; falling back to melbourne profile", key)
        base = CITY_PROFILES["melbourne"]

    station_code = os.environ.get("BOM_DWO_STATION_CODE", "").strip() or base.station_code
    tz_name = os.environ.get("BOM_LOCAL_TIMEZONE", "").strip() or base.timezone_name
    cache_dir_env = os.environ.get("BOM_DWO_CACHE_DIR", "").strip()
    cache_dir = Path(cache_dir_env) if cache_dir_env else base.cache_dir

    return CityProfile(
        name=base.name,
        station_code=station_code,
        timezone_name=tz_name,
        cache_dir=cache_dir,
        filename_sep=base.filename_sep,
    )


def _parse_float(s: str) -> Optional[float]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_dwo_date_cell(raw: str) -> Optional[date]:
    """BOM DWO sometimes uses single-digit days (e.g. 2025-04-1)."""
    s = (raw or "").strip().strip(",")
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        pass
    parts = s.replace("/", "-").split("-")
    if len(parts) == 3:
        try:
            y, mo, d = int(parts[0]), int(parts[1]), int(parts[2])
            return date(y, mo, d)
        except ValueError:
            return None
    return None


def derive_dwo_condition(
    rain_mm: Optional[float],
    okta_9am: Optional[float],
    okta_3pm: Optional[float],
    *,
    rain_threshold_mm: float = 0.2,
) -> str:
    """Map DWO rain + cloud oktas to six canonical labels (team vocabulary)."""
    r = float(rain_mm) if rain_mm is not None else 0.0
    if r >= rain_threshold_mm:
        return "Rain"
    oktas: list[float] = []
    for v in (okta_9am, okta_3pm):
        if v is None:
            continue
        try:
            oktas.append(float(v))
        except (TypeError, ValueError):
            continue
    if not oktas:
        return "clear"
    avg = sum(oktas) / len(oktas)
    if avg < 1.6:
        return "mostly clear"
    if avg < 3.2:
        return "clear"
    if avg < 4.8:
        return "partly cloudy"
    if avg < 6.4:
        return "mostly cloudy"
    return "cloudy"


def iso_datetime_to_local_date(iso_s: Optional[str], *, tz=None) -> Optional[str]:
    """Parse ISO datetime (optional trailing Z) to local calendar date.

    ``tz`` defaults to LOCAL_TZ (Melbourne unless BOM_LOCAL_TIMEZONE is set); pass
    ``profile.tzinfo()`` explicitly to align against a different city's calendar day.
    """
    if not iso_s or not isinstance(iso_s, str):
        return None
    s = iso_s.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local = dt.astimezone(tz or LOCAL_TZ)
    return local.date().isoformat()


# Backward-compatible name (still honours BOM_LOCAL_TIMEZONE).
iso_datetime_to_melbourne_date = iso_datetime_to_local_date


def _dwo_candidate_urls(year: int, month: int, station_code: str) -> list[str]:
    """Try multiple URL shapes; BOM sometimes serves DWO under /textvsd/ or moves months to hsd."""
    yyyymm = f"{year:04d}{month:02d}"
    return [
        f"{BOM_DWO_BASE}/{yyyymm}/text/{station_code}.{yyyymm}.csv",
        f"{BOM_DWO_BASE}/{yyyymm}/textvsd/{station_code}.{yyyymm}.csv",
        f"http://www.bom.gov.au/ftp/anon/home/ncc/www/changeDailies/sof/{yyyymm}/products/ssd/{station_code}.{yyyymm}.csv",
    ]


def _cache_path_url(url: str, station_code: str, yyyymm: str, *, cache_dir: Optional[Path] = None) -> Path:
    """Unique cache filename per URL shape so different endpoints do not collide."""
    target_dir = cache_dir or LOCAL_CACHE_DIR
    safe = url.replace(":", "_").replace("/", "_")[-120:]
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"{station_code}.{yyyymm}.{safe}.csv"


def _try_fetch_url(url: str, station_code: str, yyyymm: str, timeout: float) -> Optional[str]:
    headers = _bom_headers(station_code)
    last_status: Optional[int] = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            logger.warning(
                "BOM DWO fetch failed %s (attempt %d): %s", url, attempt + 1, e,
            )
            time.sleep(1.5 * (attempt + 1))
            continue

        last_status = r.status_code
        if r.status_code == 200:
            return r.text
        if r.status_code == 404:
            return None
        if r.status_code in (403, 429, 503):
            logger.info(
                "BOM DWO %s for %s (attempt %d/3); backing off",
                r.status_code, url, attempt + 1,
            )
            time.sleep(2.0 * (attempt + 1))
            continue
        logger.warning("BOM DWO unexpected status %s for %s", r.status_code, url)
        return None
    logger.warning("BOM DWO gave up for %s (last status=%s)", url, last_status)
    return None


def _legacy_simple_cache_path(
    station_code: str, yyyymm: str, *, cache_dir: Optional[Path] = None, sep: str = "."
) -> Path:
    """Colleague / GitLab layout: place e.g. IDCJDW3050.202504.csv (Melbourne, sep=".")
    or Sydney_202504.csv (Sydney/Brisbane, sep="_") under the cache dir."""
    target_dir = cache_dir or LOCAL_CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"{station_code}{sep}{yyyymm}.csv"


def _read_csv_text(path: Path) -> str:
    """BOM DWO files may be UTF-8, UTF-8 BOM, Windows cp1252, or Latin-1 (degree symbol etc.)."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def fetch_dwo_csv(
    year: int,
    month: int,
    station_code: Optional[str] = None,
    use_cache: bool = True,
    timeout: float = 30.0,
    *,
    profile: Optional[CityProfile] = None,
) -> Optional[str]:
    """Download a monthly DWO CSV, optionally cached on disk. Returns text or None if unavailable.

    ``profile`` (from `resolve_city_profile`) supplies the cache directory and legacy
    cache-filename separator for non-Melbourne cities; ``station_code`` still wins if
    passed explicitly, matching the original single-city API.
    """
    station_code = station_code or (profile.station_code if profile else DEFAULT_STATION_CODE)
    cache_dir = profile.cache_dir if profile else LOCAL_CACHE_DIR
    sep = profile.filename_sep if profile else "."
    yyyymm = f"{year:04d}{month:02d}"

    if use_cache:
        legacy = _legacy_simple_cache_path(station_code, yyyymm, cache_dir=cache_dir, sep=sep)
        if legacy.exists():
            logger.info("BOM DWO using local file from cache: %s", legacy.name)
            return _read_csv_text(legacy)

    urls = _dwo_candidate_urls(year, month, station_code)

    for url in urls:
        cache = _cache_path_url(url, station_code, yyyymm, cache_dir=cache_dir)
        if use_cache and cache.exists():
            return _read_csv_text(cache)

        logger.info("BOM DWO fetch: %s", url)
        text = _try_fetch_url(url, station_code, yyyymm, timeout=timeout)
        if not text:
            continue

        if use_cache:
            try:
                cache.write_text(text, encoding="utf-8")
            except OSError as e:
                logger.warning("Failed to cache DWO csv (%s): %s", cache, e)
        return text

    logger.info("BOM DWO not available for %d-%02d %s (all URL candidates 404 or failed)", year, month, station_code)
    return None


def parse_dwo_csv(text: str) -> Dict[str, dict]:
    """Parse a BOM DWO monthly CSV and return { 'YYYY-MM-DD': weather_dict }."""
    out: Dict[str, dict] = {}
    if not text:
        return out

    reader = csv.reader(io.StringIO(text))
    header_idx = None
    header: list[str] = []

    rows = list(reader)
    for i, row in enumerate(rows):
        joined = ",".join(c.strip() for c in row).lower()
        if "date" in joined and ("minimum temperature" in joined or "maximum temperature" in joined):
            header_idx = i
            header = [c.strip() for c in row]
            break

    if header_idx is None:
        logger.warning("DWO CSV: header row not found; cannot parse")
        return out

    def find_col(name_substr: str) -> Optional[int]:
        target = name_substr.lower()
        for idx, name in enumerate(header):
            if target in name.lower():
                return idx
        return None

    col_date = find_col("date")
    col_min = find_col("minimum temperature")
    col_max = find_col("maximum temperature")
    col_rain = find_col("rainfall")
    col_9am_oktas = find_col("9am cloud amount")
    col_3pm_oktas = find_col("3pm cloud amount")

    if col_date is None:
        logger.warning("DWO CSV: 'Date' column not found")
        return out

    for row in rows[header_idx + 1 :]:
        if not row or len(row) <= col_date:
            continue
        date_s = (row[col_date] or "").strip()
        if not date_s:
            continue
        d = _parse_dwo_date_cell(date_s)
        if d is None:
            continue

        t_min = _parse_float(row[col_min]) if col_min is not None and col_min < len(row) else None
        t_max = _parse_float(row[col_max]) if col_max is not None and col_max < len(row) else None
        rain = _parse_float(row[col_rain]) if col_rain is not None and col_rain < len(row) else None
        ok_9 = _parse_float(row[col_9am_oktas]) if col_9am_oktas is not None and col_9am_oktas < len(row) else None
        ok_3 = _parse_float(row[col_3pm_oktas]) if col_3pm_oktas is not None and col_3pm_oktas < len(row) else None

        if t_min is not None and t_max is not None:
            temp = (t_min + t_max) / 2.0
        elif t_max is not None:
            temp = t_max
        elif t_min is not None:
            temp = t_min
        else:
            temp = None

        condition = derive_dwo_condition(rain, ok_9, ok_3)

        out[d.isoformat()] = {
            "temp": temp,
            "temp_min": t_min,
            "temp_max": t_max,
            "rainfall": float(rain) if rain is not None else 0.0,
            "condition": condition,
            "bom_observed_at": d.isoformat(),
        }

    return out


def _iter_year_months(start: date, end: date) -> Iterable[Tuple[int, int]]:
    """Yield (year, month) inclusive between start and end."""
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1


def build_daily_index(
    start_date: date,
    end_date: date,
    station_code: Optional[str] = None,
    use_cache: bool = True,
    *,
    profile: Optional[CityProfile] = None,
) -> Dict[str, dict]:
    """Download all monthly DWO CSVs covering [start_date, end_date] and merge into a date->weather dict."""
    station_code = station_code or (profile.station_code if profile else DEFAULT_STATION_CODE)
    daily: Dict[str, dict] = {}
    fetched_months = 0
    skipped_months = 0
    for y, m in _iter_year_months(start_date, end_date):
        text = fetch_dwo_csv(y, m, station_code=station_code, use_cache=use_cache, profile=profile)
        if not text:
            skipped_months += 1
            continue
        fetched_months += 1
        daily.update(parse_dwo_csv(text))
    logger.info(
        "BOM DWO daily index built: station=%s months_fetched=%d months_skipped=%d days=%d",
        station_code, fetched_months, skipped_months, len(daily),
    )
    return daily


def post_created_to_local_date(created_utc: float | int | str, *, tz=None) -> Optional[str]:
    """Convert Reddit-style created_utc to local calendar date ('YYYY-MM-DD').

    ``tz`` defaults to LOCAL_TZ (Melbourne unless BOM_LOCAL_TIMEZONE is set); pass
    ``profile.tzinfo()`` explicitly to align against a different city's calendar day.
    """
    if created_utc is None or created_utc == "":
        return None
    try:
        ts = float(created_utc)
    except (TypeError, ValueError):
        return None
    dt_utc = datetime.fromtimestamp(ts, tz=timezone.utc)
    dt_local = dt_utc.astimezone(tz or LOCAL_TZ)
    return dt_local.date().isoformat()


def daily_weather_for_post(created_utc, daily_index: Dict[str, dict], *, tz=None) -> Optional[dict]:
    """Look up the daily weather for the post's local date. Returns None if missing."""
    iso = post_created_to_local_date(created_utc, tz=tz)
    if not iso:
        return None
    return daily_index.get(iso)


def daily_weather_for_post_with_fallback(
    created_utc,
    daily_index: Dict[str, dict],
    fallback_days: int = 1,
    *,
    tz=None,
) -> Optional[dict]:
    """Look up daily weather; if missing, try +/- N days (defaults to 1)."""
    iso = post_created_to_local_date(created_utc, tz=tz)
    if not iso:
        return None
    if iso in daily_index:
        return daily_index[iso]
    if fallback_days > 0:
        d0 = date.fromisoformat(iso)
        for delta in range(1, fallback_days + 1):
            for sign in (-1, 1):
                d = d0 + timedelta(days=sign * delta)
                key = d.isoformat()
                if key in daily_index:
                    return daily_index[key]
    return None
