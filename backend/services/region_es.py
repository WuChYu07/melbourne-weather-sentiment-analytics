"""
ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
Regional Elasticsearch helpers.

Elasticsearch helpers for per-city weather/sentiment harvester indices.

Separate from `services/es.py` (a teammate's module, not included in this extract —
see repo README). Designed so adding a new city is mostly: new harvester index name +
same API path with a different `region` slug.

Index resolution (first match wins):
  1. REGION_INDEX_MAP — JSON object (env), e.g.
     {"melbourne":"melbourne_sentiment_v4","sydney":"sydney_sentiment_v4"}
  2. region_defaults.json next to this file — optional keys:
       index_map — per-slug index names; shared_index — one index for all regions;
       location_map — slug → exact ES ``location`` keyword for shared_index mode.
     Lets you avoid REGION_* env vars by committing config (credentials still use env).
  3. SENTIMENT_SHARED_INDEX — same as region_defaults.json ``shared_index``
  4. SENTIMENT_INDEX_TEMPLATE — default "{region}_sentiment_v4"
     (melbourne → melbourne_sentiment_v4). No config needed if every city uses that naming.

Shared-index mode (env OR region_defaults.json shared_index):
  Filter documents with ``term`` on field ``location``. Mapping from env REGION_LOCATION_MAP,
  else region_defaults.json ``location_map``, else ``region_slug.title()`` (Melbourne, Sydney).

Timezone (used by ``sentiment_by_day`` to bucket by *local* calendar day, not UTC):
  Mapping from env REGION_TIMEZONE_MAP, else region_defaults.json ``timezone_map``, else
  a small built-in default for melbourne/sydney/brisbane, else "Australia/Melbourne".

Environment:
  ELASTICSEARCH_USER, ELASTICSEARCH_PASSWORD — required (no defaults in code; do not commit secrets).
  ELASTICSEARCH_URL — optional. If unset:
    • Running inside Kubernetes (env KUBERNETES_SERVICE_HOST is set): default cluster URL
      https://elasticsearch-es-http.elastic.svc.cluster.local:9200
    • Otherwise: https://localhost:9200 (e.g. local dev + kubectl port-forward to ES).
  CCC_ES_IN_CLUSTER=1/true — force the cluster URL even when KUBERNETES_SERVICE_HOST is missing (tests).
  ELASTICSEARCH_VERIFY_SSL, ELASTICSEARCH_REQUEST_TIMEOUT

Merged setup (Melbourne → cleaned index; Sydney/Brisbane share another index) — either commit
region_defaults.json like the example in this folder, or use env only:

  REGION_INDEX_MAP={"melbourne":"melbourne_sentiment_cleaned"}
  SENTIMENT_SHARED_INDEX=melbourne_sentiment_v4
  REGION_LOCATION_MAP={"melbourne":"Melbourne","sydney":"Sydney","brisbane":"Brisbane"}

Env wins over region_defaults.json keys when the same variable is set (see resolve_index order).
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from collections.abc import Iterator
from typing import Any

from elasticsearch import Elasticsearch

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")

_REGION_DEFAULTS_PATH = Path(__file__).resolve().with_name("region_defaults.json")
_region_defaults_cache: dict[str, Any] | None = None


def _region_defaults() -> dict[str, Any]:
    """Optional JSON config beside region_es.py (no secrets). Cached after first read."""
    global _region_defaults_cache
    if _region_defaults_cache is not None:
        return _region_defaults_cache
    _region_defaults_cache = {}
    if _REGION_DEFAULTS_PATH.is_file():
        try:
            with _REGION_DEFAULTS_PATH.open(encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                _region_defaults_cache = loaded
            else:
                logger.warning("region_defaults.json must be a JSON object; ignoring")
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Could not read region_defaults.json: %s", e)
    return _region_defaults_cache


def _effective_shared_index() -> str:
    env = os.environ.get("SENTIMENT_SHARED_INDEX", "").strip()
    if env:
        return env
    d = _region_defaults()
    return (d.get("shared_index") or "").strip()

CLUSTER_ES_DEFAULT_URL = "https://elasticsearch-es-http.elastic.svc.cluster.local:9200"
LOCAL_ES_DEFAULT_URL = "https://localhost:9200"

_es: Elasticsearch | None = None


def default_elasticsearch_url() -> str:
    """Resolved URL before building the Elasticsearch client (see module docstring)."""
    explicit = os.environ.get("ELASTICSEARCH_URL", "").strip()
    if explicit:
        return explicit
    in_cluster = bool(os.environ.get("KUBERNETES_SERVICE_HOST", "").strip()) or (
        os.environ.get("CCC_ES_IN_CLUSTER", "").lower() in ("1", "true", "yes")
    )
    return CLUSTER_ES_DEFAULT_URL if in_cluster else LOCAL_ES_DEFAULT_URL


def _elasticsearch_basic_auth() -> tuple[str, str]:
    user = os.environ.get("ELASTICSEARCH_USER", "").strip()
    password = os.environ.get("ELASTICSEARCH_PASSWORD", "").strip()
    if not user or not password:
        raise RuntimeError(
            "Elasticsearch credentials are not configured. Set environment variables "
            "ELASTICSEARCH_USER and ELASTICSEARCH_PASSWORD before using regional sentiment APIs "
            "(see backend/services/region_es.py docstring)."
        )
    return user, password


def client() -> Elasticsearch:
    global _es
    if _es is None:
        verify = os.environ.get("ELASTICSEARCH_VERIFY_SSL", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        user, password = _elasticsearch_basic_auth()
        _es = Elasticsearch(
            default_elasticsearch_url(),
            basic_auth=(user, password),
            verify_certs=verify,
            request_timeout=int(os.environ.get("ELASTICSEARCH_REQUEST_TIMEOUT", "30")),
        )
    return _es


def normalize_region_slug(region: str) -> str:
    r = region.strip().lower()
    if not _SLUG_RE.match(r):
        raise ValueError(
            "region must be a short slug (lowercase letters, digits, hyphen, underscore), "
            "e.g. melbourne, sydney"
        )
    return r


def resolve_index(region_slug: str) -> str:
    slug = normalize_region_slug(region_slug)
    raw = os.environ.get("REGION_INDEX_MAP", "").strip()
    if raw:
        try:
            m = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"REGION_INDEX_MAP must be valid JSON: {e}") from e
        if not isinstance(m, dict):
            raise ValueError("REGION_INDEX_MAP must be a JSON object")
        if slug in m:
            return str(m[slug])
    d = _region_defaults()
    im = d.get("index_map")
    if isinstance(im, dict) and slug in im:
        return str(im[slug])
    shared = _effective_shared_index()
    if shared:
        return shared
    tmpl = os.environ.get("SENTIMENT_INDEX_TEMPLATE", "{region}_sentiment_v4")
    return tmpl.format(region=slug)


def _region_must_clauses(region_slug: str) -> list[dict[str, Any]]:
    """Extra MUST clauses to scope a region (only used in shared-index mode)."""
    if not _effective_shared_index():
        return []
    slug = normalize_region_slug(region_slug)
    raw = os.environ.get("REGION_LOCATION_MAP", "").strip()
    if raw:
        try:
            m = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"REGION_LOCATION_MAP must be valid JSON: {e}") from e
        if not isinstance(m, dict):
            raise ValueError("REGION_LOCATION_MAP must be a JSON object")
        label = m.get(slug)
        if not label:
            raise ValueError(
                f"region {slug!r} missing in REGION_LOCATION_MAP for shared-index mode"
            )
        return [{"term": {"location": label}}]
    d = _region_defaults()
    lm = d.get("location_map")
    if isinstance(lm, dict) and slug in lm:
        return [{"term": {"location": lm[slug]}}]
    return [{"term": {"location": region_slug.title()}}]


def _build_query(region_slug: str, extra_must: list[dict] | None = None) -> dict:
    must = _region_must_clauses(region_slug) + list(extra_must or [])
    if not must:
        return {"match_all": {}}
    if len(must) == 1:
        return must[0]
    return {"bool": {"must": must}}


# Fallback only — REGION_TIMEZONE_MAP / region_defaults.json's timezone_map should be
# preferred for anything beyond these three cities (see _region_timezone).
_DEFAULT_REGION_TIMEZONES = {
    "melbourne": "Australia/Melbourne",
    "sydney": "Australia/Sydney",
    "brisbane": "Australia/Brisbane",
}


def _region_timezone(region_slug: str) -> str:
    """IANA timezone used to bucket ``sentiment_by_day`` by local calendar day.

    Elasticsearch's ``date_histogram`` buckets by UTC day unless given an explicit
    ``time_zone`` — without this, a post made late at night in Melbourne could be
    silently counted against the wrong day. Resolution order mirrors
    ``_region_must_clauses``: REGION_TIMEZONE_MAP env -> region_defaults.json's
    ``timezone_map`` -> a small built-in default for the three known cities ->
    Australia/Melbourne.
    """
    slug = normalize_region_slug(region_slug)
    raw = os.environ.get("REGION_TIMEZONE_MAP", "").strip()
    if raw:
        try:
            m = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"REGION_TIMEZONE_MAP must be valid JSON: {e}") from e
        if not isinstance(m, dict):
            raise ValueError("REGION_TIMEZONE_MAP must be a JSON object")
        if slug in m:
            return str(m[slug])
    d = _region_defaults()
    tm = d.get("timezone_map")
    if isinstance(tm, dict) and slug in tm:
        return str(tm[slug])
    return _DEFAULT_REGION_TIMEZONES.get(slug, "Australia/Melbourne")


def search(region_slug: str, body: dict) -> dict:
    index = resolve_index(region_slug)
    return client().search(index=index, body=body)


def ping(region_slug: str = "melbourne") -> bool:
    _ = resolve_index(region_slug)
    return bool(client().ping())


# Elasticsearch default index.max_result_window is 10000 — offset pagination cannot go beyond that.
_MAX_RESULT_WINDOW = 10000
# Per-request cap keeps responses bounded as indices grow (raise window via search_after instead).
_MAX_PAGE_SIZE = 500
# Public alias for HTTP / callers tying limits to the same bound.
MAX_POSTS_BATCH = _MAX_PAGE_SIZE


def _posts_sort() -> list[dict[str, Any]]:
    """Stable ordering for pagination.

    Tie-break on ``post_id`` (keyword in schema_v4). Do **not** sort on ``_id`` — Elasticsearch
    rejects fielddata on ``_id`` by default (400 / heap risk); ``post_id`` is cheap and unique per doc.
    """
    return [
        {"post_created_at": {"order": "desc"}},
        {"post_id": {"order": "desc"}},
    ]


def get_posts_page(
    region_slug: str,
    social_platform: str | None = None,
    size: int = 100,
    from_: int = 0,
    search_after: list[Any] | None = None,
    track_total: bool = False,
) -> dict[str, Any]:
    """
    Recent documents with pagination suitable for large indices.

    - Shallow pages: use ``from_`` + ``size`` (must satisfy ``from_ + size <= 10000``).
    - Deep / unbounded: omit ``from_``, pass ``search_after`` from the previous response's
      ``next_search_after`` (cursor style; no 10k window limit).

    ``track_total`` enables accurate hit counts (slightly more ES work); omit on hot paths.
    """
    n = min(max(size, 1), _MAX_PAGE_SIZE)
    extra: list[dict] = []
    if social_platform and social_platform.strip():
        extra.append({"term": {"social_platform": social_platform.strip()}})

    if search_after is not None and len(search_after) > 0:
        offset = 0
        use_after = search_after
    else:
        offset = max(from_, 0)
        if offset + n > _MAX_RESULT_WINDOW:
            raise ValueError(
                f"from_ + size cannot exceed {_MAX_RESULT_WINDOW} "
                f"(got from_={offset}, size={n}). Use search_after from get_posts_page "
                "next_search_after for deeper pages."
            )
        use_after = None

    body: dict[str, Any] = {
        "size": n,
        "sort": _posts_sort(),
        "query": _build_query(region_slug, extra),
    }
    if track_total:
        body["track_total_hits"] = True
    if use_after is not None:
        body["search_after"] = use_after
    else:
        body["from"] = offset

    res = search(region_slug, body)
    hits = res["hits"]["hits"]
    posts = [hit["_source"] for hit in hits]
    next_after: list[Any] | None = None
    if hits:
        last_sort = hits[-1].get("sort")
        if last_sort is not None and len(hits) == n:
            next_after = last_sort

    out: dict[str, Any] = {"posts": posts, "next_search_after": next_after}
    if track_total:
        total = res["hits"].get("total", 0)
        if isinstance(total, dict):
            out["total"] = total.get("value", 0)
        else:
            out["total"] = int(total or 0)
    return out


def get_posts(
    region_slug: str,
    social_platform: str | None = None,
    size: int = 100,
    from_: int = 0,
    search_after: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Recent documents; optional filter by `social_platform` (Reddit / Bluesky / Mastodon)."""
    return get_posts_page(
        region_slug,
        social_platform=social_platform,
        size=size,
        from_=from_,
        search_after=search_after,
        track_total=False,
    )["posts"]


def iter_posts_batches(
    region_slug: str,
    social_platform: str | None = None,
    *,
    batch_size: int = 500,
) -> Iterator[list[dict[str, Any]]]:
    """
    Yield all matching posts in batches using ``search_after`` (no 10k result-window limit).

    Order matches :func:`get_posts_page` (newest ``post_created_at`` first, then ``post_id``).
    Prefer this over :func:`get_all_posts` when processing large indices to avoid holding
    everything in memory at once.
    """
    n = min(max(batch_size, 1), _MAX_PAGE_SIZE)
    cursor: list[Any] | None = None
    while True:
        page = get_posts_page(
            region_slug,
            social_platform=social_platform,
            size=n,
            from_=0,
            search_after=cursor,
            track_total=False,
        )
        posts = page["posts"]
        if not posts:
            break
        yield posts
        cursor = page.get("next_search_after")
        if not cursor:
            break


def get_all_posts(
    region_slug: str,
    social_platform: str | None = None,
    *,
    batch_size: int = 500,
    max_documents: int | None = None,
) -> list[dict[str, Any]]:
    """
    Return every matching post as one list by paging through Elasticsearch.

    Uses :func:`iter_posts_batches` internally. Very large exports can use a lot of RAM;
    use the iterator in a script or set ``max_documents`` to cap how many are collected.
    """
    out: list[dict[str, Any]] = []
    for batch in iter_posts_batches(
        region_slug, social_platform, batch_size=batch_size
    ):
        out.extend(batch)
        if max_documents is not None and len(out) >= max_documents:
            return out[:max_documents]
    return out


def sentiment_counts_overall(region_slug: str) -> list[dict[str, Any]]:
    body = {
        "size": 0,
        "query": _build_query(region_slug),
        "aggs": {"labels": {"terms": {"field": "sentiment_label", "size": 10}}},
    }
    res = search(region_slug, body)
    buckets = res["aggregations"]["labels"]["buckets"]
    return [{"sentiment_label": b["key"], "count": b["doc_count"]} for b in buckets]


def avg_sentiment_by_platform(region_slug: str) -> list[dict[str, Any]]:
    body = {
        "size": 0,
        "query": _build_query(region_slug),
        "aggs": {
            "platforms": {
                "terms": {"field": "social_platform", "size": 20},
                "aggs": {"avg_score": {"avg": {"field": "sentiment_score"}}},
            }
        },
    }
    res = search(region_slug, body)
    buckets = res["aggregations"]["platforms"]["buckets"]
    return [
        {
            "social_platform": b["key"],
            "count": b["doc_count"],
            "avg_sentiment_score": b["avg_score"]["value"],
        }
        for b in buckets
    ]


def avg_sentiment_by_weather_condition(
    region_slug: str, size: int = 15
) -> list[dict[str, Any]]:
    body = {
        "size": 0,
        "query": _build_query(region_slug),
        "aggs": {
            "conditions": {
                "terms": {"field": "weather.condition", "size": size},
                "aggs": {"avg_score": {"avg": {"field": "sentiment_score"}}},
            }
        },
    }
    res = search(region_slug, body)
    buckets = res["aggregations"]["conditions"]["buckets"]
    return [
        {
            "weather_condition": b["key"],
            "count": b["doc_count"],
            "avg_sentiment_score": b["avg_score"]["value"],
        }
        for b in buckets
    ]


def sentiment_by_day(
    region_slug: str, social_platform: str | None = None
) -> list[dict[str, Any]]:
    """Daily time series: post count + average sentiment_score per *local* calendar day.

    Bucketed in the region's own timezone (see `_region_timezone`), not UTC — without
    an explicit ``time_zone``, Elasticsearch's ``date_histogram`` buckets by UTC day,
    which would silently misfile a late-night local post into the wrong date.
    """
    extra: list[dict] = []
    if social_platform and social_platform.strip():
        extra.append({"term": {"social_platform": social_platform.strip()}})

    body = {
        "size": 0,
        "query": _build_query(region_slug, extra),
        "aggs": {
            "by_day": {
                "date_histogram": {
                    "field": "post_created_at",
                    "calendar_interval": "day",
                    "time_zone": _region_timezone(region_slug),
                },
                "aggs": {"avg_score": {"avg": {"field": "sentiment_score"}}},
            }
        },
    }
    res = search(region_slug, body)
    buckets = res["aggregations"]["by_day"]["buckets"]
    return [
        {
            "date": b["key_as_string"],
            "count": b["doc_count"],
            "avg_sentiment_score": b["avg_score"]["value"],
        }
        for b in buckets
    ]


WEATHER_CORRELATION_FIELDS = ("temp", "rainfall")


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation coefficient, pure Python (no numpy/scipy dependency).

    Returns None if fewer than 2 points or either series has zero variance
    (correlation is undefined, not zero, in that case).
    """
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denom = (var_x * var_y) ** 0.5
    if denom == 0:
        return None
    return cov / denom


def weather_sentiment_correlation(
    region_slug: str,
    weather_field: str = "temp",
    social_platform: str | None = None,
    max_documents: int = 5000,
) -> dict[str, Any]:
    """Pearson correlation between weather.<weather_field> and sentiment_score.

    Elasticsearch has no license-free, portable correlation aggregation, so this scans
    documents via :func:`iter_posts_batches` (same pagination already used by
    ``get_all_posts``) and computes the coefficient client-side. Intended for
    exploratory/demo use, not a hot path — bounded by ``max_documents``.

    Not a random sample: :func:`iter_posts_batches` walks newest-first
    (``post_created_at desc``), so when the index has more than ``max_documents``
    matching documents, this covers only the most recent slice — see the returned
    ``truncated`` flag. If ``truncated`` is False, every matching document was
    included and there's no recency bias to worry about.
    """
    if weather_field not in WEATHER_CORRELATION_FIELDS:
        raise ValueError(
            f"weather_field must be one of {WEATHER_CORRELATION_FIELDS}, got {weather_field!r}"
        )

    xs: list[float] = []
    ys: list[float] = []
    scanned = 0
    for batch in iter_posts_batches(region_slug, social_platform=social_platform):
        for post in batch:
            scanned += 1
            weather = post.get("weather") or {}
            x = weather.get(weather_field)
            y = post.get("sentiment_score")
            if isinstance(x, (int, float)) and not isinstance(x, bool) and isinstance(
                y, (int, float)
            ) and not isinstance(y, bool):
                xs.append(float(x))
                ys.append(float(y))
            if scanned >= max_documents:
                break
        if scanned >= max_documents:
            break

    correlation = _pearson(xs, ys)
    truncated = scanned >= max_documents
    note = (
        f"Pearson correlation between weather.{weather_field} and sentiment_score, "
        + (
            f"computed over the {scanned} most recently created matching documents "
            f"(capped at max_documents={max_documents}; older documents beyond that "
            "were not included — see 'truncated')."
            if truncated
            else f"computed over all {scanned} matching documents (no cap reached)."
        )
    )
    return {
        "weather_field": weather_field,
        "n": len(xs),
        "scanned": scanned,
        "truncated": truncated,
        "correlation": correlation,
        "note": note,
    }
