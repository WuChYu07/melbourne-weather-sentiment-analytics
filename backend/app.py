"""
FastAPI backend — regional ``/regions`` analytics APIs (ChengYuan Wu).

Extracted from a COMP90024 (Cluster and Cloud Computing, University of
Melbourne) group assignment; see repo README for what this subset covers.
The original file also exposed a handful of legacy top-level endpoints
(``/reddit_posts``, ``/sentiment_by_day``, etc.) that called into a
teammate-owned ``services.es`` / ``services.transport_weather`` module — those
routes have been removed here since that module isn't part of this extract.
The ``/regions/{region}/...`` API below (the actively-developed surface) is
unaffected and fully self-contained.

FastAPI entrypoint used as:
  • Docker / K8s: `uvicorn app:app`  (WORKDIR /app, flat layout)
  • Repo root: `uvicorn backend.app:app`

Always resolve `services` from this file's directory so relative imports never
break when `app` is loaded as a top-level module.

Architecture note for frontends: browsers and SPA clients talk **only** to this API.
Local dev default bind is port **8080** (see ``API_PORT`` / ``PORT`` below); Kubernetes
images expose **8080** inside the cluster (Dockerfile / K8s). Elasticsearch (typically :9200)
is used **inside** the backend via ``services.region_es`` and env credentials — the
frontend must not open connections to Elasticsearch or ship ES passwords to the client.

Run locally: ``cd backend`` then ``python app.py`` (reads ``API_PORT`` or ``PORT``,
default **8080**), or ``uvicorn app:app --host 127.0.0.1 --port 8080``.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from typing import Any

from elastic_transport import ApiError as ElasticTransportApiError
from elasticsearch.exceptions import TransportError
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

try:
    from dotenv import load_dotenv

    # `.env` first; then `local.env` with override (Windows / some IDEs block creating dotfiles).
    load_dotenv(os.path.join(_BACKEND_DIR, ".env"))
    load_dotenv(os.path.join(_BACKEND_DIR, "local.env"), override=True)
except ImportError:
    pass

from services import region_es

app = FastAPI(
    title="CCC Analytics API",
    description=(
        "**Clients (browser / frontend): use this API base URL only** — for example "
        "`http://localhost:8080` when running `python app.py` or uvicorn locally (override "
        "with env `API_PORT` / `PORT`). Regional posts and exports "
        "are served at `/regions/{region}/posts` and `/regions/{region}/posts/all`. "
        "**Do not** point the frontend at Elasticsearch on port 9200; the backend "
        "connects to ES server-side using `ELASTICSEARCH_*` environment variables."
    ),
    openapi_tags=[
        {
            "name": "regions",
            "description": (
                "Per-city sentiment + weather analytics backed by Elasticsearch "
                "(see `services/region_es.py`). Use slugs such as `melbourne`, `sydney`."
            ),
        },
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # Wildcard origins + credentials=True makes Starlette raise at startup → CrashLoop in K8s.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _region_ok(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except ElasticTransportApiError as e:
        # Covers ES HTTP errors from the transport layer (may be raised as this class, not only
        # elasticsearch.ApiError). Previously uncaught → FastAPI returned 500.
        status = getattr(e, "status_code", None)
        detail = str(e)
        if status == 404:
            raise HTTPException(status_code=404, detail=detail) from e
        if status is not None and 400 <= status < 500:
            raise HTTPException(status_code=400, detail=detail) from e
        raise HTTPException(status_code=502, detail=detail) from e
    except TransportError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Elasticsearch unavailable: {e}",
        ) from e
    except Exception as e:
        # e.g. KeyError parsing ES response — surface as JSON instead of empty "Internal Server Error"
        raise HTTPException(
            status_code=500,
            detail=f"{type(e).__name__}: {e}",
        ) from e


def _decode_search_after(raw: str | None) -> list[Any] | None:
    """Decode cursor from `after` query param (URL-safe base64 JSON array)."""
    if raw is None or not str(raw).strip():
        return None
    s = str(raw).strip()
    try:
        pad = "=" * (-len(s) % 4)
        decoded = base64.urlsafe_b64decode(s + pad)
        val = json.loads(decoded.decode("utf-8"))
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid after cursor: {e}",
        ) from e
    if not isinstance(val, list):
        raise HTTPException(status_code=400, detail="after cursor must be a JSON array")
    return val


def _encode_search_after(vals: list[Any] | None) -> str | None:
    """Encode ``next_search_after`` for the ``after`` query parameter."""
    if not vals:
        return None
    raw = json.dumps(vals, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _posts_response_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Add URL-ready ``after`` alongside Elasticsearch ``next_search_after`` sort values."""
    na = data.get("next_search_after")
    if isinstance(na, list):
        data = {**data, "after": _encode_search_after(na)}
    else:
        data = {**data, "after": None}
    return data


@app.get("/")
def root():
    return {"message": "Backend running"}

@app.get("/health")
def health():
    """Liveness only — process is up. Does not check Elasticsearch; use /health/ready
    for that (readinessProbe should point there, not here — see k8s/backend-deployment.yaml)."""
    return {"status": "ok"}


@app.get("/health/ready")
def health_ready():
    try:
        ok = region_es.ping()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Elasticsearch not reachable: {e}") from e
    if not ok:
        raise HTTPException(status_code=503, detail="Elasticsearch ping returned false")
    return {"status": "ready"}

# --- Regional weather + multi-platform harvester (scalable by city slug) ---
@app.get("/regions/{region}/posts", tags=["regions"])
def region_posts(
    region: str,
    social_platform: str | None = None,
    size: int = Query(100, ge=1, le=region_es.MAX_POSTS_BATCH),
    from_: int = Query(0, alias="from", ge=0),
    after: str | None = None,
    envelope: bool = False,
    track_total: bool = False,
):
    """List posts for a region index (e.g. melbourne → melbourne_sentiment_v4 by default).

    Pagination: shallow offset via ``from`` + ``size`` (cannot pass Elasticsearch's 10k window),
    or cursor via ``after`` (URL-safe base64 JSON of ``next_search_after`` from a prior response).

    With ``envelope=true``, response is ``{posts, next_search_after, after, total?}``; otherwise a bare list
    (cursor pagination returns an envelope so ``next_search_after`` / ``after`` are available).
    """
    cursor = _decode_search_after(after)
    if envelope or cursor is not None:
        data = _region_ok(
            region_es.get_posts_page,
            region,
            social_platform=social_platform,
            size=size,
            from_=from_,
            search_after=cursor,
            track_total=track_total,
        )
        return _posts_response_payload(data)
    return _region_ok(
        region_es.get_posts,
        region,
        social_platform=social_platform,
        size=size,
        from_=from_,
        search_after=cursor,
    )


@app.get("/regions/{region}/posts/all", tags=["regions"])
def region_posts_all(
    region: str,
    social_platform: str | None = None,
    limit: int | None = Query(
        None,
        ge=1,
        description="Optional cap on how many posts to return (still scans ES in batches until done or limit reached).",
    ),
    batch_size: int = Query(
        500,
        ge=1,
        le=region_es.MAX_POSTS_BATCH,
        description="Documents fetched per Elasticsearch request (smaller = gentler on ES/memory per round-trip).",
    ),
):
    """Export all posts for a region by paging with ``search_after`` (works beyond 10k docs).

    **Frontend:** request this path on the **backend API host** (same origin as other routes).
    Elasticsearch is not exposed to the browser.

    Large responses can be slow and memory-heavy; prefer ``limit`` for smoke tests, or use
    ``region_es.iter_posts_batches`` from a server-side script for huge indices.
    """
    return _region_ok(
        region_es.get_all_posts,
        region,
        social_platform,
        batch_size=batch_size,
        max_documents=limit,
    )


@app.get("/regions/{region}/sentiment/overall", tags=["regions"])
def region_sentiment_overall(region: str):
    return _region_ok(region_es.sentiment_counts_overall, region)


@app.get("/regions/{region}/sentiment/by_platform", tags=["regions"])
def region_sentiment_by_platform(region: str):
    return _region_ok(region_es.avg_sentiment_by_platform, region)


@app.get("/regions/{region}/sentiment/by_weather", tags=["regions"])
def region_sentiment_by_weather(region: str):
    return _region_ok(region_es.avg_sentiment_by_weather_condition, region)


@app.get("/regions/{region}/sentiment/by_day", tags=["regions"])
def region_sentiment_by_day(region: str, social_platform: str | None = None):
    """Daily time series: post count + average sentiment_score per calendar day."""
    return _region_ok(region_es.sentiment_by_day, region, social_platform=social_platform)


@app.get("/regions/{region}/sentiment/weather_correlation", tags=["regions"])
def region_weather_correlation(
    region: str,
    field: str = Query("temp", description="weather field to correlate against sentiment_score"),
    social_platform: str | None = None,
):
    """Pearson correlation between a numeric weather field (temp/rainfall) and sentiment_score.

    Client-side computed (see ``region_es.weather_sentiment_correlation`` docstring for
    why) — bounded by an internal document-scan cap, intended for exploratory use.
    """
    if field not in region_es.WEATHER_CORRELATION_FIELDS:
        raise HTTPException(
            status_code=400,
            detail=f"field must be one of {region_es.WEATHER_CORRELATION_FIELDS}, got {field!r}",
        )
    return _region_ok(
        region_es.weather_sentiment_correlation,
        region,
        weather_field=field,
        social_platform=social_platform,
    )


# --- Backward-compatible aliases (Melbourne); prefer `/regions/melbourne/...` in new code ---
@app.get("/melbourne/posts", deprecated=True, tags=["regions"])
def melbourne_posts(
    social_platform: str | None = None,
    size: int = Query(100, ge=1, le=region_es.MAX_POSTS_BATCH),
    from_: int = Query(0, alias="from", ge=0),
    after: str | None = None,
    envelope: bool = False,
    track_total: bool = False,
):
    cursor = _decode_search_after(after)
    if envelope or cursor is not None:
        data = _region_ok(
            region_es.get_posts_page,
            "melbourne",
            social_platform=social_platform,
            size=size,
            from_=from_,
            search_after=cursor,
            track_total=track_total,
        )
        return _posts_response_payload(data)
    return _region_ok(
        region_es.get_posts,
        "melbourne",
        social_platform=social_platform,
        size=size,
        from_=from_,
        search_after=cursor,
    )


@app.get("/melbourne/posts/all", deprecated=True, tags=["regions"])
def melbourne_posts_all(
    social_platform: str | None = None,
    limit: int | None = Query(None, ge=1),
    batch_size: int = Query(500, ge=1, le=region_es.MAX_POSTS_BATCH),
):
    return _region_ok(
        region_es.get_all_posts,
        "melbourne",
        social_platform,
        batch_size=batch_size,
        max_documents=limit,
    )


@app.get("/melbourne/sentiment/overall", deprecated=True, tags=["regions"])
def melbourne_sentiment_overall():
    return _region_ok(region_es.sentiment_counts_overall, "melbourne")


@app.get("/melbourne/sentiment/by_platform", deprecated=True, tags=["regions"])
def melbourne_sentiment_by_platform():
    return _region_ok(region_es.avg_sentiment_by_platform, "melbourne")


@app.get("/melbourne/sentiment/by_weather", deprecated=True, tags=["regions"])
def melbourne_sentiment_by_weather():
    return _region_ok(region_es.avg_sentiment_by_weather_condition, "melbourne")


def _listen_port() -> int:
    """HTTP port for local `python app.py`; K8s/Docker typically set PORT or use image CMD."""
    for key in ("API_PORT", "PORT"):
        raw = os.environ.get(key, "").strip()
        if raw.isdigit():
            p = int(raw)
            if 1 <= p <= 65535:
                return p
    return 8080


if __name__ == "__main__":
    import uvicorn

    port = _listen_port()
    uvicorn.run(
        "app:app",
        host=os.environ.get("API_HOST", "127.0.0.1"),
        port=port,
        reload=os.environ.get("UVICORN_RELOAD", "").lower() in ("1", "true", "yes"),
    )
