"""
Melbourne sentiment analytics (my part of a group project).
One-off historical harvester for Mastodon (run locally).

Pipeline (per run):
1. Fetch Mastodon posts from https://mstdn.social/api/v1/timelines/tag/melbourne
   using `max_id` pagination to go backward in time.
2. Determine the date range of those posts.
3. Download BOM DWO monthly CSVs for each (year, month) covering that range.
4. Daily-align each post to the BOM observation of that date (Melbourne local).
5. Score sentiment via the cluster sentiment-service.
6. Validate against schema_v4 (no subreddit, no title).
7. Index into Elasticsearch melbourne_sentiment_cleaned with post_id = "mastodon_hist:<id>"
   to avoid colliding with realtime Fission Mastodon ingests.

Run locally (you must port-forward the cluster services first):

    kubectl port-forward svc/sentiment-service 8000:80 &
    kubectl -n elastic port-forward svc/elasticsearch-es-http 9200:9200 &

    export SENTIMENT_SERVICE_URL=http://localhost:8000
    export ELASTICSEARCH_DOC_URL=https://localhost:9200/melbourne_sentiment_cleaned/_doc
    export ELASTICSEARCH_USER=elastic
    export ELASTICSEARCH_PASSWORD=<password>
    export ELASTICSEARCH_VERIFY_SSL=false

    python mastodon/fetch_historical_mastodon.py
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Ensure parent directory is in sys.path so we can import shared modules
sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "roberta_analyst"))

from bom_historical import (
    DEFAULT_STATION_CODE,
    build_daily_index,
    daily_weather_for_post_with_fallback,
    post_created_to_local_date,
)

from sentiment_client import SentimentClient


logger = logging.getLogger("fetch_hist_mastodon")

DEFAULT_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SENTIMENT_LABELS = ("negative", "neutral", "positive")

POST_ID_PREFIX = os.environ.get("HIST_POST_ID_PREFIX", "mastodon_hist:")
DEFAULT_USER_AGENT = os.environ.get(
    "MASTODON_USER_AGENT", "Mozilla/5.0 (Unimelb CCC Assignment - historical)"
)


# Give up after this many HTTP 429 answers in a row (30 s apart).
MAX_RATE_LIMIT_RETRIES = 10


def _to_iso_z(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


_LINE_BREAK_RE = re.compile(r"<br\s*/?>|</p>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]*>")


def clean_html(raw_html: str) -> str:
    """Mastodon HTML -> plain text: keep words apart at line breaks, decode ``&amp;`` etc."""
    text = _LINE_BREAK_RE.sub(" ", raw_html or "")
    text = html.unescape(_HTML_TAG_RE.sub("", text))
    return " ".join(text.split())


def fetch_mastodon_history(
    hashtag: str,
    user_agent: str,
    max_total: int,
    since_epoch: Optional[float] = None,
    until_epoch: Optional[float] = None,
    page_size: int = 40,
    sleep_seconds: float = 1.0,
) -> list[dict]:
    """Paginate Mastodon tag timeline backward using `max_id`."""
    posts: list[dict] = []
    headers = {"User-Agent": user_agent}
    base_url = f"https://mstdn.social/api/v1/timelines/tag/{hashtag}"
    
    max_id: Optional[str] = None
    if until_epoch is not None:
        # Generate a Mastodon Snowflake ID for the until_epoch
        max_id = str(int(until_epoch * 1000) << 16)
        
    logger.info("Fetching Mastodon hashtag #%s up to %d posts (since %s, until %s)", 
                hashtag, max_total, 
                datetime.fromtimestamp(since_epoch, tz=timezone.utc).isoformat() if since_epoch else "unlimited",
                datetime.fromtimestamp(until_epoch, tz=timezone.utc).isoformat() if until_epoch else "now")

    rate_limited = 0
    while len(posts) < max_total:
        params = {"limit": min(page_size, max_total - len(posts))}
        if max_id:
            params["max_id"] = max_id

        try:
            r = requests.get(base_url, headers=headers, params=params, timeout=15)
        except requests.RequestException as e:
            logger.warning("Mastodon fetch failed: %s", e)
            break
            
        if r.status_code == 429:
            rate_limited += 1
            if rate_limited > MAX_RATE_LIMIT_RETRIES:
                logger.warning("Mastodon still rate-limited; stopping with %d posts", len(posts))
                break
            logger.warning("Mastodon rate-limited; sleeping 30s")
            time.sleep(30)
            continue
        rate_limited = 0
            
        if r.status_code != 200:
            logger.warning("Mastodon %s -> HTTP %s", base_url, r.status_code)
            break
            
        try:
            payload = r.json()
        except ValueError:
            logger.warning("Mastodon returned non-JSON")
            break
            
        if not payload or not isinstance(payload, list):
            break
            
        added = 0
        reached_since = False
        
        for p in payload:
            pid = p.get("id")
            created_at_str = p.get("created_at")
            if not pid or not created_at_str:
                continue
                
            try:
                # Mastodon returns '2026-05-06T03:00:08.000Z'
                created_dt = datetime.fromisoformat(created_at_str.replace('Z', '+00:00'))
                created_ts = created_dt.timestamp()
            except ValueError:
                created_ts = 0
                
            if since_epoch is not None and created_ts < since_epoch:
                reached_since = True
                continue
                
            # Normalize to match historical script
            p["_created_utc_float"] = created_ts
            posts.append(p)
            added += 1

        if not payload:
            break
            
        oldest = min((p.get("_created_utc_float", 0) for p in payload), default=0)
        logger.info("  Fetched page: %d posts. Cumulative: %d (Oldest reached: %s)", 
                    len(payload), len(posts), datetime.fromtimestamp(oldest, tz=timezone.utc).isoformat())

        if reached_since:
            logger.info("  Reached --since limit.")
            break
            
        max_id = payload[-1].get("id")
        if not max_id:
            break
            
        time.sleep(sleep_seconds)

    # Sort ascending by time
    posts.sort(key=lambda d: d.get("_created_utc_float", 0))
    return posts


def date_range_of_posts(posts: list[dict]) -> Optional[tuple[date, date]]:
    """Compute (min, max) Melbourne-local date among posts. None if no usable posts."""
    iso_dates: list[str] = []
    for p in posts:
        iso = post_created_to_local_date(p.get("_created_utc_float"))
        if iso:
            iso_dates.append(iso)
    if not iso_dates:
        return None
    iso_min = min(iso_dates)
    iso_max = max(iso_dates)
    return date.fromisoformat(iso_min), date.fromisoformat(iso_max)


def _validate_doc(doc: dict) -> list[str]:
    errs: list[str] = []
    required_top = (
        "post_created_at", "ingested_at", "post_id", "location",
        "sentiment_score", "sentiment_label", "sentiment_model", "sentiment_probs",
        "weather", "social_platform",
        "selftext", "permalink", "url", "author", "score", "num_comments",
    )
    for k in required_top:
        if k not in doc:
            errs.append(f"missing '{k}'")
    if errs:
        return errs

    if doc["sentiment_label"] not in SENTIMENT_LABELS:
        errs.append("sentiment_label must be one of %s" % (SENTIMENT_LABELS,))
    sp = doc["sentiment_probs"]
    if not isinstance(sp, dict):
        errs.append("sentiment_probs must be object")
    else:
        for k in SENTIMENT_LABELS:
            v = sp.get(k)
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                errs.append(f"sentiment_probs.{k} must be float-compatible")

    w = doc["weather"]
    if not isinstance(w, dict):
        errs.append("weather must be object")
    else:
        if not isinstance(w.get("rainfall"), (int, float)):
            errs.append("weather.rainfall must be number")
        if w.get("temp") is not None and not isinstance(w["temp"], (int, float)):
            errs.append("weather.temp must be number or null")
    return errs


def _elasticsearch_config():
    verify = os.environ.get("ELASTICSEARCH_VERIFY_SSL", "false").lower() in ("1", "true", "yes")
    user = os.environ.get("ELASTICSEARCH_USER", "").strip()
    password = os.environ.get("ELASTICSEARCH_PASSWORD", "").strip()
    if not user or not password:
        raise RuntimeError(
            "Elasticsearch credentials are not configured. Set environment variables "
            "ELASTICSEARCH_USER and ELASTICSEARCH_PASSWORD before running fetch_historical_mastodon.py."
        )
    return {
        "doc_url_base": os.environ.get(
            "ELASTICSEARCH_DOC_URL",
            "https://localhost:9200/melbourne_sentiment_cleaned/_doc",
        ).rstrip("/"),
        "auth": (user, password),
        "verify": verify,
        "timeout": int(os.environ.get("ELASTICSEARCH_TIMEOUT", "30")),
    }


def index_documents(documents: list[dict]) -> tuple[int, list[str]]:
    if not documents:
        return 0, []
    cfg = _elasticsearch_config()
    ok, errors = 0, []
    for doc in documents:
        pid = doc["post_id"]
        url = f"{cfg['doc_url_base']}/{pid}"
        try:
            r = requests.put(
                url, auth=cfg["auth"], json=doc,
                verify=cfg["verify"], timeout=cfg["timeout"],
            )
            if r.status_code in (200, 201):
                ok += 1
            else:
                errors.append(f"{pid}: HTTP {r.status_code} {r.text[:300]}")
        except requests.RequestException as e:
            errors.append(f"{pid}: {e}")
    return ok, errors


def build_documents(
    posts: list[dict],
    daily_index: dict,
    sentiment_client: Optional[SentimentClient],
    sentiment_model_name: str,
    fallback_days: int = 1,
    skip_sentiment: bool = False,
) -> list[dict]:
    documents: list[dict] = []
    skipped_no_weather = 0
    ingested_at = _to_iso_z(datetime.now(timezone.utc))

    for p in posts:
        created = p.get("_created_utc_float")
        weather = daily_weather_for_post_with_fallback(
            created, daily_index, fallback_days=fallback_days
        )
        if weather is None:
            skipped_no_weather += 1
            continue

        raw_content = p.get("content") or ""
        clean_text = clean_html(raw_content)

        if skip_sentiment or sentiment_client is None:
            score, label, probs = 0.0, "neutral", {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
        else:
            try:
                score, label, probs = sentiment_client.score(clean_text)
            except requests.RequestException as e:
                logger.warning("Sentiment service failed for %s: %s", p.get("id"), e)
                score, label, probs = 0.0, "neutral", {"negative": 0.0, "neutral": 1.0, "positive": 0.0}

        try:
            post_created_at = _to_iso_z(
                datetime.fromtimestamp(float(created), tz=timezone.utc)
            )
        except (TypeError, ValueError):
            post_created_at = ingested_at

        url = p.get("url") or ""
        permalink = url

        try:
            score_val = int(p.get("favourites_count") or 0)
        except (TypeError, ValueError):
            score_val = 0
        try:
            num_comments_val = int(p.get("replies_count") or 0)
        except (TypeError, ValueError):
            num_comments_val = 0

        account = p.get("account", {})
        author = account.get("username", "") or account.get("acct", "")

        doc = {
            "post_created_at": post_created_at,
            "ingested_at": ingested_at,
            "post_id": f"{POST_ID_PREFIX}{p.get('id')}",
            "location": "Melbourne",
            "sentiment_score": float(score),
            "sentiment_label": label if label in SENTIMENT_LABELS else "neutral",
            "sentiment_model": sentiment_model_name,
            "sentiment_probs": {
                "negative": float(probs.get("negative", 0.0) or 0.0),
                "neutral": float(probs.get("neutral", 0.0) or 0.0),
                "positive": float(probs.get("positive", 0.0) or 0.0),
            },
            "weather": {
                "temp": weather.get("temp"),
                "rainfall": float(weather.get("rainfall") or 0.0),
                "condition": weather.get("condition") or "",
                "bom_observed_at": weather.get("bom_observed_at") or "",
            },
            "social_platform": "Mastodon",
            "selftext": clean_text,
            "permalink": permalink,
            "url": url,
            "author": author,
            "score": score_val,
            "num_comments": num_comments_val,
        }
        documents.append(doc)

    logger.info(
        "Built %d documents (skipped %d posts without daily weather coverage)",
        len(documents), skipped_no_weather,
    )
    return documents


def parse_args():
    p = argparse.ArgumentParser(description="Backfill historical Mastodon + BOM into Elasticsearch")
    p.add_argument("--hashtag", default="melbourne")
    p.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    p.add_argument("--station-code", default=DEFAULT_STATION_CODE,
                   help="BOM DWO station code, e.g. IDCJDW3050 (Melbourne Olympic Park)")
    p.add_argument("--fallback-days", type=int, default=1,
                   help="If a post's date has no BOM data, try +/- N days")
    p.add_argument("--save-local", action="store_true",
                   help="Also save documents_historical.json locally for inspection")
    p.add_argument("--dry-run", action="store_true",
                   help="Skip ES indexing")
    p.add_argument("--skip-sentiment", action="store_true",
                   help="Skip sentiment analysis (useful for local testing without port-forward)")
    p.add_argument("--max-posts", type=int, default=1000,
                   help="Limit total posts to fetch backwards in time (default: 1000)")
    p.add_argument("--since", default=None,
                   help="Only keep posts created on/after this date, YYYY-MM-DD "
                        "(e.g. --since 2023-05-01)")
    p.add_argument("--until", default=None,
                   help="Start fetching backward from this date, YYYY-MM-DD "
                        "(e.g. --until 2025-11-30)")
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    logger.info("Mastodon Hashtag: #%s | BOM station: %s", args.hashtag, args.station_code)

    since_epoch: Optional[float] = None
    if args.since:
        try:
            since_dt = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            since_epoch = since_dt.timestamp()
            logger.info("Filtering posts created on/after %s (epoch=%d)", args.since, int(since_epoch))
        except ValueError:
            logger.error("--since must be YYYY-MM-DD, got %r", args.since)
            return 1

    until_epoch: Optional[float] = None
    if args.until:
        try:
            # Set time to end of day for the until date so we include it
            until_dt = datetime.strptime(args.until, "%Y-%m-%d").replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
            until_epoch = until_dt.timestamp()
            logger.info("Starting fetch backwards from %s (epoch=%d)", args.until, int(until_epoch))
        except ValueError:
            logger.error("--until must be YYYY-MM-DD, got %r", args.until)
            return 1

    posts = fetch_mastodon_history(
        args.hashtag,
        args.user_agent,
        max_total=args.max_posts,
        since_epoch=since_epoch,
        until_epoch=until_epoch,
    )
    
    logger.info("Mastodon posts fetched: %d", len(posts))

    rng = date_range_of_posts(posts)
    if rng is None:
        logger.error("No usable posts; aborting")
        return 1
    start, end = rng
    logger.info("Post date range (Melbourne local): %s ... %s", start, end)

    daily_index = build_daily_index(start, end, station_code=args.station_code)
    if not daily_index:
        logger.error("No BOM daily data could be downloaded for %s..%s; aborting", start, end)
        return 2

    sentiment_client: Optional[SentimentClient] = None
    sentiment_model_name = DEFAULT_SENTIMENT_MODEL
    if args.skip_sentiment:
        logger.info("Skipping sentiment analysis (--skip-sentiment)")
    else:
        sentiment_client = SentimentClient()
        env_model = os.environ.get("SENTIMENT_MODEL_NAME", "").strip()
        if env_model:
            sentiment_model_name = env_model
        else:
            try:
                reported = sentiment_client.model_name
            except Exception:
                reported = ""
            if reported and reported.lower() != "unknown":
                sentiment_model_name = reported
    logger.info("Sentiment model: %s", sentiment_model_name)

    docs = build_documents(
        posts, daily_index, sentiment_client, sentiment_model_name,
        fallback_days=args.fallback_days,
        skip_sentiment=args.skip_sentiment,
    )
    if not docs:
        logger.warning("No documents to index")
        return 0

    bad: list[str] = []
    for d in docs:
        for e in _validate_doc(d):
            bad.append(f"{d.get('post_id')}: {e}")
    if bad:
        logger.error("Validation failed for %d issues; aborting before ES write", len(bad))
        for line in bad[:30]:
            logger.error("  %s", line)
        return 3

    if args.save_local:
        out = Path(__file__).resolve().parent / "output" / "documents_mastodon_historical.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Saved local copy: %s", out)

    if args.dry_run:
        logger.info("Dry-run: skipping Elasticsearch")
        return 0

    cfg = _elasticsearch_config()
    ok, errs = index_documents(docs)
    logger.info("Elasticsearch indexed %d / %d -> %s", ok, len(docs), cfg["doc_url_base"])
    for e in errs[:20]:
        logger.error("  ES %s", e)
    if len(errs) > 20:
        logger.error("  ... %d more errors", len(errs) - 20)
    return 0 if not errs else 4


if __name__ == "__main__":
    raise SystemExit(main())
