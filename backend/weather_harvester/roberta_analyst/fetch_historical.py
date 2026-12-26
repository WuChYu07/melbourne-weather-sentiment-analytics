"""
Melbourne sentiment analytics (my part of a group project).
One-off historical harvester (run locally, not via Fission).

Multi-city: pass --city melbourne|sydney|brisbane (default melbourne, or env BOM_CITY)
to pick a bom_historical.CITY_PROFILES entry — subreddit, BOM station code, timezone,
local CSV cache dir, and the "location" field written to each document all derive from
it. This replaces what used to be separate fetch_historical_Sydney.py /
fetch_historical_Brisbane.py copies of this file; override --subreddit / --station-code
/ --location individually if you need a one-off city outside the three built-in profiles.

Pipeline (per run):
1. Fetch Reddit posts:
     (optional) Official /new + /top.json listings (each capped at ~1000)
     (optional) Pullpush.io historical mirror (--no-official / --no-pullpush to toggle)
     Combined and deduplicated by post id.

Pullpush tuning (env or CLI):
    PULLPUSH_TIMEOUT   default 120   (--pullpush-timeout)
    PULLPUSH_RETRIES   default 8    (--pullpush-retries)
    PULLPUSH_BACKOFF_MAX default 60 (max sleep between retries)
2. Determine the date range of those posts.
3. Download BOM DWO monthly CSVs for each (year, month) covering that range.
4. Daily-align each post to the BOM observation of that date (local to --city).
5. Score sentiment via the cluster sentiment-service.
6. Validate against schema_v4 (same as fetch.py).
7. Index into Elasticsearch melbourne_sentiment_cleaned with post_id = "reddit_hist:<id>"
   to avoid colliding with realtime Fission Reddit ingests.

Run locally (you must port-forward the cluster services first):

    kubectl port-forward svc/sentiment-service 8080:80 &
    kubectl -n elastic port-forward svc/elasticsearch-es-http 9200:9200 &

    export SENTIMENT_SERVICE_URL=http://localhost:8080
    export ELASTICSEARCH_DOC_URL=https://localhost:9200/melbourne_sentiment_cleaned/_doc
    export ELASTICSEARCH_USER=elastic
    export ELASTICSEARCH_PASSWORD=<password>
    export ELASTICSEARCH_VERIFY_SSL=false

    python roberta_analyst/fetch_historical.py --city sydney
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import requests
import urllib3

PULLPUSH_BASE_URL = os.environ.get(
    "PULLPUSH_BASE_URL",
    "https://api.pullpush.io/reddit/search/submission/",
)
DEFAULT_PULLPUSH_TIMEOUT = float(os.environ.get("PULLPUSH_TIMEOUT", "120"))
DEFAULT_PULLPUSH_RETRIES = int(os.environ.get("PULLPUSH_RETRIES", "8"))
DEFAULT_PULLPUSH_BACKOFF_MAX = float(os.environ.get("PULLPUSH_BACKOFF_MAX", "60"))

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from bom_historical import (
    CityProfile,
    build_daily_index,
    daily_weather_for_post_with_fallback,
    post_created_to_local_date,
    resolve_city_profile,
)
from sentiment_client import SentimentClient

logger = logging.getLogger("fetch_historical")

DEFAULT_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SENTIMENT_LABELS = ("negative", "neutral", "positive")

POST_ID_PREFIX = os.environ.get("HIST_POST_ID_PREFIX", "reddit_hist:")
DEFAULT_USER_AGENT = os.environ.get(
    "REDDIT_USER_AGENT", "Mozilla/5.0 (Unimelb CCC Assignment - historical)"
)


def _to_iso_z(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def fetch_reddit_listing(
    listing_url: str,
    user_agent: str,
    max_total: int,
    page_size: int = 100,
    sleep_seconds: float = 1.0,
) -> list[dict]:
    """Paginate a Reddit listing endpoint via 'after'. Returns a list of post 'data' dicts."""
    posts: list[dict] = []
    after: Optional[str] = None
    headers = {"User-Agent": user_agent}
    fetched = 0

    while fetched < max_total:
        sep = "&" if "?" in listing_url else "?"
        url = f"{listing_url}{sep}limit={page_size}"
        if after:
            url += f"&after={after}"

        try:
            r = requests.get(url, headers=headers, timeout=15)
        except requests.RequestException as e:
            logger.warning("Reddit fetch failed (%s): %s", url, e)
            break

        if r.status_code == 429:
            logger.warning("Reddit rate-limited; sleeping 30s then retry once")
            time.sleep(30)
            try:
                r = requests.get(url, headers=headers, timeout=15)
            except requests.RequestException as e:
                logger.warning("Reddit retry failed: %s", e)
                break

        if r.status_code != 200:
            logger.warning("Reddit %s -> HTTP %s", url, r.status_code)
            break

        try:
            payload = r.json()
        except ValueError:
            logger.warning("Reddit returned non-JSON")
            break

        children = payload.get("data", {}).get("children", []) or []
        if not children:
            break

        for c in children:
            d = c.get("data") or {}
            posts.append(d)
        fetched += len(children)
        after = payload.get("data", {}).get("after")
        if not after:
            break
        time.sleep(sleep_seconds)

    return posts


def _pullpush_get_with_retries(
    base_url: str,
    params: dict,
    headers: dict,
    timeout: float,
    max_retries: int,
) -> Optional[requests.Response]:
    """GET with exponential backoff on timeouts / 429 / 503."""
    delay = 2.0
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            r = requests.get(base_url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            last_exc = e
            logger.warning(
                "Pullpush request failed (attempt %d/%d): %s; backing off %.1fs",
                attempt + 1, max_retries, e, min(delay, DEFAULT_PULLPUSH_BACKOFF_MAX),
            )
            time.sleep(min(delay, DEFAULT_PULLPUSH_BACKOFF_MAX))
            delay = min(delay * 1.8, DEFAULT_PULLPUSH_BACKOFF_MAX)
            continue

        if r.status_code in (429, 503):
            logger.warning(
                "Pullpush HTTP %s (attempt %d/%d); backing off %.1fs",
                r.status_code, attempt + 1, max_retries, min(delay, DEFAULT_PULLPUSH_BACKOFF_MAX),
            )
            time.sleep(min(delay, DEFAULT_PULLPUSH_BACKOFF_MAX))
            delay = min(delay * 1.8, DEFAULT_PULLPUSH_BACKOFF_MAX)
            continue

        return r

    if last_exc:
        logger.warning("Pullpush gave up after %d attempts; last error: %s", max_retries, last_exc)
    return None


def fetch_pullpush_submissions(
    subreddit: str,
    user_agent: str,
    max_total: int,
    since_epoch: Optional[float] = None,
    until_epoch: Optional[float] = None,
    page_size: int = 100,
    sleep_seconds: float = 1.0,
    base_url: str = PULLPUSH_BASE_URL,
    request_timeout: float = DEFAULT_PULLPUSH_TIMEOUT,
    max_retries_per_page: int = DEFAULT_PULLPUSH_RETRIES,
) -> list[dict]:
    """Fetch Reddit submissions from Pullpush.io (Pushshift mirror), paginating via 'before'.

    Pullpush returns docs in a flat list (not Reddit's {"data":{"children":[...]}} shape).
    We normalise each record to roughly the same dict shape consumed downstream so the
    rest of the pipeline can stay unchanged.
    """
    posts: list[dict] = []
    headers = {"User-Agent": user_agent}
    before: Optional[int] = int(until_epoch) if until_epoch else None
    consecutive_empty = 0

    while len(posts) < max_total:
        params = {
            "subreddit": subreddit,
            "size": min(page_size, max_total - len(posts)),
            "sort": "desc",
            "sort_type": "created_utc",
        }
        if before is not None:
            params["before"] = before
        if since_epoch is not None:
            params["after"] = int(since_epoch)

        r = _pullpush_get_with_retries(
            base_url,
            params,
            headers,
            timeout=request_timeout,
            max_retries=max_retries_per_page,
        )
        if r is None:
            logger.warning("Pullpush: no response after retries; stopping pagination at %d posts", len(posts))
            break

        if r.status_code != 200:
            logger.warning("Pullpush HTTP %s (params=%s); stopping", r.status_code, params)
            break

        try:
            payload = r.json()
        except ValueError:
            logger.warning("Pullpush returned non-JSON")
            break

        batch = payload.get("data") or []
        if not batch:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                break
            time.sleep(sleep_seconds)
            continue
        consecutive_empty = 0

        target_sr = subreddit.lower()
        kept = 0
        for raw in batch:
            sr = (raw.get("subreddit") or "").lower()
            if sr != target_sr:
                continue
            posts.append(_normalise_pullpush_post(raw))
            kept += 1
        if kept < len(batch):
            logger.info(
                "  Pullpush page: dropped %d/%d non-r/%s rows",
                len(batch) - kept, len(batch), subreddit,
            )

        oldest = min((float(p.get("created_utc") or 0) for p in batch), default=0)
        if not oldest:
            break
        before = int(oldest) - 1
        if since_epoch is not None and before <= since_epoch:
            break

        logger.info("  Pullpush cumulative: %d (oldest reached: %s)",
                    len(posts), datetime.fromtimestamp(oldest, tz=timezone.utc).isoformat())
        time.sleep(sleep_seconds)

    return posts


def _normalise_pullpush_post(raw: dict) -> dict:
    """Map Pullpush submission record to the same shape we expect from Reddit listings."""
    return {
        "id": raw.get("id"),
        "created_utc": raw.get("created_utc"),
        "title": raw.get("title") or "",
        "selftext": raw.get("selftext") or "",
        "subreddit": raw.get("subreddit") or "",
        "permalink": raw.get("permalink") or "",
        "url": raw.get("url") or "",
        "author": raw.get("author") or "",
        "score": raw.get("score") or 0,
        "num_comments": raw.get("num_comments") or 0,
    }


def collect_reddit_history(
    subreddit: str,
    user_agent: str,
    use_official: bool = True,
    use_pullpush: bool = True,
    pullpush_max: int = 3000,
    since_epoch: Optional[float] = None,
    until_epoch: Optional[float] = None,
    pullpush_request_timeout: float = DEFAULT_PULLPUSH_TIMEOUT,
    pullpush_max_retries: int = DEFAULT_PULLPUSH_RETRIES,
) -> list[dict]:
    """Collect Reddit history from official listings and/or Pullpush. Dedupe by post id."""
    by_id: dict[str, dict] = {}

    if use_official:
        base = f"https://www.reddit.com/r/{subreddit}"
        sources = [
            (f"{base}/new.json", 1000),
            (f"{base}/top.json?t=year", 1000),
            (f"{base}/top.json?t=all", 1000),
        ]
        for url, limit in sources:
            logger.info("Reddit listing: %s (max=%d)", url, limit)
            for p in fetch_reddit_listing(url, user_agent, max_total=limit):
                pid = p.get("id")
                if not pid:
                    continue
                created = float(p.get("created_utc") or 0)
                if since_epoch is not None and created < since_epoch:
                    continue
                if until_epoch is not None and created > until_epoch:
                    continue
                if pid not in by_id:
                    by_id[pid] = p
            logger.info("  ... unique cumulative posts: %d", len(by_id))

    if use_pullpush:
        logger.info("Pullpush: subreddit=r/%s max=%d since=%s until=%s",
                    subreddit, pullpush_max,
                    datetime.fromtimestamp(since_epoch, tz=timezone.utc).isoformat()
                    if since_epoch else "unlimited",
                    datetime.fromtimestamp(until_epoch, tz=timezone.utc).isoformat()
                    if until_epoch else "unlimited")
        pp = fetch_pullpush_submissions(
            subreddit=subreddit,
            user_agent=user_agent,
            max_total=pullpush_max,
            since_epoch=since_epoch,
            until_epoch=until_epoch,
            request_timeout=pullpush_request_timeout,
            max_retries_per_page=pullpush_max_retries,
        )
        added = 0
        for p in pp:
            pid = p.get("id")
            if not pid:
                continue
            if pid not in by_id:
                by_id[pid] = p
                added += 1
        logger.info("  Pullpush added %d unique posts (total now %d)", added, len(by_id))

    posts = list(by_id.values())
    posts.sort(key=lambda d: float(d.get("created_utc") or 0))
    return posts


def date_range_of_posts(posts: list[dict], *, tz=None) -> Optional[tuple[date, date]]:
    """Compute (min, max) local date among posts (tz defaults to Melbourne). None if no usable posts."""
    iso_dates: list[str] = []
    for p in posts:
        iso = post_created_to_local_date(p.get("created_utc"), tz=tz)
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
        "weather", "social_platform", "subreddit",
        "title", "selftext", "permalink", "url", "author", "score", "num_comments",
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
            "ELASTICSEARCH_USER and ELASTICSEARCH_PASSWORD before running fetch_historical.py."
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
    sentiment_client: SentimentClient,
    sentiment_model_name: str,
    location: str,
    fallback_days: int = 1,
    *,
    tz=None,
) -> list[dict]:
    documents: list[dict] = []
    skipped_no_weather = 0
    ingested_at = _to_iso_z(datetime.now(timezone.utc))

    for p in posts:
        created = p.get("created_utc")
        weather = daily_weather_for_post_with_fallback(
            created, daily_index, fallback_days=fallback_days, tz=tz
        )
        if weather is None:
            skipped_no_weather += 1
            continue

        text = (p.get("title") or "") + " " + (p.get("selftext") or "")
        try:
            score, label, probs = sentiment_client.score(text)
        except requests.RequestException as e:
            logger.warning("Sentiment service failed for %s: %s", p.get("id"), e)
            score, label, probs = 0.0, "neutral", {"negative": 0.0, "neutral": 1.0, "positive": 0.0}

        try:
            post_created_at = _to_iso_z(
                datetime.fromtimestamp(float(created), tz=timezone.utc)
            )
        except (TypeError, ValueError):
            post_created_at = ingested_at

        permalink = p.get("permalink") or ""
        if permalink and not permalink.startswith("http"):
            permalink = f"https://www.reddit.com{permalink}"

        try:
            score_val = int(p.get("score") or 0)
        except (TypeError, ValueError):
            score_val = 0
        try:
            num_comments_val = int(p.get("num_comments") or 0)
        except (TypeError, ValueError):
            num_comments_val = 0

        doc = {
            "post_created_at": post_created_at,
            "ingested_at": ingested_at,
            "post_id": f"{POST_ID_PREFIX}{p.get('id')}",
            "location": location,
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
            "social_platform": "Reddit",
            "subreddit": p.get("subreddit") or "",
            "title": p.get("title") or "",
            "selftext": p.get("selftext") or "",
            "permalink": permalink,
            "url": p.get("url") or "",
            "author": p.get("author") or "",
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
    # --city only picks CLI *defaults* (subreddit/station-code/location/output filename);
    # --subreddit / --station-code / --location can still be overridden individually for
    # a one-off city outside the three built-in profiles.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--city", default=os.environ.get("BOM_CITY", "melbourne"))
    pre_args, _ = pre.parse_known_args()
    profile: CityProfile = resolve_city_profile(pre_args.city)
    default_subreddit = os.environ.get("REDDIT_SUBREDDIT", profile.name.lower())

    p = argparse.ArgumentParser(description="Backfill historical Reddit + BOM into Elasticsearch")
    p.add_argument("--city", default=pre_args.city,
                    help="melbourne (default) | sydney | brisbane — selects subreddit/"
                         "station-code/location/timezone defaults below")
    p.add_argument("--subreddit", default=default_subreddit)
    p.add_argument("--location", default=profile.name,
                    help="Value written to each document's 'location' field")
    p.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    p.add_argument("--station-code", default=profile.station_code,
                   help="BOM DWO station code (default derived from --city)")
    p.add_argument("--fallback-days", type=int, default=1,
                   help="If a post's date has no BOM data, try +/- N days")
    p.add_argument("--save-local", action="store_true",
                   help="Also save documents.json locally for inspection")
    p.add_argument("--dry-run", action="store_true",
                   help="Skip ES indexing")
    p.add_argument("--max-posts", type=int, default=0,
                   help="Limit total posts after dedupe (0 = no limit)")
    p.add_argument("--no-official", action="store_true",
                   help="Skip Reddit official /new + /top listings")
    p.add_argument("--no-pullpush", action="store_true",
                   help="Skip Pullpush.io historical mirror")
    p.add_argument("--pullpush-max", type=int, default=3000,
                   help="Maximum number of posts to pull from Pullpush.io (default 3000; "
                        "raise this to scale up to tens of thousands)")
    p.add_argument("--since", default=None,
                   help="Only keep posts created on/after this date, YYYY-MM-DD "
                        "(e.g. --since 2023-05-01)")
    p.add_argument("--until", default=None,
                   help="Only keep posts created on/before this date, YYYY-MM-DD "
                        "(e.g. --until 2023-05-02)")
    p.add_argument("--pullpush-timeout", type=float, default=DEFAULT_PULLPUSH_TIMEOUT,
                   help="HTTP read timeout (seconds) per Pullpush request")
    p.add_argument("--pullpush-retries", type=int, default=DEFAULT_PULLPUSH_RETRIES,
                   help="Max retry attempts per Pullpush page on timeout / 429 / 503")
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    profile = resolve_city_profile(args.city)

    logger.info(
        "City: %s | Subreddit: r/%s | BOM station: %s | Location: %s",
        args.city, args.subreddit, args.station_code, args.location,
    )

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
            # End of the day, so posts created on the --until date itself are kept.
            until_dt = datetime.strptime(args.until, "%Y-%m-%d").replace(
                hour=23, minute=59, second=59, tzinfo=timezone.utc
            )
            until_epoch = until_dt.timestamp()
            logger.info("Filtering posts created on/before %s (epoch=%d)", args.until, int(until_epoch))
        except ValueError:
            logger.error("--until must be YYYY-MM-DD, got %r", args.until)
            return 1

    posts = collect_reddit_history(
        args.subreddit,
        args.user_agent,
        use_official=not args.no_official,
        use_pullpush=not args.no_pullpush,
        pullpush_max=args.pullpush_max,
        since_epoch=since_epoch,
        until_epoch=until_epoch,
        pullpush_request_timeout=args.pullpush_timeout,
        pullpush_max_retries=args.pullpush_retries,
    )
    logger.info("Reddit posts (deduped): %d", len(posts))
    if args.max_posts and len(posts) > args.max_posts:
        posts = posts[-args.max_posts:]
        logger.info("Trimmed to most-recent %d", len(posts))

    tz = profile.tzinfo()
    rng = date_range_of_posts(posts, tz=tz)
    if rng is None:
        logger.error("No usable posts; aborting")
        return 1
    start, end = rng
    logger.info("Post date range (%s local): %s ... %s", profile.name, start, end)

    daily_index = build_daily_index(start, end, station_code=args.station_code, profile=profile)
    if not daily_index:
        logger.error("No BOM daily data could be downloaded for %s..%s; aborting", start, end)
        return 2

    sentiment_client = SentimentClient()
    sentiment_model_name = os.environ.get("SENTIMENT_MODEL_NAME", "").strip()
    if not sentiment_model_name:
        try:
            reported = sentiment_client.model_name
        except Exception:
            reported = ""
        sentiment_model_name = (
            reported if reported and reported.lower() != "unknown" else DEFAULT_SENTIMENT_MODEL
        )
    logger.info("Sentiment model: %s", sentiment_model_name)

    docs = build_documents(
        posts, daily_index, sentiment_client, sentiment_model_name, args.location,
        fallback_days=args.fallback_days, tz=tz,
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
        suffix = "" if args.city.lower() == "melbourne" else f"_{args.city}"
        out = Path(__file__).resolve().parent / "output" / f"documents_historical{suffix}.json"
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
