"""
COMP90024 Team 5 — ChengYuan Wu & student IDs:1733129.
Fetch Reddit posts and align them with BOM observation time series.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import urllib3
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from bom_align import (
    bom_local_from_obs_row,
    fetch_bom_observation_series,
    nearest_obs_row_for_created_utc,
    observation_row_to_weather,
    observation_time_utc,
    post_created_matches_bom,
)

logger = logging.getLogger(__name__)

SCHEMA_HINT = Path(__file__).resolve().parent / "schema_v3.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_JSON = OUTPUT_DIR / "documents.json"


def validate_document_for_schema_v3(doc, post_label=""):
    """Basic type/field validation against schema_v3 mappings (local check only)."""
    errs = []
    label = f"{post_label}: " if post_label else ""

    required_top = (
        "post_created_at",
        "ingested_at",
        "post_id",
        "location",
        "sentiment_score",
        "weather",
        "social_platform",
        "subreddit",
        "title",
        "selftext",
        "permalink",
        "url",
        "author",
        "score",
        "num_comments",
    )
    for k in required_top:
        if k not in doc:
            errs.append(f"{label}missing '{k}'")

    if errs:
        return errs

    if not isinstance(doc["post_created_at"], str) or not doc["post_created_at"]:
        errs.append(f"{label}post_created_at must be non-empty ISO string")
    if not isinstance(doc["ingested_at"], str) or not doc["ingested_at"]:
        errs.append(f"{label}ingested_at must be non-empty ISO string")
    if not isinstance(doc["post_id"], str) or not doc["post_id"]:
        errs.append(f"{label}post_id must be non-empty string")
    for key in ("location", "social_platform", "subreddit"):
        if not isinstance(doc[key], str):
            errs.append(f"{label}{key} must be string")

    for key in ("title", "selftext", "permalink", "url", "author"):
        if not isinstance(doc[key], str):
            errs.append(f"{label}{key} must be string")

    for key in ("score", "num_comments"):
        if not isinstance(doc[key], int) or isinstance(doc[key], bool):
            errs.append(f"{label}{key} must be integer")

    ss = doc["sentiment_score"]
    if not isinstance(ss, (int, float)) or isinstance(ss, bool):
        errs.append(f"{label}sentiment_score must be float-compatible")

    w = doc["weather"]
    if not isinstance(w, dict):
        errs.append(f"{label}weather must be object")
        return errs

    for wk in ("condition",):
        if wk not in w:
            errs.append(f"{label}weather missing '{wk}'")

    temp = w.get("temp")
    if temp is not None and not isinstance(temp, (int, float)):
        errs.append(f"{label}weather.temp must be number or null")
    if not isinstance(w.get("rainfall"), (int, float)):
        errs.append(f"{label}weather.rainfall must be float-compatible")
    if "condition" in w and (not isinstance(w["condition"], str)):
        errs.append(f"{label}weather.condition must be string")
    bom_at = w.get("bom_observed_at")
    if bom_at is not None and not isinstance(bom_at, str):
        errs.append(f"{label}weather.bom_observed_at must be string or omit")

    return errs


def _reddit_get_with_retry(url: str, headers: dict, timeout: float, retries: int = 3) -> requests.Response:
    last: requests.Response | None = None
    for attempt in range(retries):
        last = requests.get(url, headers=headers, timeout=timeout)
        if last.status_code not in (429, 503):
            return last
        if attempt < retries - 1:
            time.sleep(2**attempt)
    assert last is not None
    return last


def collect_documents(reddit_limit: int | None = None):
    env_raw = os.environ.get("REDDIT_LIMIT")
    limit = reddit_limit
    if limit is None:
        limit = int((env_raw or "100").strip() or "100")
    limit = max(1, min(limit, 100))

    analyzer = SentimentIntensityAnalyzer()

    rows = fetch_bom_observation_series()
    if not rows:
        raise RuntimeError("Failed to get BOM observation series")

    mode = os.environ.get("BOM_POST_MATCH_MODE", "nearest").strip().lower()
    bom_latest_local = bom_local_from_obs_row(rows[0])
    if bom_latest_local is None:
        raise RuntimeError("Unable to parse local/aifstime fields from latest BOM row")

    t_min = observation_time_utc(rows[-1])
    t_max = observation_time_utc(rows[0])

    reddit_url = f"https://www.reddit.com/r/melbourne/new.json?limit={limit}"
    headers = {"User-Agent": "Mozilla/5.0 (Unimelb CCC Assignment)"}
    timeout = float(os.environ.get("REDDIT_TIMEOUT", "45"))
    logger.info(
        "Reddit GET limit=%s REDDIT_LIMIT env=%r override_arg=%s timeout=%ss",
        limit,
        env_raw,
        reddit_limit,
        timeout,
    )

    r_res = _reddit_get_with_retry(reddit_url, headers, timeout)
    r_res.raise_for_status()
    posts = r_res.json()["data"]["children"]

    ingested_at = (
        datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    documents = []
    scanned = 0
    skipped_gap = 0

    for post in posts:
        p_data = post["data"]
        scanned += 1

        created = p_data.get("created_utc")

        if mode in ("melbourne_hour", "utc_window"):
            if not post_created_matches_bom(created, bom_latest_local, match_mode=mode):
                continue

        obs_row = None
        if mode == "all":
            obs_row = rows[0]
        else:
            obs_row = nearest_obs_row_for_created_utc(created, rows)

        if obs_row is None:
            skipped_gap += 1
            continue

        text = (p_data.get("title") or "") + " " + (p_data.get("selftext") or "")
        sentiment_score = analyzer.polarity_scores(text)["compound"]

        if created is not None:
            post_created_at = (
                datetime.fromtimestamp(float(created), tz=timezone.utc)
                .replace(microsecond=0)
                .isoformat()
                .replace("+00:00", "Z")
            )
        else:
            post_created_at = ingested_at

        post_id = p_data.get("id")
        if not post_id:
            continue

        permalink = p_data.get("permalink") or ""
        if permalink and not permalink.startswith("http"):
            permalink = f"https://www.reddit.com{permalink}"

        try:
            score_val = int(p_data.get("score") or 0)
        except (TypeError, ValueError):
            score_val = 0
        try:
            num_comments_val = int(p_data.get("num_comments") or 0)
        except (TypeError, ValueError):
            num_comments_val = 0

        documents.append(
            {
                "post_created_at": post_created_at,
                "ingested_at": ingested_at,
                "post_id": post_id,
                "location": "Melbourne",
                "sentiment_score": float(sentiment_score),
                "weather": observation_row_to_weather(obs_row),
                "social_platform": "Reddit",
                "subreddit": p_data.get("subreddit") or "",
                "title": p_data.get("title") or "",
                "selftext": p_data.get("selftext") or "",
                "permalink": permalink,
                "url": p_data.get("url") or "",
                "author": p_data.get("author") or "",
                "score": score_val,
                "num_comments": num_comments_val,
            }
        )

    span_lo = t_min.isoformat().replace("+00:00", "Z") if t_min else "?"
    span_hi = t_max.isoformat().replace("+00:00", "Z") if t_max else "?"
    logger.info(
        "BOM UTC series range (approx) [%s ... %s]; rows=%s; mode=%s; "
        "Reddit scanned=%s, output=%s, skipped(no nearest match threshold)=%s",
        span_lo,
        span_hi,
        len(rows),
        mode,
        scanned,
        len(documents),
        skipped_gap,
    )
    return documents


def save_documents_local(documents: list[dict], path: Path | None = None) -> Path:
    path = path or OUTPUT_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _elasticsearch_config():
    """Use the same Elasticsearch env vars as harvester for local/cluster parity."""
    verify = os.environ.get("ELASTICSEARCH_VERIFY_SSL", "false").lower() in (
        "1",
        "true",
        "yes",
    )
    return {
        "doc_url_base": os.environ.get(
            "ELASTICSEARCH_DOC_URL",
            "https://elasticsearch-es-http.elastic.svc.cluster.local:9200/melbourne_sentiment_v3/_doc",
        ).rstrip("/"),
        "auth": (
            os.environ.get("ELASTICSEARCH_USER", "elastic"),
            os.environ.get("ELASTICSEARCH_PASSWORD", "elastic"),
        ),
        "verify": verify,
        "timeout": int(os.environ.get("ELASTICSEARCH_TIMEOUT", "30")),
    }


def index_documents_to_elasticsearch(documents: list[dict]) -> tuple[int, list[str]]:
    """Index docs with post_id as _id via PUT index/_doc/{id}; returns (ok_count, errors)."""
    if not documents:
        return 0, []

    cfg = _elasticsearch_config()
    ok = 0
    errors: list[str] = []

    for doc in documents:
        post_id = doc.get("post_id")
        if not post_id:
            errors.append("missing post_id in document")
            continue
        url = f"{cfg['doc_url_base']}/{post_id}"
        try:
            res = requests.put(
                url,
                auth=cfg["auth"],
                json=doc,
                verify=cfg["verify"],
                timeout=cfg["timeout"],
            )
            if res.status_code in (200, 201):
                ok += 1
            else:
                errors.append(f"{post_id}: HTTP {res.status_code} {res.text[:400]}")
        except requests.RequestException as e:
            errors.append(f"{post_id}: {e}")

    return ok, errors


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if SCHEMA_HINT.exists():
        logger.info("Schema reference: %s (write to Elasticsearch only after validation)", SCHEMA_HINT.name)
    else:
        logger.warning("schema_v3.json not found in this folder; please verify mappings manually.")

    try:
        documents = collect_documents()
    except Exception as e:
        logger.exception("%s", e)
        return ({"status": "error", "stage": "collect", "message": str(e)}, 500)

    if not documents:
        logger.warning(
            "No output in this run: post times may be outside the BOM series range or filtered "
            "by BOM_NEAREST_MAX_MINUTES. You can try BOM_POST_MATCH_MODE=all or unset "
            "BOM_NEAREST_MAX_MINUTES."
        )

    all_errs: list[str] = []
    for doc in documents:
        e = validate_document_for_schema_v3(doc, post_label=doc.get("post_id", "?"))
        all_errs.extend(e)

    if all_errs:
        logger.warning("Validation found %s issues (skip Elasticsearch write):", len(all_errs))
        for line in all_errs[:50]:
            logger.warning("  %s", line)
        if len(all_errs) > 50:
            logger.warning("  ... %s more omitted", len(all_errs) - 50)
        return (
            {
                "status": "validation_failed",
                "issues": all_errs[:50],
                "issues_total": len(all_errs),
            },
            422,
        )

    save_local = os.environ.get("SAVE_LOCAL_JSON", "").lower() in ("1", "true", "yes")
    if save_local:
        out_path = save_documents_local(documents)
        logger.info("Saved local copy %s -> %s", len(documents), out_path.resolve())

    indexed_ok, index_errors = index_documents_to_elasticsearch(documents)

    cfg = _elasticsearch_config()
    logger.info(
        "Elasticsearch: indexed %s / %s documents -> %s",
        indexed_ok,
        len(documents),
        cfg["doc_url_base"],
    )
    if index_errors:
        for line in index_errors[:20]:
            logger.error("  ES %s", line)
        if len(index_errors) > 20:
            logger.error("  ... %s more errors omitted", len(index_errors) - 20)
        return (
            {
                "status": "indexed_with_errors",
                "indexed": indexed_ok,
                "total": len(documents),
                "error_samples": index_errors[:20],
                "error_total": len(index_errors),
                "es_url": cfg["doc_url_base"],
            },
            207,
        )

    logger.info("Validation passed (schema_v3); all documents indexed to Elasticsearch")
    return (
        {
            "status": "ok",
            "indexed": indexed_ok,
            "total": len(documents),
            "es_url": cfg["doc_url_base"],
        },
        200,
    )


if __name__ == "__main__":
    body, status = main()
    raise SystemExit(0 if status == 200 else 1)
