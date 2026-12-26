"""
Melbourne sentiment analytics (my part of a group project).
Mastodon harvester (Melbourne hashtag) -> Roberta sentiment-service -> Elasticsearch.

Output schema is the unified v4 schema (same as Reddit / Bluesky), so all
platforms land in a single index. Sentiment is delegated to the cluster-side
sentiment-service so we stay consistent with the other harvesters.

Configurable env vars:
- MASTODON_LIMIT          (default 100)         max posts to fetch per run
- MASTODON_INSTANCE       (default mstdn.social) Mastodon instance host
- MASTODON_HASHTAG        (default melbourne)   tag timeline to query
- SENTIMENT_SERVICE_URL   (default in-cluster)  RoBERTa scoring service
- SENTIMENT_BATCH_SIZE    (default 64)
- ELASTICSEARCH_DOC_URL   (default cluster /melbourne_sentiment_cleaned/_doc)
- ELASTICSEARCH_BULK_URL  (default cluster /melbourne_sentiment_cleaned/_bulk)
- ELASTICSEARCH_USER / _PASSWORD / _VERIFY_SSL / _TIMEOUT
- BOM_POST_MATCH_MODE     nearest|all|melbourne_hour|utc_window  (default nearest)
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import urllib3

sys.path.insert(0, str(Path(__file__).resolve().parent))

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from bom_align import (  # type: ignore  # noqa: E402
    bom_local_from_obs_row,
    fetch_bom_observation_series,
    nearest_obs_row_for_created_utc,
    observation_row_to_weather,
    observation_time_utc,
    post_created_matches_bom,
)
from sentiment_client import SentimentClient  # type: ignore  # noqa: E402

logger = logging.getLogger(__name__)

SCHEMA_HINT = Path(__file__).resolve().parent / "schema_v4.json"
if not SCHEMA_HINT.exists():
    SCHEMA_HINT = Path(__file__).resolve().parent.parent / "roberta_analyst" / "schema_v4.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_JSON = OUTPUT_DIR / "documents_mastodon.json"

DEFAULT_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SENTIMENT_LABELS = ("negative", "neutral", "positive")

_LINE_BREAK_RE = re.compile(r"<br\s*/?>|</p>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]*>")


def clean_html(raw_html: str) -> str:
    """Mastodon HTML -> plain text: keep words apart at line breaks, decode ``&amp;`` etc."""
    text = _LINE_BREAK_RE.sub(" ", raw_html or "")
    text = html.unescape(_HTML_TAG_RE.sub("", text))
    return " ".join(text.split())


def validate_document_for_schema_v4(doc, post_label=""):
    """Same validator the other harvesters use; keeps schema in sync."""
    errs = []
    label = f"{post_label}: " if post_label else ""

    required_top = (
        "post_created_at",
        "ingested_at",
        "post_id",
        "location",
        "sentiment_score",
        "sentiment_label",
        "sentiment_model",
        "sentiment_probs",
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

    sl = doc["sentiment_label"]
    if not isinstance(sl, str) or sl not in SENTIMENT_LABELS:
        errs.append(f"{label}sentiment_label must be one of {SENTIMENT_LABELS}")

    if not isinstance(doc["sentiment_model"], str) or not doc["sentiment_model"]:
        errs.append(f"{label}sentiment_model must be non-empty string")

    sp = doc["sentiment_probs"]
    if not isinstance(sp, dict):
        errs.append(f"{label}sentiment_probs must be object")
    else:
        for pk in SENTIMENT_LABELS:
            v = sp.get(pk)
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                errs.append(f"{label}sentiment_probs.{pk} must be float-compatible")

    w = doc["weather"]
    if not isinstance(w, dict):
        errs.append(f"{label}weather must be object")
        return errs
    if "condition" not in w:
        errs.append(f"{label}weather missing 'condition'")
    temp = w.get("temp")
    if temp is not None and not isinstance(temp, (int, float)):
        errs.append(f"{label}weather.temp must be number or null")
    if not isinstance(w.get("rainfall"), (int, float)):
        errs.append(f"{label}weather.rainfall must be float-compatible")
    if "condition" in w and not isinstance(w["condition"], str):
        errs.append(f"{label}weather.condition must be string")
    bom_at = w.get("bom_observed_at")
    if bom_at is not None and not isinstance(bom_at, str):
        errs.append(f"{label}weather.bom_observed_at must be string or omit")
    return errs


def _mastodon_fetch(limit: int) -> list[dict]:
    instance = os.environ.get("MASTODON_INSTANCE", "mstdn.social").strip()
    tag = os.environ.get("MASTODON_HASHTAG", "melbourne").strip()
    base_url = f"https://{instance}/api/v1/timelines/tag/{tag}"
    headers = {"User-Agent": "Mozilla/5.0 (Unimelb CCC Assignment)"}

    posts: list[dict] = []
    max_id: str | None = None
    timeout = float(os.environ.get("MASTODON_TIMEOUT", "10"))

    while len(posts) < limit:
        params = {"limit": min(40, limit - len(posts))}
        if max_id:
            params["max_id"] = max_id
        r_res = requests.get(base_url, headers=headers, params=params, timeout=timeout)
        r_res.raise_for_status()
        data = r_res.json()
        if not data:
            break
        posts.extend(data)
        max_id = data[-1].get("id")
        if not max_id:
            break
        time.sleep(1)
    return posts


def collect_documents(mastodon_limit: int | None = None) -> list[dict]:
    limit = mastodon_limit if mastodon_limit is not None else int(
        os.environ.get("MASTODON_LIMIT", "100")
    )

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

    rows = fetch_bom_observation_series()
    if not rows:
        raise RuntimeError("Failed to get BOM observation series")

    mode = os.environ.get("BOM_POST_MATCH_MODE", "nearest").strip().lower()
    bom_latest_local = bom_local_from_obs_row(rows[0])
    if bom_latest_local is None:
        raise RuntimeError("Unable to parse local/aifstime fields from latest BOM row")

    t_min = observation_time_utc(rows[-1])
    t_max = observation_time_utc(rows[0])

    posts = _mastodon_fetch(limit)

    ingested_at = (
        datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )

    prepared: list[dict] = []
    scanned = 0
    skipped_gap = 0

    for post in posts:
        scanned += 1
        created_at_str = post.get("created_at")
        created = None
        post_created_at = ingested_at
        if created_at_str:
            try:
                dt = datetime.strptime(
                    created_at_str, "%Y-%m-%dT%H:%M:%S.%fZ"
                ).replace(tzinfo=timezone.utc)
                created = dt.timestamp()
                post_created_at = dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
            except Exception:
                pass

        if mode in ("melbourne_hour", "utc_window"):
            if not post_created_matches_bom(created, bom_latest_local, match_mode=mode):
                continue

        if mode == "all":
            obs_row = rows[0]
        else:
            obs_row = nearest_obs_row_for_created_utc(created, rows)

        if obs_row is None:
            skipped_gap += 1
            weather_data = {"condition": "Unknown", "temp": None, "rainfall": 0.0}
        else:
            weather_data = observation_row_to_weather(obs_row)

        post_id = post.get("id")
        if not post_id:
            continue

        raw_text = clean_html(post.get("content", ""))
        title = (raw_text[:50] + "...") if len(raw_text) > 50 else raw_text
        url = post.get("url") or ""
        permalink = url

        try:
            score_val = int(post.get("favourites_count") or 0)
        except (TypeError, ValueError):
            score_val = 0
        try:
            num_comments_val = int(post.get("replies_count") or 0)
        except (TypeError, ValueError):
            num_comments_val = 0

        account = post.get("account", {}) or {}
        author = account.get("username", "") or account.get("acct", "") or ""

        prepared.append(
            {
                "post_created_at": post_created_at,
                "post_id": str(post_id),
                "weather": weather_data,
                "title": title,
                "selftext": raw_text,
                "permalink": permalink,
                "url": url,
                "author": author,
                "score": score_val,
                "num_comments": num_comments_val,
                "text": raw_text,
            }
        )

    batch_size = max(1, int(os.environ.get("SENTIMENT_BATCH_SIZE", "64")))
    scored: list[dict] = []
    for i in range(0, len(prepared), batch_size):
        chunk = prepared[i : i + batch_size]
        try:
            chunk_results = sentiment_client.score_batch([x["text"] for x in chunk])
        except requests.RequestException as e:
            logger.error(
                "Sentiment batch call failed for docs %s..%s: %s", i, i + len(chunk) - 1, e
            )
            chunk_results = [
                {"score": 0.0, "label": "neutral", "probs": {"negative": 0.0, "neutral": 1.0, "positive": 0.0}}
                for _ in chunk
            ]
        if len(chunk_results) != len(chunk):
            while len(chunk_results) < len(chunk):
                chunk_results.append(
                    {"score": 0.0, "label": "neutral", "probs": {"negative": 0.0, "neutral": 1.0, "positive": 0.0}}
                )
            chunk_results = chunk_results[: len(chunk)]
        scored.extend(chunk_results)

    documents: list[dict] = []
    for item, sent in zip(prepared, scored):
        sent_probs = sent.get("probs", {}) if isinstance(sent, dict) else {}
        sent_label = str(sent.get("label", "neutral")) if isinstance(sent, dict) else "neutral"
        sentiment_probs = {
            "negative": float(sent_probs.get("negative", 0.0) or 0.0),
            "neutral": float(sent_probs.get("neutral", 0.0) or 0.0),
            "positive": float(sent_probs.get("positive", 0.0) or 0.0),
        }
        sentiment_label = sent_label if sent_label in SENTIMENT_LABELS else "neutral"
        try:
            sentiment_score = float(sent.get("score", 0.0)) if isinstance(sent, dict) else 0.0
        except (TypeError, ValueError):
            sentiment_score = 0.0

        documents.append(
            {
                "post_created_at": item["post_created_at"],
                "ingested_at": ingested_at,
                "post_id": item["post_id"],
                "location": "Melbourne",
                "sentiment_score": sentiment_score,
                "sentiment_label": sentiment_label,
                "sentiment_model": sentiment_model_name,
                "sentiment_probs": sentiment_probs,
                "weather": item["weather"],
                "social_platform": "Mastodon",
                "subreddit": "",
                "title": item["title"],
                "selftext": item["selftext"],
                "permalink": item["permalink"],
                "url": item["url"],
                "author": item["author"],
                "score": item["score"],
                "num_comments": item["num_comments"],
            }
        )

    span_lo = t_min.isoformat().replace("+00:00", "Z") if t_min else "?"
    span_hi = t_max.isoformat().replace("+00:00", "Z") if t_max else "?"
    logger.info(
        "BOM UTC series range (approx) [%s ... %s]; rows=%s; mode=%s; "
        "Mastodon scanned=%s, output=%s, skipped(no nearest match)=%s, sentiment_batch_size=%s",
        span_lo,
        span_hi,
        len(rows),
        mode,
        scanned,
        len(documents),
        skipped_gap,
        batch_size,
    )
    return documents


def save_documents_local(documents: list[dict], path: Path | None = None) -> Path:
    path = path or OUTPUT_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _es_config() -> dict:
    """Read Elasticsearch creds from env. Defaults assume in-cluster ECK."""
    verify = os.environ.get("ELASTICSEARCH_VERIFY_SSL", "false").lower() in ("1", "true", "yes")
    user = os.environ.get("ELASTICSEARCH_USER", "").strip()
    password = os.environ.get("ELASTICSEARCH_PASSWORD", "").strip()
    if not user or not password:
        raise RuntimeError(
            "Elasticsearch credentials are not configured. Set environment variables "
            "ELASTICSEARCH_USER and ELASTICSEARCH_PASSWORD before running fetch_mastodon.py."
        )
    return {
        "doc_url_base": os.environ.get(
            "ELASTICSEARCH_DOC_URL",
            "https://elasticsearch-es-http.elastic.svc.cluster.local:9200/melbourne_sentiment_cleaned/_doc",
        ).rstrip("/"),
        "bulk_url": os.environ.get(
            "ELASTICSEARCH_BULK_URL",
            "https://elasticsearch-es-http.elastic.svc.cluster.local:9200/melbourne_sentiment_cleaned/_bulk",
        ),
        "auth": (user, password),
        "verify": verify,
        "timeout": int(os.environ.get("ELASTICSEARCH_TIMEOUT", "30")),
    }


def index_documents_to_elasticsearch(documents: list[dict]) -> tuple[int, list[str]]:
    """Bulk index Mastodon docs. Mastodon ids are short/alphanum so we still
    namespace them with `mstdn_` prefix to avoid colliding with Reddit/Bluesky ids."""
    if not documents:
        return 0, []

    cfg = _es_config()
    lines: list[str] = []
    for doc in documents:
        post_id = doc.get("post_id")
        if not post_id:
            continue
        es_id = f"mstdn_{post_id}"
        lines.append(json.dumps({"index": {"_id": es_id}}))
        lines.append(json.dumps(doc, ensure_ascii=False))
    if not lines:
        return 0, ["no doc had post_id"]

    body = "\n".join(lines) + "\n"
    try:
        res = requests.post(
            cfg["bulk_url"],
            auth=cfg["auth"],
            data=body.encode("utf-8"),
            headers={"Content-Type": "application/x-ndjson"},
            verify=cfg["verify"],
            timeout=cfg["timeout"],
        )
    except requests.RequestException as e:
        return 0, [f"bulk request failed: {e}"]

    if res.status_code >= 400:
        return 0, [f"bulk HTTP {res.status_code} {res.text[:400]}"]

    try:
        payload = res.json()
    except ValueError:
        return 0, [f"bulk non-json response: {res.text[:400]}"]

    items = payload.get("items", [])
    ok = 0
    errors: list[str] = []
    for it in items:
        op = next(iter(it.values())) if it else {}
        if op.get("error"):
            errors.append(
                f"{op.get('_id', '?')}: {op['error'].get('type')} {op['error'].get('reason')}"
            )
        else:
            ok += 1
    return ok, errors


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if SCHEMA_HINT.exists():
        logger.info("Schema reference: %s (write to ES only after validation)", SCHEMA_HINT.name)
    else:
        logger.warning("schema_v4.json not found in this folder; please verify mappings manually.")

    try:
        documents = collect_documents()
    except Exception as e:
        logger.exception("%s", e)
        return ({"status": "error", "stage": "collect", "message": str(e)}, 500)

    if not documents:
        logger.warning("No output in this run.")

    all_errs: list[str] = []
    for doc in documents:
        all_errs.extend(validate_document_for_schema_v4(doc, post_label=str(doc.get("post_id", "?"))))

    if all_errs:
        logger.warning("Validation found %s issues (skip ES write):", len(all_errs))
        for line in all_errs[:50]:
            logger.warning("  %s", line)
        return (
            {"status": "validation_failed", "issues": all_errs[:50], "issues_total": len(all_errs)},
            422,
        )

    if os.environ.get("SAVE_LOCAL_JSON", "").lower() in ("1", "true", "yes"):
        out_path = save_documents_local(documents)
        logger.info("Saved local copy %s -> %s", len(documents), out_path.resolve())

    indexed_ok, index_errors = index_documents_to_elasticsearch(documents)
    cfg = _es_config()
    logger.info(
        "Elasticsearch: indexed %s / %s documents -> %s",
        indexed_ok,
        len(documents),
        cfg["bulk_url"],
    )
    if index_errors:
        for line in index_errors[:20]:
            logger.error("  ES %s", line)
        return (
            {
                "status": "indexed_with_errors",
                "indexed": indexed_ok,
                "total": len(documents),
                "error_samples": index_errors[:20],
                "error_total": len(index_errors),
                "es_url": cfg["bulk_url"],
            },
            207,
        )

    logger.info("Validation passed (schema_v4); indexed %s documents to Elasticsearch", indexed_ok)
    return (
        {"status": "ok", "indexed": indexed_ok, "total": len(documents), "es_url": cfg["bulk_url"]},
        200,
    )


if __name__ == "__main__":
    body, status = main()
    raise SystemExit(0 if status == 200 else 1)
