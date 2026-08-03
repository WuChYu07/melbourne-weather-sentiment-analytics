"""
ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
One-off local migration: read all docs from a source ES index, enrich weather from BOM DWO CSV,
normalize weather.condition to six labels, drop docs that still have no usable condition,
write into melbourne_sentiment_cleaned.

Not deployed to Fission — run on a machine with ES access and optional BOM network/cache.

Steps:
  1) Scroll source index (all platforms), compute Melbourne date range for BOM CSV fetch.
  2) build_daily_index() from roberta_analyst/bom_historical (rain + oktas -> six labels).
  3) Scroll again: merge CSV weather when the calendar day matches; otherwise normalize existing text.
  4) Bulk index only documents with a normalized condition; count skips.

Env (same style as migrate_clean.py):
  ELASTICSEARCH_URL, ELASTICSEARCH_USER, ELASTICSEARCH_PASSWORD, ELASTICSEARCH_VERIFY_SSL
  SOURCE_INDEX — default melbourne_sentiment_v4
  DEST_INDEX — default melbourne_sentiment_cleaned
  BOM_DWO_STATION_CODE — default IDCJDW3050
  RECREATE_DEST — if true, delete DEST_INDEX before create
  SCROLL_SIZE, BULK_CHUNK

Example:
  cd weather_data_serialization
  pip install -r requirements.txt
  set ELASTICSEARCH_USER=elastic
  set ELASTICSEARCH_PASSWORD=***
  set RECREATE_DEST=true
  python migrate_enrich_to_cleaned.py
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any, Optional

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk, scan

ROOT = Path(__file__).resolve().parent
ROBERTA_ANALYST = ROOT.parent / "roberta_analyst"
if str(ROBERTA_ANALYST) not in sys.path:
    sys.path.insert(0, str(ROBERTA_ANALYST))

from bom_historical import (  # noqa: E402
    DEFAULT_STATION_CODE,
    build_daily_index,
    iso_datetime_to_melbourne_date,
)

logger = logging.getLogger(__name__)

DEFAULT_SOURCE_INDEX = "melbourne_sentiment_v4"
DEFAULT_DEST_INDEX = "melbourne_sentiment_cleaned"

SCHEMA_PATH = ROOT / "schema_v4.json"

CLUSTER_ES_DEFAULT_URL = "https://elasticsearch-es-http.elastic.svc.cluster.local:9200"
LOCAL_ES_DEFAULT_URL = "https://localhost:9200"

CANONICAL_ORDER = (
    "Rain",
    "clear",
    "cloudy",
    "partly cloudy",
    "mostly clear",
    "mostly cloudy",
)


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def default_elasticsearch_url() -> str:
    explicit = os.environ.get("ELASTICSEARCH_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    in_cluster = bool(os.environ.get("KUBERNETES_SERVICE_HOST", "").strip()) or _truthy(
        "CCC_ES_IN_CLUSTER"
    )
    return CLUSTER_ES_DEFAULT_URL if in_cluster else LOCAL_ES_DEFAULT_URL


def elasticsearch_client() -> Elasticsearch:
    verify = _truthy("ELASTICSEARCH_VERIFY_SSL")
    user = os.environ.get("ELASTICSEARCH_USER", "").strip()
    password = os.environ.get("ELASTICSEARCH_PASSWORD", "").strip()
    if not user or not password:
        raise RuntimeError("Set ELASTICSEARCH_USER and ELASTICSEARCH_PASSWORD")

    timeout = float(os.environ.get("ELASTICSEARCH_REQUEST_TIMEOUT", "120"))
    return Elasticsearch(
        default_elasticsearch_url(),
        basic_auth=(user, password),
        verify_certs=verify,
        request_timeout=timeout,
    )


def load_schema_body() -> dict[str, Any]:
    if not SCHEMA_PATH.is_file():
        raise FileNotFoundError(f"Missing {SCHEMA_PATH}")
    with SCHEMA_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def ensure_destination_index(es: Elasticsearch, dest: str) -> None:
    if _truthy("RECREATE_DEST") and es.indices.exists(index=dest):
        logger.warning("Deleting existing index %s (RECREATE_DEST)", dest)
        es.indices.delete(index=dest)

    if es.indices.exists(index=dest):
        logger.info("Destination index already exists: %s", dest)
        return

    body = load_schema_body()
    settings = body.get("settings", {})
    mappings = body.get("mappings", {})
    es.indices.create(index=dest, settings=settings, mappings=mappings)
    logger.info("Created index %s with schema_v4 mappings", dest)


def bom_observed_at_to_date_key(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return None


def calendar_day_for_doc(src: dict[str, Any]) -> Optional[str]:
    """Prefer BOM observation day; else Melbourne local date from post_created_at."""
    w = src.get("weather")
    if isinstance(w, dict):
        k = bom_observed_at_to_date_key(w.get("bom_observed_at"))
        if k:
            return k
    return iso_datetime_to_melbourne_date(src.get("post_created_at"))


def normalize_weather_condition_label(raw: Optional[Any]) -> Optional[str]:
    """Map BOM/realtime/free-text labels to the six canonical strings; None if unusable."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    low = s.lower()

    for c in CANONICAL_ORDER:
        if low == c.lower():
            return c

    if low in ("unknown", "(blank)", "-", "n/a", "na"):
        return None

    if any(
        k in low
        for k in (
            "rain",
            "shower",
            "drizzle",
            "storm",
            "precip",
            "thunder",
            "hail",
        )
    ):
        return "Rain"

    if "mostly" in low and "cloud" in low:
        return "mostly cloudy"
    if "mostly" in low and ("clear" in low or "sunny" in low):
        return "mostly clear"
    if "partly" in low and "cloud" in low:
        return "partly cloudy"
    if "cloud" in low or "overcast" in low:
        return "cloudy"
    if low in ("fine", "sunny", "sun", "clear"):
        return "clear"
    if "fine" in low and "mostly" not in low:
        return "clear"

    return None


def apply_csv_weather(doc: dict[str, Any], row: dict[str, Any]) -> None:
    doc["weather"] = {
        "temp": row.get("temp"),
        "rainfall": float(row.get("rainfall") or 0.0),
        "condition": row.get("condition") or "",
        "bom_observed_at": row.get("bom_observed_at") or "",
    }


def finalize_weather(doc: dict[str, Any]) -> bool:
    """Normalize weather.condition in-place. Return False if doc should be dropped."""
    w = doc.get("weather")
    if not isinstance(w, dict):
        return False
    cond = normalize_weather_condition_label(w.get("condition"))
    if not cond:
        return False
    w["condition"] = cond
    if "rainfall" in w and w["rainfall"] is not None:
        try:
            w["rainfall"] = float(w["rainfall"])
        except (TypeError, ValueError):
            w["rainfall"] = 0.0
    return True


def run_migration(
    source: str,
    dest: str,
    station_code: str,
    scroll_size: int,
    bulk_chunk: int,
    dry_run: bool,
) -> dict[str, Any]:
    es = elasticsearch_client()

    min_d: Optional[date] = None
    max_d: Optional[date] = None
    scanned_range = 0

    for hit in scan(
        es,
        query={
            "query": {"match_all": {}},
            "_source": {"includes": ["weather", "post_created_at"]},
        },
        index=source,
        scroll="5m",
        size=scroll_size,
        preserve_order=False,
    ):
        scanned_range += 1
        src = hit.get("_source") or {}
        dk = calendar_day_for_doc(src)
        if not dk:
            continue
        try:
            d = date.fromisoformat(dk)
        except ValueError:
            continue
        min_d = d if min_d is None or d < min_d else min_d
        max_d = d if max_d is None or d > max_d else max_d

    daily_index: dict[str, dict] = {}
    if min_d is not None and max_d is not None:
        logger.info("BOM DWO date range (Melbourne): %s .. %s", min_d, max_d)
        daily_index = build_daily_index(min_d, max_d, station_code=station_code)
        logger.info("DWO daily rows loaded: %d", len(daily_index))
    else:
        logger.warning("Could not determine any calendar day from source — CSV enrichment skipped")

    if not dry_run:
        ensure_destination_index(es, dest)

    scanned_full = 0
    csv_filled = 0
    text_only = 0
    dropped = 0
    indexed = 0
    bulk_errors: list[str] = []

    batch: list[dict[str, Any]] = []

    for hit in scan(
        es,
        query={"query": {"match_all": {}}},
        index=source,
        scroll="5m",
        size=scroll_size,
        preserve_order=False,
    ):
        scanned_full += 1
        src = copy.deepcopy(hit.get("_source") or {})
        dk = calendar_day_for_doc(src)

        row = daily_index.get(dk) if dk and daily_index else None
        if row:
            apply_csv_weather(src, row)

        if not finalize_weather(src):
            dropped += 1
            continue

        if row:
            csv_filled += 1
        else:
            text_only += 1

        if dry_run:
            indexed += 1
            continue

        batch.append(
            {
                "_op_type": "index",
                "_index": dest,
                "_id": hit["_id"],
                "_source": src,
            }
        )
        if len(batch) >= bulk_chunk:
            ok, errs = bulk(es, batch, raise_on_error=False)
            indexed += int(ok)
            _collect_bulk_errors(errs, bulk_errors)
            batch = []

    if not dry_run and batch:
        ok, errs = bulk(es, batch, raise_on_error=False)
        indexed += int(ok)
        _collect_bulk_errors(errs, bulk_errors)

    result = {
        "status": "ok" if not bulk_errors else "indexed_with_errors",
        "dry_run": dry_run,
        "source_index": source,
        "dest_index": dest,
        "pass1_docs_sampled_for_range": scanned_range,
        "pass2_docs_scanned": scanned_full,
        "weather_filled_from_csv": csv_filled,
        "weather_kept_from_normalized_existing_only": text_only,
        "documents_dropped_no_condition": dropped,
        "documents_written_to_dest": indexed if not dry_run else 0,
        "documents_would_write": indexed if dry_run else None,
        "bulk_error_samples": bulk_errors[:20],
        "bulk_error_total": len(bulk_errors),
    }
    if dry_run:
        del result["documents_written_to_dest"]
    else:
        result.pop("documents_would_write", None)

    return result


def _collect_bulk_errors(errs: Any, out: list[str]) -> None:
    err_list = errs if isinstance(errs, list) else []
    for e in err_list:
        out.append(json.dumps(e)[:500] if isinstance(e, dict) else str(e)[:500])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Enrich weather from BOM CSV + normalize to six labels; write to cleaned index",
    )
    p.add_argument(
        "--source-index",
        default=os.environ.get("SOURCE_INDEX", DEFAULT_SOURCE_INDEX),
        help="Elasticsearch source index (default melbourne_sentiment_v4)",
    )
    p.add_argument(
        "--dest-index",
        default=os.environ.get("DEST_INDEX", DEFAULT_DEST_INDEX),
        help="Destination index (default melbourne_sentiment_cleaned)",
    )
    p.add_argument(
        "--station-code",
        default=os.environ.get("BOM_DWO_STATION_CODE", DEFAULT_STATION_CODE),
        help="BOM DWO station code",
    )
    p.add_argument("--scroll-size", type=int, default=int(os.environ.get("SCROLL_SIZE", "200")))
    p.add_argument("--bulk-chunk", type=int, default=int(os.environ.get("BULK_CHUNK", "250")))
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Count operations only; do not write destination index",
    )
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    try:
        out = run_migration(
            source=args.source_index.strip(),
            dest=args.dest_index.strip(),
            station_code=args.station_code.strip(),
            scroll_size=max(10, args.scroll_size),
            bulk_chunk=max(10, args.bulk_chunk),
            dry_run=args.dry_run,
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0 if out.get("status") == "ok" or args.dry_run else 1
    except Exception as e:
        logger.exception("%s", e)
        print(json.dumps({"status": "error", "message": str(e)}, indent=2, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
