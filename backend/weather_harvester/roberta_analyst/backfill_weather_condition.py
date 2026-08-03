"""
ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
Backfill weather.condition on existing Elasticsearch docs using BOM DWO CSVs.

Use after upgrading bom_historical.parse_dwo_csv to derive condition from rain + cloud oktas.
Does not re-fetch Reddit or re-run sentiment — only updates nested weather.condition.

Example (port-forward ES first):

    pip install -r requirements.txt
    set ELASTICSEARCH_USER=elastic
    set ELASTICSEARCH_PASSWORD=...
    set ELASTICSEARCH_VERIFY_SSL=false
    python backfill_weather_condition.py --dry-run

    python backfill_weather_condition.py

Environment (same style as weather_data_serialization/migrate_clean.py):
    ELASTICSEARCH_URL   — default https://localhost:9200 (or cluster URL)
    ELASTICSEARCH_USER / ELASTICSEARCH_PASSWORD
    ELASTICSEARCH_VERIFY_SSL — default false
    BOM_DWO_STATION_CODE — same as historical harvester (default IDCJDW3050)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date
from typing import Any, Optional

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk, scan

from bom_historical import DEFAULT_STATION_CODE, build_daily_index

logger = logging.getLogger(__name__)

DEFAULT_INDEX = "melbourne_sentiment_cleaned"

CLUSTER_ES_DEFAULT_URL = "https://elasticsearch-es-http.elastic.svc.cluster.local:9200"
LOCAL_ES_DEFAULT_URL = "https://localhost:9200"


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


def _bom_date_key(bom_observed_at: Any) -> Optional[str]:
    """Normalise bom_observed_at to YYYY-MM-DD for DWO daily lookup."""
    if bom_observed_at is None:
        return None
    s = str(bom_observed_at).strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return None


def _needs_fill(condition: Any) -> bool:
    if condition is None:
        return True
    if not isinstance(condition, str):
        return True
    return not condition.strip()


def run_backfill(
    index: str,
    post_id_prefix: str,
    station_code: str,
    dry_run: bool,
    force: bool,
    scroll_size: int,
    bulk_chunk: int,
) -> dict[str, Any]:
    es = elasticsearch_client()

    must_prefix = {"prefix": {"post_id": post_id_prefix}}
    inner: dict[str, Any]
    if force:
        inner = {"bool": {"filter": [must_prefix]}}
    else:
        inner = {
            "bool": {
                "filter": [
                    must_prefix,
                    {
                        "bool": {
                            "should": [
                                {"bool": {"must_not": [{"exists": {"field": "weather.condition"}}]}},
                                {"term": {"weather.condition": ""}},
                            ],
                            "minimum_should_match": 1,
                        }
                    },
                ]
            }
        }
    # elasticsearch-py 8 scan(): body must include top-level "query" key.
    query_body: dict[str, Any] = {"query": inner}

    pending: list[tuple[str, str, dict[str, Any]]] = []
    scanned = 0

    for hit in scan(
        es,
        query=query_body,
        index=index,
        scroll="5m",
        size=scroll_size,
        preserve_order=False,
    ):
        scanned += 1
        src = hit.get("_source") or {}
        w = src.get("weather")
        if not isinstance(w, dict):
            continue
        if not force and not _needs_fill(w.get("condition")):
            continue
        key = _bom_date_key(w.get("bom_observed_at"))
        if not key:
            continue
        pending.append((hit["_id"], key, w))

    if not pending:
        return {
            "status": "noop",
            "index": index,
            "scanned": scanned,
            "updates_planned": 0,
            "message": "no documents matched or none need filling",
        }

    iso_dates = [p[1] for p in pending]
    d_min = min(date.fromisoformat(x) for x in iso_dates)
    d_max = max(date.fromisoformat(x) for x in iso_dates)
    logger.info(
        "Building BOM DWO index for %s .. %s (station=%s)",
        d_min, d_max, station_code,
    )
    daily_index = build_daily_index(d_min, d_max, station_code=station_code)
    if not daily_index:
        raise RuntimeError(
            "No DWO data loaded — check BOM cache, station code, or network to bom.gov.au"
        )

    actions: list[dict[str, Any]] = []
    skipped_lookup = 0
    for doc_id, day_key, w in pending:
        row = daily_index.get(day_key)
        if not row:
            skipped_lookup += 1
            continue
        cond = (row.get("condition") or "").strip()
        if not cond:
            skipped_lookup += 1
            continue
        actions.append(
            {
                "_op_type": "update",
                "_index": index,
                "_id": doc_id,
                "doc": {"weather": {"condition": cond}},
            }
        )

    if dry_run:
        return {
            "status": "dry_run",
            "index": index,
            "scanned": scanned,
            "candidates": len(pending),
            "updates_would_apply": len(actions),
            "skipped_no_dwo_row": skipped_lookup,
            "sample_doc_ids": [a["_id"] for a in actions[:5]],
        }

    ok = 0
    bulk_errors: list[str] = []
    for i in range(0, len(actions), bulk_chunk):
        chunk = actions[i : i + bulk_chunk]
        n, errs = bulk(es, chunk, raise_on_error=False)
        ok += int(n)
        if errs:
            err_list = errs if isinstance(errs, list) else []
            for e in err_list:
                bulk_errors.append(json.dumps(e)[:400] if isinstance(e, dict) else str(e)[:400])

    return {
        "status": "ok" if not bulk_errors else "completed_with_errors",
        "index": index,
        "scanned": scanned,
        "candidates": len(pending),
        "bulk_updated": ok,
        "skipped_no_dwo_row": skipped_lookup,
        "bulk_error_samples": bulk_errors[:20],
        "bulk_error_total": len(bulk_errors),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Backfill weather.condition from BOM DWO")
    ap.add_argument("--index", default=os.environ.get("ELASTICSEARCH_INDEX", DEFAULT_INDEX))
    ap.add_argument(
        "--post-id-prefix",
        default=os.environ.get("HIST_POST_ID_PREFIX", "reddit_hist:"),
        help="Only update docs whose post_id starts with this (default: reddit_hist:)",
    )
    ap.add_argument(
        "--station-code",
        default=os.environ.get("BOM_DWO_STATION_CODE", DEFAULT_STATION_CODE),
        help="BOM DWO station code used when the historical rows were built",
    )
    ap.add_argument("--dry-run", action="store_true", help="Plan only; no writes")
    ap.add_argument(
        "--force",
        action="store_true",
        help="Update condition for all matching prefix docs, even if already set",
    )
    ap.add_argument("--scroll-size", type=int, default=200)
    ap.add_argument("--bulk-chunk", type=int, default=250)
    args = ap.parse_args()

    try:
        out = run_backfill(
            index=args.index.strip(),
            post_id_prefix=args.post_id_prefix,
            station_code=args.station_code,
            dry_run=args.dry_run,
            force=args.force,
            scroll_size=max(10, args.scroll_size),
            bulk_chunk=max(10, args.bulk_chunk),
        )
        print(json.dumps(out, indent=2))
        return 0 if out.get("status") in ("ok", "dry_run", "noop") else 1
    except Exception as e:
        logger.exception("%s", e)
        print(json.dumps({"status": "error", "message": str(e)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
