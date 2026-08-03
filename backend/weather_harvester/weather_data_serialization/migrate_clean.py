"""
ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
weather_data_serialization / Fission prune job.

Scan the cleaned Elasticsearch index and delete documents that fail the same
rules as before (unusable weather.condition): missing / non-string ``weather``,
empty condition, '(blank)', case-insensitive 'unknown'.

Does **not** copy from a source index anymore — only **prunes** ``DEST_INDEX``.

Deploy (Fission): package zip must include *.py, schema_v4.json, requirements.txt, build.sh

  cd weather_data_serialization
  python -m zipfile -c specs/weather-clean-src-pack.zip migrate_clean.py schema_v4.json requirements.txt build.sh
  fission spec apply --specdir specs/

Environment:
  ELASTICSEARCH_URL, ELASTICSEARCH_USER, ELASTICSEARCH_PASSWORD — required, no default;
  the script raises RuntimeError at startup if either is unset (see
  ``specs/es-secret.example.yaml`` for injecting them as a Kubernetes/Fission Secret).
  ELASTICSEARCH_VERIFY_SSL — default false
  DEST_INDEX — cleaned index to scan and delete from (default melbourne_sentiment_cleaned)
  SCROLL_SIZE — default 200
  BULK_CHUNK — bulk delete chunk size (default 250)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk, scan

logger = logging.getLogger(__name__)

DEFAULT_DEST_INDEX = "melbourne_sentiment_cleaned"

CLUSTER_ES_DEFAULT_URL = "https://elasticsearch-es-http.elastic.svc.cluster.local:9200"
LOCAL_ES_DEFAULT_URL = "https://localhost:9200"


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def default_elasticsearch_url() -> str:
    explicit = os.environ.get("ELASTICSEARCH_URL", "").strip()
    if explicit:
        return explicit
    in_cluster = bool(os.environ.get("KUBERNETES_SERVICE_HOST", "").strip()) or _truthy(
        "CCC_ES_IN_CLUSTER"
    )
    return CLUSTER_ES_DEFAULT_URL if in_cluster else LOCAL_ES_DEFAULT_URL


def elasticsearch_client() -> Elasticsearch:
    verify = _truthy("ELASTICSEARCH_VERIFY_SSL")
    user = (os.environ.get("ELASTICSEARCH_USER") or "").strip()
    password = (os.environ.get("ELASTICSEARCH_PASSWORD") or "").strip()
    if not user or not password:
        raise RuntimeError("Set ELASTICSEARCH_USER and ELASTICSEARCH_PASSWORD")

    timeout = float(os.environ.get("ELASTICSEARCH_REQUEST_TIMEOUT", "120"))
    return Elasticsearch(
        default_elasticsearch_url(),
        basic_auth=(user, password),
        verify_certs=verify,
        request_timeout=timeout,
    )


def _bad_condition(value: Any) -> bool:
    """True if this condition qualifies the document for deletion from the cleaned index."""
    if value is None:
        return True
    if not isinstance(value, str):
        return True
    s = value.strip()
    if not s:
        return True
    if s.lower() == "unknown":
        return True
    if s == "(blank)":
        return True
    return False


def should_exclude_document(source: dict[str, Any]) -> bool:
    """True when the document should not remain in the cleaned index."""
    w = source.get("weather")
    if not isinstance(w, dict):
        return True
    return _bad_condition(w.get("condition"))


def run_cleanup() -> dict[str, Any]:
    dest = (os.environ.get("DEST_INDEX") or DEFAULT_DEST_INDEX).strip() or DEFAULT_DEST_INDEX
    scroll_size = max(10, int(os.environ.get("SCROLL_SIZE", "200")))
    bulk_chunk = max(10, int(os.environ.get("BULK_CHUNK", "250")))

    logger.info("Cleanup bad weather rows in index %s (default %s)", dest, DEFAULT_DEST_INDEX)

    es = elasticsearch_client()
    if not es.indices.exists(index=dest):
        out = {
            "status": "noop",
            "message": f"index {dest!r} does not exist",
            "cleaned_index": dest,
            "scanned": 0,
            "marked_for_delete": 0,
            "deleted": 0,
        }
        logger.warning("%s", out["message"])
        return out

    scanned = 0
    marked_for_delete = 0
    deleted = 0
    bulk_errors: list[str] = []
    batch: list[dict[str, Any]] = []

    def flush_batch() -> None:
        nonlocal batch, deleted
        if not batch:
            return
        ok, errs = bulk(es, batch, raise_on_error=False)
        deleted += int(ok)
        _collect_bulk_errors(errs, bulk_errors)
        batch = []

    for hit in scan(
        es,
        query={"query": {"match_all": {}}},
        index=dest,
        scroll="5m",
        size=scroll_size,
        preserve_order=False,
    ):
        scanned += 1
        src = hit.get("_source") or {}
        if should_exclude_document(src):
            marked_for_delete += 1
            batch.append({"_op_type": "delete", "_index": dest, "_id": hit["_id"]})
            if len(batch) >= bulk_chunk:
                flush_batch()

    flush_batch()

    status_key = "ok" if not bulk_errors else "deleted_with_errors"
    result = {
        "status": status_key,
        "cleaned_index": dest,
        "scanned": scanned,
        "marked_for_delete": marked_for_delete,
        "deleted": deleted,
        "bulk_error_samples": bulk_errors[:20],
        "bulk_error_total": len(bulk_errors),
    }
    logger.info(
        "Cleanup done: scanned=%s delete_candidates=%s deleted=%s bulk_errors=%s",
        scanned,
        marked_for_delete,
        deleted,
        len(bulk_errors),
    )
    return result


def _collect_bulk_errors(errs: Any, out: list[str]) -> None:
    err_list = errs if isinstance(errs, list) else []
    for e in err_list:
        out.append(json.dumps(e)[:500] if isinstance(e, dict) else str(e)[:500])


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        out = run_cleanup()
        status = 200 if out.get("status") in ("ok", "noop") else 207
        return out, status
    except Exception as e:
        logger.exception("%s", e)
        return {"status": "error", "message": str(e)}, 500


if __name__ == "__main__":
    body, status = main()
    print(json.dumps(body, indent=2))
    sys.exit(0 if status == 200 else 1)
