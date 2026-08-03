"""
ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
Seed a local Elasticsearch (see docker-compose.yml) with synthetic weather+sentiment
documents, for local development / demoing the `/regions/{region}/sentiment/*` API
without a live harvester or the original MRC-hosted cluster this project targeted in
production (no longer available; see root README).

NOT deployed anywhere — a dev-only convenience script, not a Fission function.

Writes one index per city matching region_es.py's zero-config default
(SENTIMENT_INDEX_TEMPLATE="{region}_sentiment_v4"): melbourne_sentiment_v4,
sydney_sentiment_v4, brisbane_sentiment_v4. Weather condition labels are derived with
the same `bom_historical.derive_dwo_condition` used by the real historical harvester,
so the six canonical labels line up exactly with production data.

The data has a *deliberate, mild, documented* signal baked in so the
`/sentiment/weather_correlation` endpoint returns a plausible non-zero number instead
of pure noise: rainy days skew sentiment slightly negative, warmer days skew slightly
positive, both plus randomized noise on top. This is synthetic data for local
development/demo purposes only — not a claim about real sentiment/weather relationships.

Usage (after `docker compose up -d`):

    set ELASTICSEARCH_URL=http://localhost:9200
    set ELASTICSEARCH_USER=elastic
    set ELASTICSEARCH_PASSWORD=devlocal
    python scripts/seed_local_es.py --recreate --days 90

(Any non-empty user/password works — the local compose cluster has
xpack.security.enabled=false, so credentials aren't actually checked.)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

ROOT = Path(__file__).resolve().parent.parent
ROBERTA_ANALYST = ROOT / "backend" / "weather_harvester" / "roberta_analyst"
if str(ROBERTA_ANALYST) not in sys.path:
    sys.path.insert(0, str(ROBERTA_ANALYST))

from bom_historical import derive_dwo_condition  # noqa: E402  (reuse real domain logic)

logger = logging.getLogger("seed_local_es")

SCHEMA_PATH = ROBERTA_ANALYST / "schema_v4.json"

CITIES = ("melbourne", "sydney", "brisbane")
PLATFORMS = ("Reddit", "Mastodon")
SENTIMENT_MODEL = "synthetic-seed-v1"

# This script's own local-dev default (HTTP, no TLS) — deliberately different from
# region_es.py's default of https://localhost:9200, since docker-compose.yml runs with
# xpack.security.enabled=false (plain HTTP). Set ELASTICSEARCH_URL explicitly for both
# this script and `python app.py` (see README).
LOCAL_ES_DEFAULT_URL = "http://localhost:9200"


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def elasticsearch_client() -> Elasticsearch:
    url = os.environ.get("ELASTICSEARCH_URL", "").strip() or LOCAL_ES_DEFAULT_URL
    verify = _truthy("ELASTICSEARCH_VERIFY_SSL")
    user = os.environ.get("ELASTICSEARCH_USER", "").strip()
    password = os.environ.get("ELASTICSEARCH_PASSWORD", "").strip()
    if not user or not password:
        raise RuntimeError(
            "Set ELASTICSEARCH_USER and ELASTICSEARCH_PASSWORD (any value works against "
            "the local docker-compose cluster, which has security disabled)."
        )
    timeout = float(os.environ.get("ELASTICSEARCH_REQUEST_TIMEOUT", "30"))
    return Elasticsearch(
        url,
        basic_auth=(user, password),
        verify_certs=verify,
        request_timeout=timeout,
    )


def load_schema_body() -> dict[str, Any]:
    with SCHEMA_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def ensure_index(es: Elasticsearch, index: str, recreate: bool) -> None:
    if recreate and es.indices.exists(index=index):
        logger.warning("Deleting existing index %s (--recreate)", index)
        es.indices.delete(index=index)
    if es.indices.exists(index=index):
        logger.info("Index already exists: %s", index)
        return
    body = load_schema_body()
    es.indices.create(
        index=index, settings=body.get("settings", {}), mappings=body.get("mappings", {})
    )
    logger.info("Created index %s", index)


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _sentiment_probs_for_label(label: str, rng: random.Random) -> dict[str, float]:
    """Plausible 3-class probs consistent with the chosen top label."""
    base = {"negative": 0.15, "neutral": 0.15, "positive": 0.15}
    base[label] = 0.7
    noisy = {k: max(0.01, v + rng.uniform(-0.03, 0.03)) for k, v in base.items()}
    total = sum(noisy.values())
    return {k: round(v / total, 4) for k, v in noisy.items()}


def generate_weather(rng: random.Random, day_of_year: int) -> tuple[float, float, float]:
    """Return (temp_c, rainfall_mm, okta) with a mild seasonal temperature cycle."""
    seasonal = 6.0 * (0.5 - abs(((day_of_year % 365) - 182.5) / 182.5))
    temp = _clip(rng.gauss(18 + seasonal, 4.0), -2.0, 42.0)
    rainfall = round(rng.expovariate(1 / 3.0), 1) if rng.random() < 0.3 else 0.0
    okta = rng.uniform(0, 8)
    return round(temp, 1), rainfall, okta


def generate_documents(
    days: int, min_per_day: int, max_per_day: int, seed: int
) -> list[dict]:
    rng = random.Random(seed)
    docs: list[dict] = []
    today = datetime.now(timezone.utc).date()
    ingested_at = (
        datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )

    for city in CITIES:
        for day_offset in range(days):
            day = today - timedelta(days=day_offset)
            temp, rainfall, okta = generate_weather(rng, day.timetuple().tm_yday)
            condition = derive_dwo_condition(rainfall, okta, okta)

            # Deliberate, mild, documented signal for the correlation endpoint demo.
            # (0.02/degree: comparable in size to the baseline noise's std of 0.3, so it
            # shows up as a modest, plausible correlation rather than ~0 or a suspiciously
            # perfect one — see the temp std of the seasonal+gaussian cycle above.)
            rain_effect = -0.15 if condition == "Rain" else 0.0
            temp_effect = 0.02 * (temp - 20.0)

            n_posts = rng.randint(min_per_day, max_per_day)
            for i in range(n_posts):
                platform = rng.choice(PLATFORMS)
                baseline = rng.gauss(0.0, 0.3)
                score = _clip(baseline + rain_effect + temp_effect, -1.0, 1.0)
                label = (
                    "positive" if score > 0.15 else "negative" if score < -0.15 else "neutral"
                )
                probs = _sentiment_probs_for_label(label, rng)

                post_dt = datetime(
                    day.year, day.month, day.day,
                    rng.randint(0, 23), rng.randint(0, 59),
                    tzinfo=timezone.utc,
                )
                post_id = f"synthetic_{city}_{platform.lower()}_{day.isoformat()}_{i}"

                docs.append(
                    {
                        "post_created_at": post_dt.replace(microsecond=0)
                        .isoformat()
                        .replace("+00:00", "Z"),
                        "ingested_at": ingested_at,
                        "post_id": post_id,
                        "location": city.title(),
                        "sentiment_score": round(score, 4),
                        "sentiment_label": label,
                        "sentiment_model": SENTIMENT_MODEL,
                        "sentiment_probs": probs,
                        "weather": {
                            "temp": temp,
                            "condition": condition,
                            "rainfall": rainfall,
                            "bom_observed_at": day.isoformat(),
                        },
                        "social_platform": platform,
                        "subreddit": city.lower() if platform == "Reddit" else "",
                        "title": f"Synthetic {platform} post about {city.title()} weather ({condition})",
                        "selftext": "Synthetic seed data generated by scripts/seed_local_es.py for local dev.",
                        "permalink": f"https://example.invalid/{post_id}",
                        "url": f"https://example.invalid/{post_id}",
                        "author": f"synthetic_user_{i % 7}",
                        "score": rng.randint(0, 200),
                        "num_comments": rng.randint(0, 50),
                    }
                )
    return docs


def index_documents(es: Elasticsearch, docs: list[dict]) -> tuple[int, list[str]]:
    by_city_index = {c: f"{c}_sentiment_v4" for c in CITIES}

    def actions():
        for doc in docs:
            index = by_city_index[doc["location"].lower()]
            yield {"_op_type": "index", "_index": index, "_id": doc["post_id"], "_source": doc}

    ok, errors = bulk(es, actions(), raise_on_error=False)
    err_list = errors if isinstance(errors, list) else []
    return int(ok), [str(e)[:300] for e in err_list]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(
        description="Seed local Elasticsearch with synthetic weather+sentiment documents."
    )
    ap.add_argument("--days", type=int, default=90, help="Days of history to generate (default 90)")
    ap.add_argument("--min-per-day", type=int, default=2, help="Min posts per city per day (default 2)")
    ap.add_argument("--max-per-day", type=int, default=6, help="Max posts per city per day (default 6)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default 42)")
    ap.add_argument("--recreate", action="store_true", help="Delete and recreate each city index first")
    args = ap.parse_args()

    if args.min_per_day > args.max_per_day:
        logger.error("--min-per-day cannot exceed --max-per-day")
        return 2

    es = elasticsearch_client()

    for city in CITIES:
        ensure_index(es, f"{city}_sentiment_v4", recreate=args.recreate)

    docs = generate_documents(args.days, args.min_per_day, args.max_per_day, args.seed)
    logger.info(
        "Generated %d synthetic documents across %d cities / %d days",
        len(docs), len(CITIES), args.days,
    )

    ok, errors = index_documents(es, docs)
    logger.info("Indexed %d / %d documents", ok, len(docs))
    if errors:
        logger.error("Sample errors:")
        for e in errors[:10]:
            logger.error("  %s", e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
