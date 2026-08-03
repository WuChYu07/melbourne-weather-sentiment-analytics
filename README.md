# Melbourne Weather + Social Sentiment Analytics

A cloud-native pipeline that harvests social media posts (Reddit, Mastodon)
mentioning Melbourne, joins them with Bureau of Meteorology weather
observations, scores sentiment (RoBERTa / VADER), and serves the result
through a FastAPI backend backed by Elasticsearch.

**Context:** this is an individually-authored subset extracted from a 5-person
COMP90024 (Cluster and Cloud Computing, University of Melbourne) group
assignment. The original repo used per-file authorship headers for individual
grading — every file kept here carries an explicit `ChengYuan Wu` authorship
tag (or is >50% mine by commit history) in the original repo. Teammates'
modules (a Bluesky harvester, a Jupyter/notebook frontend, core Elasticsearch
query helpers, GDELT/open-meteo harvesters, CI/CD config) are not included.

One consequence: `backend/app.py` originally also exposed a handful of legacy
top-level endpoints (`/reddit_posts`, `/sentiment_by_day`, etc.) that called
into a teammate-owned `services.es` / `services.transport_weather` module.
Those routes are removed in this extract since that module isn't part of it —
the `/regions/{region}/...` API (the actively-developed surface, used
elsewhere in the original project) is untouched and fully self-contained.

## Architecture

```
weather_harvester/              # Fission (serverless) harvesters
├── roberta_analyst/             # Reddit -> RoBERTa sentiment (cron hourly; also
│                                 #   the historical/backfill CLI, --city melbourne|sydney|brisbane)
├── mastodon/                    # Mastodon -> RoBERTa sentiment (cron hourly)
└── weather_data_serialization/   # Elasticsearch index maintenance / prune job

sentiment_service/               # Shared RoBERTa scoring HTTP service (K8s, HPA)
services/region_es.py            # Elasticsearch query layer behind the API
app.py                           # FastAPI backend (/regions/{region}/...)
```

An earlier VADER-based sentiment variant (`vader_analyst/`, lexicon scoring, no HTTP
call to `sentiment-service`) existed as a model-comparison branch and has been
retired in favor of the centralized RoBERTa scoring path above.

Each harvester fetches posts, aligns them with the nearest BOM weather
observation, calls the shared `sentiment-service` for scoring, validates the
result against a shared v4 document schema, and bulk-indexes into
Elasticsearch. The FastAPI backend then serves per-region posts and sentiment
aggregations (`/regions/{region}/posts`, `/regions/{region}/sentiment/overall`,
`/regions/{region}/sentiment/by_day`, `/regions/{region}/sentiment/weather_correlation`,
etc.) to the frontend.

> The Elasticsearch cluster this project originally ran against was hosted on
> university-provided cloud infrastructure (MRC) for the COMP90024 assignment and is no
> longer available, so there's no live/shared instance to point this repo at — see
> **Local development with sample data** below for a way to run everything against a
> throwaway local cluster instead.

## Running the tests

```bash
pip install -r test/requirements.txt -r backend/requirements.txt -r backend/sentiment_service/requirements.txt
pytest test/
```

(`test/requirements.txt` only has `pytest`/`httpx`; the suite also imports `backend.app`
and `backend.sentiment_service` modules directly, which pull in `fastapi`,
`elasticsearch`, and `transformers`/`torch`.)

Tests are split by module: harvester document-validation tests load each
`fetch*.py` directly (isolated import, no live network/ES needed),
`test_region_es*.py` / `test_backend_regions.py` cover the FastAPI regions API
with `region_es` mocked, and `test_migrate_*` / `test_sentiment_*` cover the
index-maintenance job and RoBERTa scoring client.

## Local development with sample data

There's no live Elasticsearch cluster this repo can point at (see note above), so this
spins up a throwaway local one via Docker and fills it with **synthetic** weather +
sentiment documents — enough to run the full API and see real (if fake) numbers out of
`/regions/{region}/sentiment/*`, including the two aggregate-analysis endpoints.

```bash
docker compose up -d          # single-node ES, security disabled, localhost:9200

# both commands below need ELASTICSEARCH_URL set explicitly: this local compose
# cluster serves plain HTTP, but the code's built-in default is https://localhost:9200
export ELASTICSEARCH_URL=http://localhost:9200
export ELASTICSEARCH_USER=elastic        # any non-empty value works; security is disabled
export ELASTICSEARCH_PASSWORD=devlocal

python scripts/seed_local_es.py --recreate --days 90   # ~90 days x 3 cities of fake data

cd backend && python app.py    # http://127.0.0.1:8080
```

Then, e.g.:

```bash
curl 'http://127.0.0.1:8080/regions/melbourne/sentiment/by_day'
curl 'http://127.0.0.1:8080/regions/melbourne/sentiment/weather_correlation?field=temp'
curl 'http://127.0.0.1:8080/regions/melbourne/sentiment/weather_correlation?field=rainfall'
```

`scripts/seed_local_es.py` bakes in a **mild, documented** weather→sentiment signal
(rainy days skew slightly negative, warmer days skew slightly positive, both plus
noise) so `weather_correlation` returns a plausible non-zero number instead of pure
noise — see the script's docstring. This is synthetic data for local development/demo
only, not a claim about real sentiment/weather relationships.

`schema_v4.json` sets `refresh_interval: 5s`, so documents indexed by the seed script
may not appear in query results for a few seconds afterward (Elasticsearch's normal
near-real-time search behavior — not a bug) — if you seed and immediately query and get
zero results, wait a moment and retry.

## Deploying

- `sentiment_service/README.md` — build/deploy the shared scoring service to K8s
- `backend/weather_harvester/README.md` — Fission spec workflow for the harvesters
- `k8s/backend-deployment.yaml` / `backend-service.yaml` — deploy the FastAPI backend

Elasticsearch credentials and real config live in gitignored `backend/.env` /
`backend/local.env` (see `backend/.env.example`) and
`backend/services/region_defaults.json` (see the `.example.json` template) —
neither is included here.
