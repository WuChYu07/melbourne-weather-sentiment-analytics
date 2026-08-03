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
etc.) to the frontend.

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

## Deploying

- `sentiment_service/README.md` — build/deploy the shared scoring service to K8s
- `backend/weather_harvester/README.md` — Fission spec workflow for the harvesters
- `k8s/backend-deployment.yaml` / `backend-service.yaml` — deploy the FastAPI backend

Elasticsearch credentials and real config live in gitignored `backend/.env` /
`backend/local.env` (see `backend/.env.example`) and
`backend/services/region_defaults.json` (see the `.example.json` template) —
neither is included here.
