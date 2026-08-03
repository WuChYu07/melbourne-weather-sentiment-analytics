# weather_harvester

Per-platform Fission harvesters that collect Melbourne-related social posts,
attach the latest BOM observation as `weather`, score the text with the
shared `sentiment-service` (RoBERTa or VADER), and bulk-index the result into
the unified Elasticsearch index `melbourne_sentiment_v4`.

> This is an extract of my own modules from a 5-person COMP90024 group
> assignment — a third harvester platform (Bluesky) existed in the original
> project but was a teammate's module and isn't included here.

```
weather_harvester/
├── roberta_analyst/      # Reddit realtime (cron HH:00) + historical backfill CLI
│   ├── fetch.py                    #   realtime entrypoint  ->  fetch.main (Fission)
│   ├── fetch_historical.py         #   offline CLI, --city melbourne|sydney|brisbane
│   ├── bom_align.py                #   realtime BOM alignment (~72h window)
│   ├── bom_historical.py           #   monthly DWO CSV alignment + CityProfile config
│   ├── backfill_weather_condition.py  # one-off repair for weather.condition on old docs
│   ├── sentiment_client.py
│   ├── schema_v4.json
│   ├── requirements.txt
│   ├── build.sh
│   └── specs/            # fission spec dir for Reddit
├── mastodon/             # Mastodon (cron HH:40)
│   ├── fetch_mastodon.py #   entrypoint  ->  fetch_mastodon.main
│   ├── fetch_historical_mastodon.py
│   ├── bom_align.py
│   ├── sentiment_client.py
│   ├── schema_v4.json
│   ├── requirements.txt
│   ├── build.sh
│   └── specs/
└── weather_data_serialization/  # ES prune: delete bad weather.condition rows from melbourne_sentiment_cleaned
    ├── migrate_clean.py             #   entrypoint  ->  migrate_clean.main (Fission cron)
    ├── migrate_enrich_to_cleaned.py #   one-off: BOM-enrich + normalize into cleaned index
    ├── schema_v4.json
    ├── requirements.txt
    ├── build.sh
    └── specs/
```

Both harvesters write the same v4 document shape so downstream consumers (this repo's
FastAPI backend) see them as a single dataset.

### Supported cities (historical backfill)

`fetch_historical.py` supports `--city melbourne|sydney|brisbane` (default `melbourne`,
or set env `BOM_CITY`), which derives the subreddit, BOM station code, timezone, and
`location` document field from `bom_historical.CITY_PROFILES`. Any of those can still be
overridden individually (`--subreddit`, `--station-code`, `--location`) for a one-off
city outside the three built-in profiles. This replaced what used to be separate
`fetch_historical_Sydney.py` / `fetch_historical_Brisbane.py` copies of the same script.

## Index schema

The unified `melbourne_sentiment_v4` schema is in each platform folder's
`schema_v4.json` (single source of truth, kept in sync). It enforces:

- `dynamic: strict` so unknown fields are rejected at ingest time
- `number_of_shards: 3, number_of_replicas: 1` (no SPOF on the index)
- Sentiment as a single `compound` float plus 3-class probabilities
- Weather sub-object derived from BOM Melbourne (`temp`, `condition`,
  `rainfall`, `bom_observed_at`).

Create / update the index once per cluster:

```bash
INDEX=melbourne_sentiment_v4
curl -k -u elastic:elastic -H 'Content-Type: application/json' \
  -XPUT "https://localhost:9200/${INDEX}" \
  --data-binary @roberta_analyst/schema_v4.json
```

If the index already exists, only the mappings part can be hot-updated:

```bash
python -c "import json,sys; m=json.load(open('roberta_analyst/schema_v4.json')); print(json.dumps({'properties': m['mappings']['properties']}))" \
  | curl -k -u elastic:elastic -H 'Content-Type: application/json' \
      -XPUT "https://localhost:9200/${INDEX}/_mapping" --data-binary @-
```

## Fission deploy workflow

The Fission Python environment is shared across platforms; it lives only in
`roberta_analyst/specs/env-python.yaml`. **Apply Reddit first** so that the
`python` env exists, then the other platforms can attach to it.

```bash
# 1) shared env + reddit
cd roberta_analyst
python -m zipfile -c specs/fetch-src-pack.zip *.py schema_v4.json requirements.txt build.sh
python -m zipfile -l specs/fetch-src-pack.zip

# 2) mastodon
cd ../mastodon
python -m zipfile -c specs/mastodon-src-pack.zip *.py schema_v4.json requirements.txt build.sh
fission spec apply --specdir specs/

# 4) optional: periodic prune of cleaned index (after shared python env exists)
#    Create ES credentials in the Fission executor namespace first, e.g. copy and edit
#    ``weather_data_serialization/specs/es-secret.example.yaml`` then:
#    ``kubectl apply -f specs/es-secret.example.yaml -n <fission-function-namespace>``
cd ../weather_data_serialization
python -m zipfile -c specs/weather-clean-src-pack.zip migrate_clean.py schema_v4.json requirements.txt build.sh
fission spec apply --specdir specs/
```

Each platform now has its own `Function` + `TimeTrigger`:

| Platform            | Function name              | Cron                          |
| ------------------- | -------------------------- | ----------------------------- |
| Reddit              | `reddit-harvester-fn`      | `0  * * * *`                  |
| Mastodon            | `mastodon-harvester-fn`    | `40 * * * *`                  |
| Cleaned index prune | `weather-clean-migrate-fn` | `0 2 */2 * *` (~every 2 days) |

Triggers are staggered so the shared `sentiment-service` (HPA min=2 max=6)
isn't hit by all three at once.

The function strategy was changed from `poolmgr` (which previously had
`MaxScale: 0`, effectively no scaling) to `newdeploy` with
`MinScale: 1, MaxScale: 3, TargetCPUPercent: 80`. This keeps one warm pod
ready per platform and lets Fission scale up to 3 if a single invocation
can't keep up.

## Test a function manually

```bash
fission fn test --name reddit-harvester-fn
fission fn test --name mastodon-harvester-fn
fission fn test --name weather-clean-migrate-fn --timeout 60m
```

A successful run returns JSON with `status`, `scanned`, `deleted`, and candidate counts (see `migrate_clean.run_cleanup`).
