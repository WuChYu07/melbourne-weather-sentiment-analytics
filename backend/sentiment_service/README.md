# Sentiment Service (Cluster-side, shared by all harvesters)

A small HTTP service that runs the `cardiffnlp/twitter-roberta-base-sentiment-latest`
model. Each harvester (Reddit, Mastodon) calls it via HTTP, so:

- The model runs only in this service (2–6 pods), not inside every harvester function.
- Every harvester team uses the **same** scoring contract.
- Switching to a different model later only changes one Deployment.

## API

| Method | Path             | Body                                     | Response                                                          |
|--------|------------------|------------------------------------------|--------------------------------------------------------------------|
| GET    | `/health`        | -                                        | `{ "status": "ok", "model": "..." }`                              |
| POST   | `/score`         | `{ "text": "..." }`                      | `{ "score": float, "label": str, "probs": {...}, "model": "..." }` |
| POST   | `/score/batch`   | `{ "texts": ["...", "..."] }`            | `{ "model": "...", "results": [{ "score", "label", "probs" }] }`   |

`label` is one of `negative` / `neutral` / `positive`. `score = P(positive) - P(negative)` in `[-1, 1]`.

Optional auth: set `SENTIMENT_SERVICE_TOKEN` env var; clients must send header `X-API-Key`.

## Deploy

Run these from `backend/`.

1. Build & push image to a registry the cluster can pull from:

   ```bash
   docker build -t <registry>/sentiment-service:v1 sentiment_service
   docker push <registry>/sentiment-service:v1
   ```

2. Edit `k8s/deployment.yaml` and replace `REPLACE_WITH_REGISTRY/sentiment-service:v1`.

3. Apply:

   ```bash
   kubectl apply -f sentiment_service/k8s/deployment.yaml
   kubectl apply -f sentiment_service/k8s/service.yaml
   kubectl apply -f sentiment_service/k8s/hpa.yaml   # 2 to 6 pods by CPU (needs metrics-server)
   kubectl apply -f sentiment_service/k8s/pdb.yaml   # keep a pod up during node maintenance
   # optional auth:
   # kubectl apply -f sentiment_service/k8s/secret.example.yaml
   ```

4. Verify:

   ```bash
   kubectl get pods -l app=sentiment-service
   kubectl logs deploy/sentiment-service
   kubectl port-forward svc/sentiment-service 8080:80
   curl http://localhost:8080/health
   curl -X POST http://localhost:8080/score \
        -H 'Content-Type: application/json' \
        -d '{"text":"Melbourne weather is amazing today!"}'
   ```

## Service URL inside the cluster

If you deploy to namespace `default`:

```
http://sentiment-service.default.svc.cluster.local
```

Other namespaces: `http://sentiment-service.<namespace>.svc.cluster.local`.

## Use from a Fission function

Set env var on the function:

```
SENTIMENT_SERVICE_URL=http://sentiment-service.default.svc.cluster.local
# optional
SENTIMENT_SERVICE_TOKEN=...
```

Then in code:

```python
from sentiment_client import SentimentClient
client = SentimentClient()
score, label, probs = client.score(text)
```

## Notes

- Image size is ~1.5–2 GB (torch + transformers + model weights).
- Model is pre-downloaded at build time so first request is fast.
- Deployment requests 1 GiB / limits 3 GiB memory; tune as needed.
- One pod is fast enough for the hourly batches (~100 posts per platform); two are
  kept so that scoring survives a pod restart, and the HPA adds more under load.
- `/score/batch` saves HTTP round trips; inside the service the texts are still
  scored one by one.
