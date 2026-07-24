"""
COMP90024 Team 5 — sentiment microservice (member names & student IDs: team report).

FastAPI HTTP API for RoBERTa sentiment scoring.
"""

from __future__ import annotations

import logging
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from sentiment_roberta import RobertaSentiment

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("sentiment-service")

app = FastAPI(title="CCC Sentiment Service")
sentiment = RobertaSentiment()
_API_TOKEN = os.environ.get("SENTIMENT_SERVICE_TOKEN", "")


class ScoreRequest(BaseModel):
    text: str = ""


class BatchScoreRequest(BaseModel):
    texts: list[str]


def _check_auth(x_api_key: str = Header(default="")) -> None:
    if not _API_TOKEN:
        return
    if x_api_key != _API_TOKEN:
        raise HTTPException(status_code=401, detail="unauthorized")


@app.get("/health")
def health():
    return {"status": "ok", "model": sentiment.model_name}


@app.post("/score")
def score_one(payload: ScoreRequest, _: None = Depends(_check_auth)):
    score, label, probs = sentiment.score(payload.text)
    return {
        "model": sentiment.model_name,
        "score": score,
        "label": label,
        "probs": probs,
    }


@app.post("/score/batch")
def score_batch(payload: BatchScoreRequest, _: None = Depends(_check_auth)):
    texts = payload.texts
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise HTTPException(status_code=400, detail="texts must be list[str]")
    if len(texts) > int(os.environ.get("SENTIMENT_MAX_BATCH", "256")):
        raise HTTPException(status_code=413, detail="batch too large")

    results = []
    for text in texts:
        score, label, probs = sentiment.score(text)
        results.append({"score": score, "label": label, "probs": probs})
    return {"model": sentiment.model_name, "results": results}


if __name__ == "__main__":
    import uvicorn

    sentiment.warmup()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
