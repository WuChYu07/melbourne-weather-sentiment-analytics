"""
ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
Tiny HTTP client for the cluster-side sentiment service.

Usage:
    from sentiment_client import SentimentClient
    client = SentimentClient()  # uses SENTIMENT_SERVICE_URL env var
    score, label, probs = client.score("text")
    results = client.score_batch(["a", "b"])

Configuration via env vars:
- SENTIMENT_SERVICE_URL   default http://sentiment-service.default.svc.cluster.local
- SENTIMENT_SERVICE_TOKEN optional X-API-Key
- SENTIMENT_TIMEOUT       default 30 (seconds)
"""

from __future__ import annotations

import os
from typing import Iterable, Tuple

import requests


class SentimentClient:
    def __init__(self, base_url: str | None = None, token: str | None = None, timeout: float | None = None):
        self.base_url = (
            base_url
            or os.environ.get(
                "SENTIMENT_SERVICE_URL",
                "http://sentiment-service.default.svc.cluster.local",
            )
        ).rstrip("/")
        self.token = token if token is not None else os.environ.get("SENTIMENT_SERVICE_TOKEN", "")
        self.timeout = float(timeout if timeout is not None else os.environ.get("SENTIMENT_TIMEOUT", "30"))

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.token:
            h["X-API-Key"] = self.token
        return h

    def health(self) -> dict:
        r = requests.get(f"{self.base_url}/health", headers=self._headers(), timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def score(self, text: str) -> Tuple[float, str, dict]:
        r = requests.post(
            f"{self.base_url}/score",
            json={"text": text or ""},
            headers=self._headers(),
            timeout=self.timeout,
        )
        r.raise_for_status()
        data = r.json()
        return float(data["score"]), str(data["label"]), dict(data["probs"])

    def score_batch(self, texts: Iterable[str]) -> list[dict]:
        payload = {"texts": [t or "" for t in texts]}
        r = requests.post(
            f"{self.base_url}/score/batch",
            json=payload,
            headers=self._headers(),
            timeout=self.timeout,
        )
        r.raise_for_status()
        data = r.json()
        return list(data.get("results", []))

    @property
    def model_name(self) -> str:
        try:
            return self.health().get("model", "unknown")
        except Exception:
            return "unknown"
