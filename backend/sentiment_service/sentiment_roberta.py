"""
ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
RoBERTa scoring.

Same RobertaSentiment as in Test_Fetch but copied here so the service has no
cross-package import. Update both if you change the API.
"""

from __future__ import annotations

import os
import threading
from typing import Tuple


_DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
_NEUTRAL_RESULT = (0.0, "neutral", {"negative": 0.0, "neutral": 1.0, "positive": 0.0})


class RobertaSentiment:
    def __init__(self, model_name: str | None = None, max_tokens: int | None = None):
        self.model_name = model_name or os.environ.get("SENTIMENT_MODEL_NAME", _DEFAULT_MODEL)
        self.max_tokens = int(max_tokens or os.environ.get("SENTIMENT_MAX_TOKENS", "512"))
        self._tokenizer = None
        self._model = None
        self._softmax = None
        self._torch_no_grad = None
        self._label_for_idx: list[str] = []
        self._load_lock = threading.Lock()

    def is_ready(self) -> bool:
        """True once the model is actually loaded in memory (not just constructed)."""
        return self._model is not None

    def warmup(self) -> None:
        self._ensure_loaded()
        self.score("warmup")

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        # FastAPI runs sync routes in a thread pool; without this lock, concurrent
        # first requests could each see `_model is None` and race to load/assign the
        # model/tokenizer attributes at the same time.
        with self._load_lock:
            if self._model is not None:
                return
            import torch
            from torch.nn import functional as F
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            model.eval()

            id2label = model.config.id2label
            label_for_idx: list[str] = []
            for i in sorted(id2label):
                label = str(id2label[i]).lower()
                if label.startswith("neg"):
                    label_for_idx.append("negative")
                elif label.startswith("pos"):
                    label_for_idx.append("positive")
                else:
                    label_for_idx.append("neutral")

            # Assign fully-built state last, so a concurrent reader that skipped the
            # lock (the `if self._model is not None: return` fast path above) never
            # observes a partially-initialized instance.
            self._softmax = F.softmax
            self._torch_no_grad = torch.no_grad
            self._label_for_idx = label_for_idx
            self._tokenizer = tokenizer
            self._model = model

    def score(self, text: str) -> Tuple[float, str, dict]:
        if not text or not text.strip():
            return _NEUTRAL_RESULT
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        assert self._softmax is not None and self._torch_no_grad is not None

        enc = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_tokens,
        )
        with self._torch_no_grad():
            logits = self._model(**enc).logits[0]
            probs = self._softmax(logits, dim=-1).tolist()

        probs_dict = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
        for i, p in enumerate(probs):
            label = self._label_for_idx[i] if i < len(self._label_for_idx) else "neutral"
            probs_dict[label] = probs_dict.get(label, 0.0) + float(p)

        compound = probs_dict["positive"] - probs_dict["negative"]
        top_label = max(probs_dict.items(), key=lambda kv: kv[1])[0]
        return float(compound), top_label, probs_dict
