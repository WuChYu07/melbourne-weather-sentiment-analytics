"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

RoBERTa sentiment: empty input path avoids loading torch (no model download)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SVC = ROOT / "backend" / "sentiment_service"
sys.path.insert(0, str(_SVC))

import sentiment_roberta  # noqa: E402


def test_roberta_sentiment_empty_string_no_model_load():
    s = sentiment_roberta.RobertaSentiment()
    score, label, probs = s.score("   ")
    assert label == "neutral"
    assert score == 0.0
    assert probs["neutral"] == 1.0
    assert s._model is None


def test_is_ready_false_before_load():
    s = sentiment_roberta.RobertaSentiment()
    assert s.is_ready() is False


def test_is_ready_true_after_fake_load():
    s = sentiment_roberta.RobertaSentiment()
    s._model = object()  # simulate a loaded model without touching torch/transformers
    assert s.is_ready() is True
