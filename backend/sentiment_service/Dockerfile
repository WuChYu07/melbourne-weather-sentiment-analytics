FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TRANSFORMERS_CACHE=/opt/hf-cache \
    HF_HOME=/opt/hf-cache \
    SENTIMENT_MODEL_NAME=cardiffnlp/twitter-roberta-base-sentiment-latest \
    PORT=8080

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY sentiment_roberta.py /app/
COPY app.py /app/

# Pre-download the model so cold start is fast.
RUN python - <<'PY'
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
name = os.environ["SENTIMENT_MODEL_NAME"]
AutoTokenizer.from_pretrained(name)
AutoModelForSequenceClassification.from_pretrained(name)
PY

EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
