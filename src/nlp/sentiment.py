"""Financial sentiment with FinBERT (ProsusAI/finbert).

Stores all three probabilities, not just the label. Note: sentiment describes the tone of
the news, not where the stock price will go.
"""

import torch
from transformers import pipeline

from src.utils.helpers import load_config

LABELS = ("positive", "negative", "neutral")


class FinBertSentiment:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or load_config()["models"]["sentiment"]
        device = 0 if torch.cuda.is_available() else -1
        self._clf = pipeline("text-classification", model=self.model_name, top_k=None,
                             truncation=True, device=device)

    def predict(self, texts: list[str], batch_size: int = 32) -> list[dict]:
        """Returns [{'positive': p, 'negative': p, 'neutral': p, 'label': best}, ...]."""
        if not texts:
            return []
        results = []
        for scores in self._clf(list(texts), batch_size=batch_size):
            probs = {s["label"].lower(): float(s["score"]) for s in scores}
            probs = {k: probs.get(k, 0.0) for k in LABELS}
            results.append({**probs, "label": max(probs, key=probs.get)})
        return results
