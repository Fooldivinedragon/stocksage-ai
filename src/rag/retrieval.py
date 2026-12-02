"""Semantic retrieval over the FAISS index, with company filtering and a recency option."""

import json
import re
from datetime import date

import numpy as np

from src.data.preprocess import detect_companies
from src.rag.ingestion import INDEX_DIR
from src.utils.helpers import load_config

RECENT_WORDS = re.compile(r"\b(latest|recent|recently|this (week|month|quarter)|today|now|current)\b", re.I)


class Retriever:
    def __init__(self, embedder=None):
        import faiss

        from src.nlp.embeddings import Embedder

        if not (INDEX_DIR / "faiss.index").exists():
            raise FileNotFoundError("No search index yet. Run the pipeline (index step) first.")
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.docs = json.loads((INDEX_DIR / "docs.json").read_text(encoding="utf-8"))
        self.embedder = embedder or Embedder()
        self.companies = load_config()["companies"]

    def search(self, query: str, k: int = 8, company_ids: list[str] | None = None) -> list[dict]:
        """Top-k documents. If the question names companies, only their documents are used.
        Questions with 'latest/recent' get a small boost for newer headlines."""
        company_ids = company_ids or detect_companies(query, self.companies)
        q = self.embedder.encode([query]).astype(np.float32)
        scores, ids = self.index.search(q, min(len(self.docs), 400))
        recent = bool(RECENT_WORDS.search(query))
        today = date.today()
        hits = []
        for s, i in zip(scores[0], ids[0]):
            d = self.docs[i]
            if company_ids and d["company_id"] not in company_ids:
                continue
            score = float(s)
            if recent and d["date"]:
                # 'latest/now' questions: up to +0.15 for news from the last weeks, fading over ~6 months
                age = (today - date.fromisoformat(d["date"])).days
                score += 0.15 * max(0.0, 1 - age / 180)
            hits.append({**d, "score": score})
        hits.sort(key=lambda h: -h["score"])
        return hits[:k]
