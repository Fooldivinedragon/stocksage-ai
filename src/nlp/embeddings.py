"""Sentence embeddings (all-MiniLM-L6-v2) for similarity, deduplication and later RAG/clustering."""

import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils.helpers import load_config


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or load_config()["models"]["embeddings"]
        self.model = SentenceTransformer(self.model_name)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Normalised vectors, so a dot product equals cosine similarity."""
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
