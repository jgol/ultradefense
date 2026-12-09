from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


class Embedder:
    """fastembed (ONNX) sentence embeddings; small, CPU-only, no torch."""

    def __init__(self, model_name: str, cache_dir: Path):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(n, 1e-9)

    def embed_docs(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vecs = np.stack([np.asarray(v, dtype=np.float32) for v in self.model.embed(texts, batch_size=batch_size)])
        return self._norm(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        vec = next(iter(self.model.query_embed(text)))
        return self._norm(np.asarray(vec, dtype=np.float32))
