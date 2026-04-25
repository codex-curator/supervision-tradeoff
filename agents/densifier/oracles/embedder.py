"""Local MiniLM embedder for consensus cosine scoring.

sentence-transformers/all-MiniLM-L6-v2 — 384-dim, CPU-fast, zero API cost.
First call downloads ~90 MB model weights to ~/.cache/huggingface.
"""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


class MiniLMEmbedder:
    """Conforms to dual_oracle.Embedder protocol."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model: Any = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer  # type: ignore
        self._model = SentenceTransformer(self._model_name)
        log.info("minilm embedder ready: %s", self._model_name)
        return self._model

    def embed(self, text: str) -> list[float]:
        model = self._ensure_model()
        vec = model.encode(text or "", convert_to_numpy=True, normalize_embeddings=True)
        return vec.tolist()
