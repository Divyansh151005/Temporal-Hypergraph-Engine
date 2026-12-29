"""Shared Phase 3 embedder factory.

Honor ``EMBEDDING_MODEL`` when it is set. Otherwise keep hashing-256. Never
switch to paid embeddings just because ``OPENAI_API_KEY`` is present.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
from hypergraph_client import HashingEmbedder

log = logging.getLogger(__name__)
_LOGGED = False
_CACHED: SharedEmbedder | None = None
_CACHED_KEY: tuple[str, int] | None = None
_MINILM_NAMES = {
    "all-minilm-l6-v2",
    "sentence-transformers/all-minilm-l6-v2",
}


class SharedEmbedder:
    def __init__(self, *, dim: int, name: str, impl: Any) -> None:
        self.dim = dim
        self.name = name
        self._impl = impl
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        key = text or " "
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        vector = np.asarray(self._impl.embed(text), dtype=np.float32)
        self._cache[key] = vector
        return vector


class _MiniLMEmbedder:
    def __init__(self, model: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "sentence-transformers is not installed in this .venv; "
                "pip install 'sentence-transformers>=3.0,<3.5'"
            ) from error
        load_name = model if "/" in model else f"sentence-transformers/{model}"
        self._model = SentenceTransformer(load_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = "all-MiniLM-L6-v2"

    def embed(self, text: str) -> np.ndarray:
        vector = self._model.encode(
            text or " ",
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32)


class _OpenAIEmbedder:
    def __init__(self, model: str, dim: int) -> None:
        from openai import OpenAI

        key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(f"EMBEDDING_MODEL={model} requires OPENAI_API_KEY or LLM_API_KEY")
        self.model = model
        self.dim = dim
        self._client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None)

    def embed(self, text: str) -> np.ndarray:
        response = self._client.embeddings.create(model=self.model, input=text or " ")
        vector = np.asarray(response.data[0].embedding, dtype=np.float32)
        if vector.shape[0] != self.dim:
            self.dim = int(vector.shape[0])
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector


def shared_embedder(embedding_dim: int = 256) -> SharedEmbedder:
    """Return the process embedder and log which one ran, once."""
    global _LOGGED, _CACHED, _CACHED_KEY
    model = (os.getenv("EMBEDDING_MODEL") or "").strip()
    key = (model, embedding_dim)
    if _CACHED is not None and _CACHED_KEY == key:
        return _CACHED
    if not model or model in {"hashing", "hashing-256"}:
        embedder = SharedEmbedder(dim=embedding_dim, name="hashing-256", impl=HashingEmbedder(embedding_dim))
    elif model.lower() in _MINILM_NAMES:
        impl = _MiniLMEmbedder(model)
        embedder = SharedEmbedder(dim=impl.dim, name=impl.name, impl=impl)
    else:
        impl = _OpenAIEmbedder(model, embedding_dim)
        probe = impl.embed("embedder-probe")
        embedder = SharedEmbedder(dim=int(probe.shape[0]), name=model, impl=impl)
    if not _LOGGED:
        log.info("phase3 embedder=%s dim=%s", embedder.name, embedder.dim)
        _LOGGED = True
    _CACHED = embedder
    _CACHED_KEY = key
    return embedder
