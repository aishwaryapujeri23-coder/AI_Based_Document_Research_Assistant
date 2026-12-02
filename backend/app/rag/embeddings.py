"""Embedding providers behind a small interface so models can be swapped via configuration."""

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from app.core.config import Settings, get_settings


class Embedder(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Production embedder. The model is loaded lazily on first use."""

    def __init__(self, model_name: str, dimension: int, batch_size: int = 32) -> None:
        self.name = model_name
        self.dimension = dimension
        self._batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

            self._model = SentenceTransformer(self.name)
            actual = self._model.get_sentence_embedding_dimension()
            if actual != self.dimension:
                raise ValueError(
                    f"EMBEDDING_DIM={self.dimension} but model '{self.name}' produces {actual}-d vectors."
                )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._load().encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with".split()
)


class HashingEmbedder:
    """TEST-ONLY deterministic embedder (signed feature hashing of word unigrams + bigrams).

    It measures lexical overlap, not meaning. It exists so retrieval mechanics (pgvector queries,
    ranking, filters, page tracking) can be tested without downloading a neural model. It is
    rejected when APP_ENV=production.
    """

    name = "hashing-test-only"

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _vector(self, text: str) -> list[float]:
        tokens = [t.rstrip("s") if len(t) > 3 else t for t in _TOKEN.findall(text.lower())]
        tokens = [t for t in tokens if t not in _STOPWORDS]
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        vec = [0.0] * self.dimension
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dimension
            vec[slot] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hashing":
        return HashingEmbedder(settings.embedding_dim)
    return SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_dim)


@lru_cache
def get_embedder() -> Embedder:
    return build_embedder(get_settings())
