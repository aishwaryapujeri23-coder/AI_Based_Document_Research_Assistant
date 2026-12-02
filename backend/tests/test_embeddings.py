import math

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.rag.embeddings import HashingEmbedder, SentenceTransformerEmbedder, build_embedder


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class TestHashingEmbedder:
    def test_dimension_and_unit_norm(self):
        vec = HashingEmbedder(384).embed_query("supply chain risk")
        assert len(vec) == 384
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-6)

    def test_deterministic_across_instances(self):
        assert HashingEmbedder(64).embed_query("revenue growth") == HashingEmbedder(64).embed_query("revenue growth")

    def test_related_text_scores_higher_than_unrelated(self):
        e = HashingEmbedder(384)
        q = e.embed_query("what are the supply chain risks")
        related = e.embed_documents(["Supply chain disruption is the most significant risk."])[0]
        unrelated = e.embed_documents(["The cafeteria serves lunch at noon on weekdays."])[0]
        assert cosine(q, related) > cosine(q, unrelated) + 0.2

    def test_empty_text_does_not_crash(self):
        assert len(HashingEmbedder(32).embed_query("")) == 32

    def test_batch_matches_single(self):
        e = HashingEmbedder(64)
        assert e.embed_documents(["a b c", "d e f"])[1] == e.embed_query("d e f")


class TestFactoryAndGuards:
    def test_factory_builds_hashing_embedder(self):
        s = Settings(embedding_provider="hashing", embedding_dim=128)
        assert isinstance(build_embedder(s), HashingEmbedder) and build_embedder(s).dimension == 128

    def test_factory_builds_sentence_transformer_lazily(self):
        e = build_embedder(Settings(embedding_provider="sentence_transformers"))
        assert isinstance(e, SentenceTransformerEmbedder) and e._model is None  # nothing downloaded yet

    def test_hashing_embedder_is_rejected_in_production(self):
        with pytest.raises(ValidationError, match="test-only"):
            Settings(app_env="production", embedding_provider="hashing")


def test_sentence_transformer_end_to_end_if_model_available():
    """Runs only where sentence-transformers AND the model weights are available (not in the sandbox)."""
    pytest.importorskip("sentence_transformers")
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2", 384)
    try:
        vec = embedder.embed_query("revenue growth")
    except Exception as exc:  # no network / model not cached
        pytest.skip(f"model unavailable: {type(exc).__name__}")
    assert len(vec) == 384
