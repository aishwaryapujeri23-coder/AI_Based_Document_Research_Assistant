import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

import app.models  # noqa: F401
from app.core.config import Settings
from app.database.base import Base
from app.rag.embeddings import HashingEmbedder
from app.services.ingestion import IngestionService
from tests.pdf_factory import make_pdf

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg2://app:app_dev_pw@localhost:5432/research_test"
)


@pytest.fixture(scope="session")
def engine():
    engine = create_engine(TEST_DATABASE_URL)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db(engine) -> Iterator[Session]:
    """A session bound to a transaction that is rolled back after each test.

    service code may call commit()/rollback(); with savepoints those only affect the test's scope.
    """
    connection = engine.connect()
    outer = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    outer.rollback()
    connection.close()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="test",
        database_url=TEST_DATABASE_URL,
        embedding_provider="hashing",
        upload_dir=tmp_path / "uploads",
        max_upload_mb=1,
    )


@pytest.fixture
def embedder(settings: Settings) -> HashingEmbedder:
    return HashingEmbedder(settings.embedding_dim)


@pytest.fixture
def ingestion(db, embedder, settings) -> IngestionService:
    return IngestionService(db, embedder, settings)


@pytest.fixture
def sample_pdf() -> bytes:
    return make_pdf()


@pytest.fixture
def ingested_sample(ingestion, sample_pdf):
    return ingestion.ingest("ACME Annual Report 2025.pdf", sample_pdf)


# ---- API fixtures -------------------------------------------------------------------------------------------

import httpx  # noqa: E402

from app.api import deps  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest.fixture
def make_app(settings, db, embedder):
    """Factory for a real FastAPI app wired to the rolled-back test session and the test embedder."""

    def factory(**overrides):
        app = create_app(settings.model_copy(update={"warmup_embedder": False, "log_level": "WARNING", **overrides}))
        app.dependency_overrides[deps.get_db] = lambda: db
        app.dependency_overrides[deps.get_embedder_dep] = lambda: embedder
        return app

    return factory


@pytest.fixture
def app(make_app):
    return make_app()


def make_client(app, **kwargs) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, **kwargs), base_url="http://test")


@pytest.fixture
async def client(app):
    async with make_client(app) as c:
        yield c
