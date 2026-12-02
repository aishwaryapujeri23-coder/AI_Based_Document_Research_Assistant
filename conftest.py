"""Repo-level fixtures shared by mcp_server/tests and tests/. Reuses the backend's real-Postgres fixtures."""

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

import app.models  # noqa: F401
from app.core.config import Settings
from app.database.base import Base
from app.rag.embeddings import HashingEmbedder
from app.services.ingestion import IngestionService
from mcp_server.context import ToolContext
from tests.conftest import (  # noqa: F401  (re-exported fixtures)
    TEST_DATABASE_URL,
    db,
    embedder,
    engine,
    ingested_sample,
    ingestion,
    make_app,
    sample_pdf,
    settings,
)
from tests.pdf_factory import make_pdf

REPO_ROOT = Path(__file__).resolve().parent


@pytest.fixture
def ctx(db, settings, embedder) -> ToolContext:
    """In-process tool context. Each tool call gets its own session on the test's connection (so it sees
    the test's data and is rolled back with it), exactly like production gives each call its own session."""
    return ToolContext(settings, embedder, lambda: Session(bind=db.get_bind(), join_transaction_mode="create_savepoint"))


@pytest.fixture
def tool_client(ctx):
    """Real MCP server logic + the real client wrapper, connected in memory (no subprocess)."""
    from mcp_server.inmemory import InMemoryToolClient
    return InMemoryToolClient(ctx)


# --- A real, committed database for protocol-level tests (server runs in a separate process) -------

@pytest.fixture(scope="session")
def committed_database_url(tmp_path_factory) -> Iterator[str]:
    base = make_url(TEST_DATABASE_URL)
    name = f"{base.database}_mcp"
    admin = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    url = base.set(database=name)
    engine_ = create_engine(url)
    with engine_.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine_)

    upload_dir = tmp_path_factory.mktemp("mcp_uploads")
    cfg = Settings(app_env="test", embedding_provider="hashing", upload_dir=upload_dir,
                   database_url=url.render_as_string(hide_password=False))
    with Session(engine_) as session:
        IngestionService(session, HashingEmbedder(cfg.embedding_dim), cfg).ingest("ACME Annual Report 2025.pdf", make_pdf())
    engine_.dispose()

    yield url.render_as_string(hide_password=False)

    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


def server_env(database_url: str) -> dict[str, str]:
    return {**os.environ, "DATABASE_URL": database_url, "EMBEDDING_PROVIDER": "hashing", "APP_ENV": "test",
            "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "backend"), str(REPO_ROOT)])}


@pytest.fixture
def stdio_settings(committed_database_url, monkeypatch) -> Settings:
    for key, value in server_env(committed_database_url).items():
        monkeypatch.setenv(key, value)  # the client forwards an allow-listed subset to the subprocess
    return Settings(app_env="test", embedding_provider="hashing", mcp_transport="stdio",
                    database_url=committed_database_url, mcp_call_timeout_seconds=20)


@pytest.fixture
def http_server(committed_database_url) -> Iterator[str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "mcp_server.server", "--transport", "streamable-http", "--host", "127.0.0.1", "--port", str(port)],
        env=server_env(committed_database_url), cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError(f"MCP server exited early: {proc.stderr.read().decode()[-800:]}")
            time.sleep(0.2)
    else:
        proc.kill()
        raise RuntimeError("MCP HTTP server did not start in time")
    yield f"http://127.0.0.1:{port}"
    proc.terminate()
    proc.wait(timeout=10)
