"""Shared dependencies handed to every MCP tool (database sessions, embedder, settings)."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.session import get_session_factory
from app.rag.embeddings import Embedder, get_embedder


@dataclass
class ToolContext:
    settings: Settings
    embedder: Embedder
    session_factory: Callable[[], Session]

    @contextmanager
    def session(self) -> Iterator[Session]:
        """A session whose transaction is READ ONLY: even a bug (or injected SQL) cannot write."""
        session = self.session_factory()
        try:
            session.execute(text("SET LOCAL transaction_read_only = on"))
            yield session
        finally:
            session.rollback()
            session.close()


def build_default_context() -> ToolContext:
    return ToolContext(get_settings(), get_embedder(), get_session_factory())
