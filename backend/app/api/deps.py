"""FastAPI dependencies. Tests replace these through `app.dependency_overrides`."""

import logging
from collections.abc import Callable, Iterator

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.database.session import get_session_factory
from app.llm import LLMClient, LLMError, build_llm_client
from app.mcp.client import MCPToolClient
from app.rag.embeddings import Embedder, get_embedder
from app.services.agent_service import AgentService
from app.services.documents import DocumentService

logger = logging.getLogger(__name__)


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_db() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def get_embedder_dep() -> Embedder:
    return get_embedder()


def get_llm_dep(request: Request, settings: Settings = Depends(get_settings_dep)) -> LLMClient:
    """Built lazily so the app starts (and serves documents) even when no LLM key is configured yet."""
    if getattr(request.app.state, "llm", None) is None:
        try:
            request.app.state.llm = build_llm_client(settings)
        except LLMError as exc:
            raise ServiceUnavailableError(exc.message, code=exc.code) from None
    return request.app.state.llm


def get_tool_client_dep(settings: Settings = Depends(get_settings_dep)) -> MCPToolClient:
    return MCPToolClient(settings)


def get_document_service(db: Session = Depends(get_db), settings: Settings = Depends(get_settings_dep)) -> DocumentService:
    return DocumentService(db, settings)


def get_agent_factory(
    request: Request,
    db: Session = Depends(get_db),
    tool_client: MCPToolClient = Depends(get_tool_client_dep),
    settings: Settings = Depends(get_settings_dep),
) -> Callable[[], AgentService]:
    """Returns a builder instead of an AgentService so request-body validation (422) is reported before
    service availability (503), e.g. an unconfigured LLM."""

    def build() -> AgentService:
        return AgentService(db, get_llm_dep(request, settings), tool_client, settings, graph=request.app.state.agent_graph)

    return build
