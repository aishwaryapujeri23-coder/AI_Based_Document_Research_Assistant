"""Application settings, loaded from environment variables (and an optional .env file)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore"
    )

    # Application
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    # Database
    database_url: str = "postgresql+psycopg2://research:change-me@localhost:5432/research"

    # Embeddings
    embedding_provider: Literal["sentence_transformers", "hashing"] = "sentence_transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # Ingestion
    max_upload_mb: int = 25
    max_pdf_pages: int = 600
    upload_dir: Path = Path("./uploads")
    chunk_target_words: int = 200
    chunk_max_words: int = 300
    chunk_overlap_words: int = 40
    chunk_min_words: int = 25

    # API
    app_version: str = "0.1.0"
    rate_limit_query_per_minute: int = 20
    rate_limit_upload_per_minute: int = 10
    trust_proxy_headers: bool = False  # honour X-Forwarded-For (only behind a proxy you control)
    warmup_embedder: bool = True  # load the embedding model at startup instead of on the first upload/query

    # MCP
    mcp_transport: Literal["stdio", "streamable-http"] = "streamable-http"  # how the backend reaches the server
    mcp_server_url: str = "http://localhost:8001/mcp"  # used by the client for streamable-http
    mcp_server_host: str = "127.0.0.1"  # bind address of the server process
    mcp_server_port: int = 8001
    mcp_allowed_hosts: str = "localhost:*,127.0.0.1:*,mcp-server:*"  # DNS-rebinding allow-list
    mcp_call_timeout_seconds: float = 30.0

    # Agent
    agent_max_steps: int = 4  # max retrieval tool calls per question
    agent_top_k: int = 6  # default passages per search
    agent_top_k_max: int = 12
    agent_max_evidence: int = 8  # passages given to the answer prompt
    evidence_min_score: float = 0.20  # cosine similarity below this is treated as irrelevant; tune with the eval harness
    max_query_chars: int = 2000

    # LLM (provider-pluggable; Groq first)
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.0
    llm_json_mode: bool = False  # send response_format=json_object (enable only if your model supports it)
    llm_provider: str = "groq"
    groq_api_key: SecretStr | None = None
    groq_model: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"

    @property
    def docs_enabled(self) -> bool:
        return self.app_env != "production"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def mcp_allowed_host_list(self) -> list[str]:
        return [h.strip() for h in self.mcp_allowed_hosts.split(",") if h.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @model_validator(mode="after")
    def _guard_test_only_embedder(self) -> "Settings":
        if self.embedding_provider == "hashing" and self.app_env == "production":
            raise ValueError("EMBEDDING_PROVIDER=hashing is test-only and not allowed in production")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
