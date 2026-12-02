"""Builds the configured LLM client. Adding a provider = one entry in _PROVIDERS."""

from collections.abc import Callable

from app.core.config import Settings
from app.llm.base import LLMClient, LLMError
from app.llm.openai_compatible import OpenAICompatibleClient


def _groq(settings: Settings) -> LLMClient:
    if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value().strip():
        raise LLMError("not_configured", "GROQ_API_KEY is not set. Add your Groq API key to .env.")
    if not settings.groq_model.strip():
        raise LLMError("not_configured", "GROQ_MODEL is not set. Set it to a model id from the Groq console.")
    return OpenAICompatibleClient(
        provider="groq",
        base_url=settings.groq_base_url,
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        send_json_mode=settings.llm_json_mode,
    )


_PROVIDERS: dict[str, Callable[[Settings], LLMClient]] = {"groq": _groq}


def build_llm_client(settings: Settings) -> LLMClient:
    try:
        return _PROVIDERS[settings.llm_provider.lower()](settings)
    except KeyError:
        raise LLMError(
            "not_configured", f"Unknown LLM_PROVIDER '{settings.llm_provider}'. Available: {', '.join(sorted(_PROVIDERS))}."
        ) from None

