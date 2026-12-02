"""Client for any OpenAI-compatible /chat/completions endpoint (Groq, OpenAI, vLLM, Ollama...)."""

import asyncio
import logging
import time

import httpx
from pydantic import SecretStr

from app.llm.base import ChatMessage, LLMError, LLMResponse

logger = logging.getLogger(__name__)
_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        model: str,
        api_key: SecretStr,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        send_json_mode: bool = False,
        backoff_seconds: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,  # injectable for HTTP-level tests
    ) -> None:
        self.provider = provider
        self.model = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self._max_retries = max_retries
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._send_json_mode = send_json_mode
        self._backoff = backoff_seconds
        self._http = httpx.AsyncClient(timeout=timeout_seconds, transport=transport)

    async def complete(
        self, messages: list[ChatMessage], *, json_mode: bool = False, max_tokens: int | None = None
    ) -> LLMResponse:
        body: dict = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self._temperature,
            "max_tokens": max_tokens or self._max_tokens,
        }
        if json_mode and self._send_json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self._api_key.get_secret_value()}", "Content-Type": "application/json"}

        started = time.perf_counter()
        last: LLMError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._http.post(self._url, json=body, headers=headers)
            except httpx.TimeoutException:
                last = LLMError("timeout", "The LLM request timed out.", retryable=True)
            except httpx.TransportError:
                last = LLMError("unavailable", "Could not reach the LLM provider.", retryable=True)
            else:
                if response.status_code == 200:
                    return self._parse(response, started)
                last = self._error_for_status(response.status_code)
            if not last.retryable or attempt == self._max_retries:
                break
            await asyncio.sleep(self._backoff * (2**attempt))
        logger.warning("llm_request_failed", extra={"provider": self.provider, "model": self.model, "error_code": last.code})
        raise last

    def _parse(self, response: httpx.Response, started: float) -> LLMResponse:
        try:
            payload = response.json()
            text = payload["choices"][0]["message"]["content"] or ""
            usage = payload.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError("bad_response", "The LLM provider returned an unexpected response.") from None
        return LLMResponse(
            text=text,
            model=payload.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    @staticmethod
    def _error_for_status(status: int) -> LLMError:
        if status in (401, 403):
            return LLMError("auth", "The LLM provider rejected the API key.")
        if status == 429:
            return LLMError("rate_limit", "The LLM provider rate limit was hit.", retryable=True)
        if status in _RETRYABLE_STATUS:
            return LLMError("server_error", f"The LLM provider returned HTTP {status}.", retryable=True)
        return LLMError("bad_request", f"The LLM provider rejected the request (HTTP {status}).")

    async def aclose(self) -> None:
        await self._http.aclose()
