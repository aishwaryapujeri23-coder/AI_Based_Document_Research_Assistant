"""LLM layer tests. The Groq endpoint is replaced by an httpx MockTransport (HTTP-level fake): these tests
verify request construction, retries and error mapping, NOT real model behaviour."""

import json
import logging

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from app.core.config import Settings
from app.llm import ChatMessage, LLMError, build_llm_client
from app.llm.json_utils import LLMOutputError, extract_json_object, parse_model
from app.llm.openai_compatible import OpenAICompatibleClient

SECRET = "gsk_SUPER-SECRET-KEY"
MSGS = [ChatMessage("system", "be brief"), ChatMessage("user", "hi")]


def ok_payload(text="hello", **extra):
    return {"model": "groq-test", "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3}, **extra}


def make_client(handler, **kw) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(provider="groq", base_url="https://api.groq.com/openai/v1/", model="groq-test", api_key=SecretStr(SECRET),
                                  transport=httpx.MockTransport(handler), backoff_seconds=0, **kw)


class TestRequestConstruction:
    async def test_posts_openai_format_with_bearer_key(self):
        seen = {}

        def handler(request: httpx.Request):
            seen.update(url=str(request.url), auth=request.headers["authorization"], body=json.loads(request.content))
            return httpx.Response(200, json=ok_payload())

        response = await make_client(handler, temperature=0.0, max_tokens=321).complete(MSGS)
        assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
        assert seen["auth"] == f"Bearer {SECRET}"
        assert seen["body"] == {"model": "groq-test", "temperature": 0.0, "max_tokens": 321,
                                "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]}
        assert (response.text, response.prompt_tokens, response.completion_tokens) == ("hello", 11, 3)

    async def test_json_mode_only_sent_when_enabled_in_config(self):
        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=ok_payload("{}"))

        await make_client(handler, send_json_mode=False).complete(MSGS, json_mode=True)
        await make_client(handler, send_json_mode=True).complete(MSGS, json_mode=True)
        await make_client(handler, send_json_mode=True).complete(MSGS, json_mode=False)
        assert ["response_format" in b for b in bodies] == [False, True, False]


class TestErrorHandling:
    @pytest.mark.parametrize("status, code, retryable", [(401, "auth", False), (403, "auth", False), (400, "bad_request", False),
                                                          (404, "bad_request", False), (429, "rate_limit", True), (500, "server_error", True), (503, "server_error", True)])
    async def test_status_codes_map_to_stable_errors(self, status, code, retryable):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(status, text="provider said: leaked detail")

        with pytest.raises(LLMError) as err:
            await make_client(handler, max_retries=2).complete(MSGS)
        assert (err.value.code, err.value.retryable) == (code, retryable)
        assert len(calls) == (3 if retryable else 1)  # only retryable errors are retried
        assert "leaked detail" not in err.value.message

    async def test_retries_then_succeeds(self):
        responses = iter([httpx.Response(429), httpx.Response(503), httpx.Response(200, json=ok_payload("finally"))])
        assert (await make_client(lambda r: next(responses), max_retries=2).complete(MSGS)).text == "finally"

    async def test_timeout_and_network_errors(self):
        def timeout(request): raise httpx.ReadTimeout("slow")
        def down(request): raise httpx.ConnectError("refused")
        with pytest.raises(LLMError) as t:
            await make_client(timeout, max_retries=1).complete(MSGS)
        with pytest.raises(LLMError) as d:
            await make_client(down, max_retries=0).complete(MSGS)
        assert (t.value.code, d.value.code) == ("timeout", "unavailable")

    @pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{"message": {}}]}, "not json"])
    async def test_malformed_provider_responses(self, payload):
        def handler(request):
            return httpx.Response(200, json=payload) if isinstance(payload, dict) else httpx.Response(200, text=payload)
        with pytest.raises(LLMError) as err:
            await make_client(handler).complete(MSGS)
        assert err.value.code == "bad_response"

    async def test_null_content_becomes_empty_text(self):
        payload = {"choices": [{"message": {"content": None}}]}
        assert (await make_client(lambda r: httpx.Response(200, json=payload)).complete(MSGS)).text == ""

    async def test_api_key_never_appears_in_errors_or_logs(self, caplog):
        caplog.set_level(logging.DEBUG)
        with pytest.raises(LLMError) as err:
            await make_client(lambda r: httpx.Response(401, text=f"bad key {SECRET}")).complete(MSGS)
        assert SECRET not in str(err.value) and SECRET not in caplog.text and SECRET not in repr(err.value.__dict__)


class TestFactory:
    def test_builds_groq_client_from_settings(self):
        client = build_llm_client(Settings(groq_api_key=SecretStr("k"), groq_model="some-model"))
        assert (client.provider, client.model) == ("groq", "some-model")

    @pytest.mark.parametrize("kwargs, fragment", [({}, "GROQ_API_KEY"), ({"groq_api_key": SecretStr("  ")}, "GROQ_API_KEY"),
                                                  ({"groq_api_key": SecretStr("k")}, "GROQ_MODEL"),
                                                  ({"llm_provider": "mystery", "groq_api_key": SecretStr("k")}, "Unknown LLM_PROVIDER")])
    def test_missing_configuration_gives_actionable_error(self, kwargs, fragment):
        config = {"llm_provider": "groq", "groq_api_key": None, "groq_model": ""}
        config.update(kwargs)
        with pytest.raises(LLMError, match=fragment) as err:
            build_llm_client(Settings(_env_file=None, **config))
        assert err.value.code == "not_configured"

    def test_secret_key_is_masked_in_settings_repr(self):
        assert SECRET not in repr(Settings(groq_api_key=SecretStr(SECRET)))


class Thing(BaseModel):
    a: int
    b: str = "x"


class TestJsonExtraction:
    @pytest.mark.parametrize("text", [
        '{"a": 1}',
        'Sure! Here you go:\n```json\n{"a": 1}\n```\nHope that helps.',
        'Result: {"a": 1} (done)',
        '```\n{"a": 1}\n```',
        'noise { not json } then {"a": 1}',
    ])
    def test_extracts_object_from_messy_output(self, text):
        assert extract_json_object(text) == {"a": 1}

    def test_handles_braces_and_escaped_quotes_inside_strings(self):
        text = r'{"a": 1, "b": "she said \"hi {there}\" ok"}'
        assert parse_model(text, Thing).b == 'she said "hi {there}" ok'

    @pytest.mark.parametrize("text", ["no json here", "[1, 2, 3]", '{"a": ', ""])
    def test_no_object_raises(self, text):
        with pytest.raises(LLMOutputError):
            extract_json_object(text)

    def test_schema_mismatch_has_helpful_message(self):
        with pytest.raises(LLMOutputError, match="a:"):
            parse_model('{"a": "not an int"}', Thing)
