import json
import logging

import pytest

from app.core.config import Settings
from app.core.logging import JsonFormatter, configure_logging, redact_text, request_id_var

KEY = "gsk_ABCDEF1234567890SECRET"


def render(message="hello", *, secrets=(), exc=False, level=logging.INFO, **extra) -> dict:
    record = logging.LogRecord("app.test", level, __file__, 1, message, (), None)
    record.__dict__.update(extra)
    if exc:
        try:
            raise RuntimeError(f"failed with key {KEY}")
        except RuntimeError:
            import sys
            record.exc_info = sys.exc_info()
    return json.loads(JsonFormatter(secrets).format(record))


class TestFormatter:
    def test_emits_valid_json_with_standard_fields(self):
        out = render("agent_run", route="rag", total_ms=12.5, tools=["search_documents"])
        assert out["message"] == "agent_run" and out["level"] == "INFO" and out["logger"] == "app.test"
        assert (out["route"], out["total_ms"], out["tools"]) == ("rag", 12.5, ["search_documents"]) and out["ts"].endswith("+00:00")

    def test_request_id_is_taken_from_context(self):
        token = request_id_var.set("req-abc")
        try:
            assert render()["request_id"] == "req-abc"
        finally:
            request_id_var.reset(token)
        assert "request_id" not in render()

    def test_non_serialisable_extras_do_not_crash(self):
        assert "object" in render(thing=object())["thing"]

    @pytest.mark.parametrize("text, secrets", [
        (f"calling with {KEY}", ()),
        ("Authorization: Bearer abcdefghijklmnop12345", ()),
        ("sk-abcdefghijklmnop", ()),
        ("gsk_abcdefghijklmnop", ()),
        ("custom-secret-value-123 leaked", ("custom-secret-value-123",)),
        ("postgresql+psycopg2://user:hunter2pass@db:5432/x", ()),
    ])
    def test_secrets_are_redacted_in_messages(self, text, secrets):
        out = redact_text(text, secrets)
        for leaked in (KEY, "abcdefghijklmnop", "custom-secret-value-123", "hunter2pass"):
            assert leaked not in out
        assert "[REDACTED]" in out

    def test_dsn_keeps_host_and_user_for_debugging(self):
        assert redact_text("postgresql://app:pw123456@db:5432/x") == "postgresql://app:[REDACTED]@db:5432/x"

    def test_redacts_groq_api_key_prefix(self):
        groq_key = "gsk_ABCDEF1234567890SECRET"
        assert redact_text(f"using {groq_key}") == "using [REDACTED]"

    def test_redacts_legacy_xai_api_key(self):
        legacy_key = "xai-" + "A" * 20
        assert redact_text(f"using {legacy_key}") == "using [REDACTED]"

    def test_sensitive_keys_and_nested_values_are_redacted(self):
        out = render(api_key="anything", headers={"Authorization": "Bearer zzzzzzzzzzzz", "ok": "fine"}, note=f"key={KEY}")
        assert out["api_key"] == "[REDACTED]" and out["headers"] == {"Authorization": "[REDACTED]", "ok": "fine"} and KEY not in out["note"]

    def test_exceptions_are_included_but_redacted(self):
        out = render("boom", exc=True, level=logging.ERROR, secrets=(KEY,))
        assert "RuntimeError" in out["exception"] and KEY not in json.dumps(out)


def test_configure_logging_redacts_the_configured_llm_key(capsys):
    from pydantic import SecretStr
    configure_logging(Settings(groq_api_key=SecretStr("my-very-private-key"), log_level="INFO"))
    logging.getLogger("app.x").info("using my-very-private-key now")
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert "my-very-private-key" not in line and json.loads(line)["message"] == "using [REDACTED] now"


def test_uvicorn_ansi_color_message_is_dropped():
    out = render("Started server process [1]", color_message="Started server process [\x1b[36m%d\x1b[0m]")
    assert "color_message" not in out and "\x1b" not in json.dumps(out)


def test_configure_logging_applies_log_level_to_uvicorn_loggers(capsys):
    uv = logging.getLogger("uvicorn.error")
    uv.setLevel(logging.INFO)  # what uvicorn does on its own
    configure_logging(Settings(log_level="WARNING"))
    uv.info("Application startup complete.")
    uv.warning("something worth knowing")
    out = capsys.readouterr().out
    assert "Application startup complete." not in out and "something worth knowing" in out
    configure_logging(Settings(log_level="INFO"))  # leave the process in a sane state for other tests
