"""Test doubles for the agent. They are labelled test-only and never used by application code.

ScriptedLLM replaces the model: tests script what the "model" says for each task, so these tests verify the
agent's control flow, validation and guardrails against REAL tools and a REAL database. They say nothing about
real model quality; that is what the evaluation harness is for.
"""

import json
import re
from collections import defaultdict
from typing import Any, Callable

from app.llm import ChatMessage, LLMError
from app.llm.base import LLMResponse

Reply = str | dict | Exception | Callable[[list[ChatMessage]], Any]
_TASK = re.compile(r"TASK:\s*(\w+)")


class ScriptedLLM:
    provider, model = "scripted-test-only", "scripted"

    def __init__(self, **script: Reply | list[Reply]) -> None:
        """ScriptedLLM(analyze_query={...}, plan_calculation=[bad, good], generate_answer="text")"""
        self._script = {task: list(v) if isinstance(v, list) else [v] for task, v in script.items()}
        self.calls: list[tuple[str, list[ChatMessage]]] = []
        self.calls_by_task: dict[str, int] = defaultdict(int)

    async def complete(self, messages: list[ChatMessage], *, json_mode: bool = False, max_tokens: int | None = None) -> LLMResponse:
        task = _TASK.search(messages[0].content).group(1)
        self.calls.append((task, messages))
        self.calls_by_task[task] += 1
        queue = self._script.get(task)
        if not queue:
            raise AssertionError(f"Unexpected LLM call for task '{task}' (nothing scripted)")
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, Exception):
            raise reply
        text = json.dumps(reply) if isinstance(reply, dict) else reply
        return LLMResponse(text=text, model="scripted", prompt_tokens=None, completion_tokens=None, latency_ms=1.0)

    def prompts_for(self, task: str) -> list[list[ChatMessage]]:
        return [m for t, m in self.calls if t == task]


def llm_error(code: str = "rate_limit") -> LLMError:
    return LLMError(code, f"simulated {code}")
