"""LLM provider abstraction.

The rest of the codebase talks to `LLMClient`, never to a concrete SDK. To swap to
OpenAI / Gemini / local you only edit this file. The abstraction is deliberately
small: one `complete` method that takes a system + user message and returns text,
plus a `complete_json` helper that parses a JSON object out of the response.

A `MockLLM` sibling lives in tests/conftest.py so the suite runs without a key.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from .config import get_settings
from .logging_utils import log_event


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMClient(Protocol):
    def complete(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


class AnthropicClient:
    """Thin wrapper around the official anthropic SDK."""

    def __init__(self, api_key: str | None = None) -> None:
        # Imported lazily so tests don't require the SDK installed for mock paths.
        from anthropic import Anthropic

        settings = get_settings()
        key = api_key or settings.anthropic_api_key
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it or use MockLLM for tests."
            )
        self._client = Anthropic(api_key=key)
        self._default_model = settings.gen_model
        self._default_max_tokens = settings.max_tokens

    def complete(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        model = model or self._default_model
        max_tokens = max_tokens or self._default_max_tokens
        resp = self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        )
        out = LLMResponse(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            model=model,
        )
        log_event(
            "llm.complete",
            model=model,
            input_tokens=out.input_tokens,
            output_tokens=out.output_tokens,
        )
        return out


def complete_json(client: LLMClient, system: str, user: str, **kwargs) -> dict:
    """Call the LLM and parse a JSON object from its response.

    We instruct the model to emit a single JSON object. To be defensive we strip
    code fences and pull out the first `{...}` block via regex if the model
    decides to wrap or add prose.
    """
    resp = client.complete(system, user, **kwargs)
    text = resp.text.strip()
    # Strip ```json ... ``` fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: greedy match the outer object.
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"LLM did not return JSON. Got: {text[:200]}")
        return json.loads(match.group(0))


def get_default_client() -> LLMClient:
    """Factory used by CLI / server. Tests construct MockLLM directly."""
    return AnthropicClient()
