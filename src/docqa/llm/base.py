"""The contract every LLM provider implements."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol


class LLMError(RuntimeError):
    """The provider answered, but not usefully (bad request, refusal, malformed output)."""


class LLMUnavailable(LLMError):
    """A transient failure (quota, overload, timeout, connection): another provider may succeed."""


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    name: str
    model: str

    def complete(self, system: str, prompt: str) -> LLMResponse:
        """Return the model's reply to ``prompt``. The reply must be a single JSON object."""
        ...


def parse_json_object(text: str) -> object:
    """Parse the first JSON object in ``text`` (models sometimes wrap JSON in a code fence)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start : end + 1])
