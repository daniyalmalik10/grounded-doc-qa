"""Claude through the official Anthropic SDK (optional extra: ``uv sync --extra anthropic``)."""

from __future__ import annotations

from typing import Any

from docqa.llm.base import LLMError, LLMResponse, LLMUnavailable


class AnthropicClient:
    name = "anthropic"

    def __init__(self, model: str, timeout: float = 60.0) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise LLMError("install the 'anthropic' extra to use Claude") from exc
        self._anthropic = anthropic
        self.model = model
        # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
        self._client = anthropic.Anthropic(timeout=timeout)

    def complete(self, system: str, prompt: str) -> LLMResponse:
        anthropic = self._anthropic
        try:
            response: Any = self._client.beta.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": "low"},  # grounded answering over given sources needs little reasoning
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # a safety-classifier decline is retried on a fallback model
            )
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as exc:
            raise LLMUnavailable(f"anthropic: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"anthropic: HTTP {exc.status_code} {exc.message}") from exc
        if response.stop_reason == "refusal":
            raise LLMError("anthropic: request declined")
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResponse(
            text=text,
            provider=self.name,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
