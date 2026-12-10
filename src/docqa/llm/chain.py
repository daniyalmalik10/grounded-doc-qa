"""Try providers in order; fall through on transient failures only.

Same idea as the provider chain in campaign-comment-insights: the free hosted model first, a local
model when it is overloaded or out of quota, so a request still gets an answer at zero cost.
"""

from __future__ import annotations

import logging

from docqa.config import Settings
from docqa.llm.anthropic_client import AnthropicClient
from docqa.llm.base import LLMClient, LLMError, LLMResponse, LLMUnavailable
from docqa.llm.gemini import GeminiClient
from docqa.llm.ollama import OllamaClient

log = logging.getLogger(__name__)


class ChainClient:
    def __init__(self, clients: list[LLMClient]) -> None:
        if not clients:
            raise ValueError("ChainClient needs at least one client")
        self.clients = clients
        self.name = "chain"
        self.model = "+".join(c.name for c in clients)

    def complete(self, system: str, prompt: str) -> LLMResponse:
        errors: list[str] = []
        for client in self.clients:
            try:
                return client.complete(system, prompt)
            except LLMUnavailable as exc:
                log.warning("provider %s unavailable, trying next: %s", client.name, exc)
                errors.append(str(exc))
        raise LLMUnavailable("all providers unavailable: " + "; ".join(errors))


def build_llm(settings: Settings) -> LLMClient | None:
    """Return the configured LLM client, or None for the offline extractive answerer."""
    timeout = settings.llm_timeout_s
    gemini_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
    match settings.llm:
        case "extractive":
            return None
        case "gemini":
            if not gemini_key:
                raise LLMError("DOCQA_LLM=gemini needs GEMINI_API_KEY")
            return GeminiClient(gemini_key, settings.gemini_model, timeout)
        case "ollama":
            return OllamaClient(settings.ollama_url, settings.ollama_model, timeout)
        case "anthropic":
            return AnthropicClient(settings.anthropic_model, timeout)
        case "auto":
            clients: list[LLMClient] = []
            if gemini_key:
                clients.append(GeminiClient(gemini_key, settings.gemini_model, timeout))
            clients.append(OllamaClient(settings.ollama_url, settings.ollama_model, timeout))
            return ChainClient(clients)


def build_judge(settings: Settings) -> LLMClient | None:
    """The faithfulness judge. A separate model where possible: it avoids a model grading its own
    output, and on free tiers each model has its own daily quota."""
    if settings.llm == "extractive":
        return None
    if settings.judge_model and settings.gemini_api_key:
        return GeminiClient(settings.gemini_api_key.get_secret_value(), settings.judge_model, settings.llm_timeout_s)
    return build_llm(settings)
