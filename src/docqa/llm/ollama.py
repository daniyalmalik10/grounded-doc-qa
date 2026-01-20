"""A local model served by Ollama: free, private, and always available as the last fallback."""

from __future__ import annotations

import httpx

from docqa.llm.base import LLMError, LLMResponse, LLMUnavailable


class OllamaClient:
    name = "ollama"

    def __init__(self, url: str, model: str, timeout: float = 120.0, http: httpx.Client | None = None) -> None:
        self.model = model
        self._url = url.rstrip("/")
        self._client = http or httpx.Client(timeout=timeout)

    def complete(self, system: str, prompt: str) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0},
        }
        try:
            response = self._client.post(f"{self._url}/api/chat", json=body)
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"ollama: {exc}") from exc
        if response.status_code != 200:
            raise LLMError(f"ollama: HTTP {response.status_code} {response.text[:300]}")
        data = response.json()
        return LLMResponse(
            text=data["message"]["content"],
            provider=self.name,
            model=self.model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
        )
