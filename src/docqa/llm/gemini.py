"""Google Gemini through its REST API (the free tier is enough for this project)."""

from __future__ import annotations

import httpx

from docqa.gemini_http import post_with_retry
from docqa.llm.base import LLMError, LLMResponse, LLMUnavailable


class GeminiClient:
    name = "gemini"
    BASE = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, api_key: str, model: str, timeout: float = 60.0, http: httpx.Client | None = None) -> None:
        self.model = model
        self._client = http or httpx.Client(timeout=timeout, headers={"x-goog-api-key": api_key})

    def complete(self, system: str, prompt: str) -> LLMResponse:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
        }
        try:
            response = post_with_retry(self._client, f"{self.BASE}/models/{self.model}:generateContent", body)
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"gemini: {exc}") from exc
        if response.status_code in (429, 500, 502, 503, 504):
            raise LLMUnavailable(f"gemini: HTTP {response.status_code}")
        if response.status_code != 200:
            raise LLMError(f"gemini: HTTP {response.status_code} {response.text[:300]}")
        data = response.json()
        try:
            text = "".join(part.get("text", "") for part in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError) as exc:
            reason = data.get("promptFeedback", {}).get("blockReason") or data.get("candidates", [{}])[0].get(
                "finishReason"
            )
            raise LLMError(f"gemini returned no text ({reason})") from exc
        usage = data.get("usageMetadata", {})
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=usage.get("promptTokenCount", 0),
            output_tokens=usage.get("candidatesTokenCount", 0),
        )
