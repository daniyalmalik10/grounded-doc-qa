import json

import httpx
import pytest

from docqa.llm.base import LLMError, LLMResponse, LLMUnavailable
from docqa.llm.chain import ChainClient
from docqa.llm.gemini import GeminiClient
from docqa.llm.ollama import OllamaClient
from tests.conftest import FakeLLM


def client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=handler)


def test_gemini_parses_text_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        assert request.url.path.endswith("/models/gemini-x:generateContent")
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}}],
                "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3},
            },
        )

    out = GeminiClient("k", "gemini-x", http=client(httpx.MockTransport(handler))).complete("s", "p")
    assert out == LLMResponse('{"a": 1}', "gemini", "gemini-x", 7, 3)


@pytest.mark.parametrize(("status", "error"), [(429, LLMUnavailable), (503, LLMUnavailable), (400, LLMError)])
def test_gemini_errors_are_classified(status: int, error: type[Exception]) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(status, json={}))
    with pytest.raises(error):
        GeminiClient("k", "m", http=client(transport)).complete("s", "p")


def test_ollama_connection_error_is_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMUnavailable):
        OllamaClient("http://x", "m", http=client(httpx.MockTransport(handler))).complete("s", "p")


def test_chain_falls_through_only_on_unavailable() -> None:
    chain = ChainClient([FakeLLM(LLMUnavailable("quota")), FakeLLM("ok")])
    assert chain.complete("s", "p").text == "ok"

    with pytest.raises(LLMError):
        ChainClient([FakeLLM(LLMError("bad request")), FakeLLM("never")]).complete("s", "p")

    with pytest.raises(LLMUnavailable, match="all providers"):
        ChainClient([FakeLLM(LLMUnavailable("a")), FakeLLM(LLMUnavailable("b"))]).complete("s", "p")


def test_gemini_waits_as_asked_on_rate_limit_then_succeeds() -> None:
    from docqa.gemini_http import post_with_retry

    replies = [
        httpx.Response(429, json={"error": {"details": [{"retryDelay": "3s"}]}}),
        httpx.Response(200, json={"ok": True}),
    ]
    slept: list[float] = []
    http = client(httpx.MockTransport(lambda _: replies.pop(0)))
    response = post_with_retry(http, "https://x/y", {}, sleep=slept.append)
    assert response.status_code == 200
    assert slept == [4]


def test_gemini_does_not_wait_for_a_daily_quota() -> None:
    from docqa.gemini_http import post_with_retry

    long_wait = httpx.Response(429, json={"error": {"details": [{"retryDelay": "3600s"}]}})
    http = client(httpx.MockTransport(lambda _: long_wait))
    assert post_with_retry(http, "https://x/y", {}, sleep=lambda _: None).status_code == 429
