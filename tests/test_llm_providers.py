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
