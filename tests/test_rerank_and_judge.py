import json

import httpx
import numpy as np
import pytest
from pydantic import SecretStr

from docqa.config import Settings
from docqa.embeddings import GeminiEmbedder, HashingEmbedder, build_embedder
from docqa.evaluation.judge import judge_faithfulness
from docqa.llm.base import LLMError
from docqa.llm.chain import ChainClient, build_llm
from docqa.llm.gemini import GeminiClient
from docqa.llm.ollama import OllamaClient
from docqa.models import Answer, Citation
from docqa.retrieval.rerank import LLMReranker
from tests.conftest import FakeLLM, scored


def test_llm_reranker_orders_by_grade_and_keeps_order_on_failure() -> None:
    candidates = scored("unrelated text", "the direct answer", "partly relevant")
    llm = FakeLLM(json.dumps({"grades": [{"id": 1, "grade": 0}, {"id": 2, "grade": 3}, {"id": 3, "grade": 2}]}))
    ranked = LLMReranker(llm).rerank("q", candidates)
    assert [c.chunk.text for c in ranked] == ["the direct answer", "partly relevant", "unrelated text"]
    assert ranked[0].signals["rerank"] == 3

    assert LLMReranker(FakeLLM("not json")).rerank("q", candidates) == candidates


def test_judge_reads_verdict_and_skips_refusals() -> None:
    source = scored("Employees receive 28 days of leave.")[0]
    answer = Answer("q", "28 days [1].", [Citation(1, source.chunk, "28 days of leave")], True, [source])
    verdict = judge_faithfulness(FakeLLM('{"faithful": false, "unsupported": ["x"]}'), answer)
    assert verdict is not None
    assert not verdict.faithful
    assert verdict.unsupported == ["x"]

    refused = Answer("q", "no", [], False, [])
    assert judge_faithfulness(FakeLLM(), refused) is None
    assert judge_faithfulness(FakeLLM(LLMError("x")), answer) is None


def test_gemini_embedder_batches_and_normalises() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests = json.loads(request.content)["requests"]
        calls.append(len(requests))
        assert requests[0]["taskType"] == "RETRIEVAL_QUERY"
        return httpx.Response(200, json={"embeddings": [{"values": [3.0, 4.0]} for _ in requests]})

    embedder = GeminiEmbedder("k", "m", dim=2)
    embedder._client = httpx.Client(transport=httpx.MockTransport(handler))
    vectors = embedder.embed(["t"] * 150, "query")
    assert calls == [100, 50]
    assert np.allclose(vectors[0], [0.6, 0.8])


def test_factories_follow_settings() -> None:
    assert isinstance(build_embedder(Settings(embedder="hashing")), HashingEmbedder)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        build_embedder(Settings(embedder="gemini", gemini_api_key=None))

    assert build_llm(Settings(llm="extractive")) is None
    assert isinstance(build_llm(Settings(llm="ollama")), OllamaClient)
    with pytest.raises(LLMError):
        build_llm(Settings(llm="gemini", gemini_api_key=None))

    chain = build_llm(Settings(llm="auto", gemini_api_key=SecretStr("k")))
    assert isinstance(chain, ChainClient)
    assert [type(c) for c in chain.clients] == [GeminiClient, OllamaClient]
