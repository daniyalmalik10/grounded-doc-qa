"""The evaluation harness doubles as a regression gate: it runs offline in CI."""

import json
from collections.abc import Callable
from pathlib import Path

from docqa.config import Settings
from docqa.evaluation.metrics import contains_all, first_relevant_rank, hit_at_k, reciprocal_rank
from docqa.evaluation.runner import load_cases, run
from docqa.service import DocQAService
from tests.conftest import CORPUS, chunk

DATASET = CORPUS.parent / "golden.jsonl"


def test_rank_metrics() -> None:
    ranked = [chunk("a", 0, "x.pdf", 1), chunk("b", 1, "y.pdf", 3)]
    rank = first_relevant_rank(ranked, [{"file": "y.pdf", "page": 3}])
    assert rank == 2
    assert hit_at_k(rank, 1) == 0.0
    assert hit_at_k(rank, 2) == 1.0
    assert reciprocal_rank(rank) == 0.5
    assert reciprocal_rank(None) == 0.0


def test_contains_all_is_case_insensitive() -> None:
    assert contains_all("Contractors get 20 Days", ["20 days"])
    assert not contains_all("20 days", ["20", "March"])


def test_golden_set_is_well_formed() -> None:
    cases = load_cases(DATASET)
    assert len({c.id for c in cases}) == len(cases)
    files = {p.name for p in CORPUS.iterdir()}
    for case in cases:
        assert all(g["file"] in files for g in case.gold), case.id
        assert case.answerable == bool(case.must_include), case.id


def test_offline_retrieval_gate(settings: Settings, tmp_path: Path) -> None:
    assert run(DATASET, CORPUS, tmp_path, settings=settings, with_answers=True, min_hit_at_5=0.9) == 0
    assert (tmp_path / "retrieval.md").exists()
    assert (tmp_path / "answers.json").exists()


def test_answer_run_pauses_on_quota_and_resumes(make_service: Callable[..., DocQAService], tmp_path: Path) -> None:
    from docqa.evaluation.runner import Case, evaluate_answers
    from docqa.generation import LLMGenerator
    from docqa.llm.base import LLMUnavailable
    from tests.conftest import FakeLLM

    ok = json.dumps(
        {
            "answerable": True,
            "answer": "28 days [1].",
            "citations": [{"source": 1, "quote": "28 days of paid annual leave"}],
        }
    )
    svc = make_service()
    svc.ingest("h.md", b"# Leave\nFull-time employees receive 28 days of paid annual leave.")
    cases = [Case(f"c{i}", "factual", "How many days of annual leave?", [{"file": "h.md"}], ["28"]) for i in range(3)]
    cache = tmp_path / "cache.jsonl"

    svc.generator = LLMGenerator(FakeLLM(ok, LLMUnavailable("daily quota")))
    first = evaluate_answers(svc, cases, judge=FakeLLM(), cache=cache)
    assert first["summary"]["complete"] == "1/3"
    assert "daily quota" in first["summary"]["stopped"]

    svc.generator = LLMGenerator(FakeLLM(ok, ok))
    verdicts = [{"id": f"c{i}", "faithful": True} for i in range(3)]
    judge = FakeLLM(json.dumps({"verdicts": verdicts}))  # one batched request for all three
    second = evaluate_answers(svc, cases, judge=judge, cache=cache)
    assert second["summary"]["complete"] == "3/3"
    assert second["summary"]["stopped"] is None
    assert second["summary"]["faithfulness"] == 1.0
    assert second["summary"]["judged"] == 3
