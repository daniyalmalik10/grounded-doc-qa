"""The evaluation harness doubles as a regression gate: it runs offline in CI."""

from pathlib import Path

from docqa.config import Settings
from docqa.evaluation.metrics import contains_all, first_relevant_rank, hit_at_k, reciprocal_rank
from docqa.evaluation.runner import load_cases, run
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
