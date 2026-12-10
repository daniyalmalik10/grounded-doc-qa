"""Evaluation harness: retrieval ablation (BM25 / vector / hybrid / +rerank) and end-to-end answers.

Writes Markdown and JSON reports to ``eval/results``. In CI it runs offline (hashing embedder,
extractive answerer) as a regression gate; with real providers configured it produces the numbers
quoted in the README.
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from docqa.config import Settings, get_settings
from docqa.embeddings import build_embedder
from docqa.evaluation.judge import JudgeItem, judge_batch
from docqa.evaluation.metrics import contains_all, first_relevant_rank, hit_at_k, matches, mean, reciprocal_rank
from docqa.generation import LLMGenerator
from docqa.llm.base import LLMClient, LLMUnavailable
from docqa.llm.chain import build_judge, build_llm
from docqa.models import Answer
from docqa.retrieval.hybrid import Mode
from docqa.service import DocQAService

log = logging.getLogger(__name__)
KS = (1, 3, 5)
JUDGE_BATCH = 5  # answers per judge request; keeps a full run inside a free daily quota


@dataclass
class Case:
    id: str
    type: str
    question: str
    gold: list[dict[str, Any]]
    must_include: list[str] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.gold)


def load_cases(path: Path) -> list[Case]:
    return [Case(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_service(corpus: Path, settings: Settings, workdir: Path) -> DocQAService:
    settings = settings.model_copy(update={"database_url": f"sqlite:///{workdir / 'eval.db'}"})
    service = DocQAService(settings)
    for file in sorted(corpus.iterdir()):
        if file.is_file():
            service.ingest(file.name, file.read_bytes())
    return service


def evaluate_retrieval(service: DocQAService, cases: list[Case]) -> dict[str, Any]:
    configs: list[tuple[str, Mode, bool]] = [
        ("bm25", "bm25", False),
        ("vector", "vector", False),
        ("hybrid", "hybrid", False),
    ]
    if service.retriever.reranker is not None:
        configs.append((f"hybrid + {service.retriever.reranker.name}", "hybrid", True))
    answerable = [c for c in cases if c.answerable]
    results: dict[str, Any] = {}
    for name, mode, rerank in configs:
        by_type: defaultdict[str, list[int | None]] = defaultdict(list)
        ranks: list[int | None] = []
        misses: list[str] = []
        for case in answerable:
            hits = service.retrieve(case.question, top_k=10, mode=mode, rerank=rerank).hits
            rank = first_relevant_rank([h.chunk for h in hits], case.gold)
            ranks.append(rank)
            by_type[case.type].append(rank)
            if rank is None or rank > 5:
                misses.append(case.id)
        results[name] = {
            **{f"hit@{k}": round(mean([hit_at_k(r, k) for r in ranks]), 3) for k in KS},
            "mrr@10": round(mean([reciprocal_rank(r) for r in ranks]), 3),
            "hit@5_by_type": {t: round(mean([hit_at_k(r, 5) for r in rs]), 3) for t, rs in sorted(by_type.items())},
            "misses@5": misses,
        }
    return results


def _answer_row(case: Case, answer: Answer) -> dict[str, Any]:
    cited_ok = [any(matches(c.chunk, g) for g in case.gold) for c in answer.citations]
    return {
        "id": case.id,
        "type": case.type,
        "answerable_gold": case.answerable,
        "answered": answer.answerable,
        "correct": case.answerable and answer.answerable and contains_all(answer.text, case.must_include),
        "citation_precision": mean([1.0 if ok else 0.0 for ok in cited_ok]) if cited_ok else None,
        "faithful": None,
        "unsupported": [],
        "answer": answer.text,
        "citations": [c.chunk.location for c in answer.citations],
        # kept so the judge can run in a later session without regenerating the answer
        "cited_passages": {str(c.marker): c.chunk.text for c in answer.citations},
        "provider": answer.usage.provider if answer.usage else None,
        "model": answer.usage.model if answer.usage else None,
        "input_tokens": answer.usage.input_tokens if answer.usage else 0,
        "output_tokens": answer.usage.output_tokens if answer.usage else 0,
        "latency_ms": sum(answer.latency_ms.values()),
    }


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["id"]: row for row in rows}


def _save_cache(path: Path, rows: dict[str, dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8")


def evaluate_answers(
    service: DocQAService | None,
    cases: list[Case],
    *,
    judge: LLMClient | None,
    cache: Path | None = None,
) -> dict[str, Any]:
    """Generate and grade answers. Resumable: finished cases are cached, and a used-up quota
    stops the run cleanly so the next run continues where this one stopped (free tiers allow
    only a few requests per day)."""
    done = _load_cache(cache) if cache else {}
    stopped: str | None = None
    for case in cases:
        if case.id in done:
            continue
        if service is None:
            stopped = "judge-only run: some cases have no cached answer yet"
            break
        try:
            answer = service.ask(case.question)
        except LLMUnavailable as exc:
            stopped = f"generation stopped: {exc}"
            break
        done[case.id] = _answer_row(case, answer)
        if cache:
            _save_cache(cache, done)

    if judge is not None and (stopped is None or service is None):
        pending = [
            JudgeItem(row["id"], row["answer"], {int(m): t for m, t in row["cited_passages"].items()})
            for row in done.values()
            if row["faithful"] is None and row["cited_passages"] and row["provider"] != "extractive"
        ]
        for start in range(0, len(pending), JUDGE_BATCH):
            try:
                verdicts = judge_batch(judge, pending[start : start + JUDGE_BATCH])
            except LLMUnavailable as exc:
                stopped = f"judging stopped: {exc}"
                break
            for case_id, verdict in verdicts.items():
                done[case_id]["faithful"], done[case_id]["unsupported"] = verdict.faithful, verdict.unsupported
            if cache:
                _save_cache(cache, done)

    rows = [done[c.id] for c in cases if c.id in done]
    answerable = [r for r in rows if r["answerable_gold"]]
    unanswerable = [r for r in rows if not r["answerable_gold"]]
    precisions = [r["citation_precision"] for r in rows if r["citation_precision"] is not None]
    judged = [r["faithful"] for r in rows if r["faithful"] is not None]
    latencies = sorted(r["latency_ms"] for r in rows)
    summary = {
        "answer_accuracy": round(mean([1.0 if r["correct"] else 0.0 for r in answerable]), 3),
        "citation_precision": round(mean(precisions), 3),
        "false_refusal_rate": round(mean([0.0 if r["answered"] else 1.0 for r in answerable]), 3),
        "correct_refusal_rate": round(mean([0.0 if r["answered"] else 1.0 for r in unanswerable]), 3),
        "faithfulness": round(mean([1.0 if f else 0.0 for f in judged]), 3) if judged else None,
        "judged": len(judged),
        "p50_latency_ms": latencies[len(latencies) // 2] if latencies else 0,
        "p95_latency_ms": latencies[int(len(latencies) * 0.95) - 1] if latencies else 0,
        "tokens_in": sum(r["input_tokens"] for r in rows),
        "tokens_out": sum(r["output_tokens"] for r in rows),
        # Shows if a run silently fell back to the extractive answerer (e.g. on a used-up quota).
        "answered_by": dict(Counter(r["provider"] or "refused before generation" for r in rows)),
    }
    summary["complete"] = f"{len(rows)}/{len(cases)}"
    summary["stopped"] = stopped
    return {"summary": summary, "cases": rows}


def _retrieval_markdown(results: dict[str, Any], header: str) -> str:
    lines = [header, "", "| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 |", "|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['hit@5']:.2f} | {r['mrr@10']:.2f} |")
    types = sorted({t for r in results.values() for t in r["hit@5_by_type"]})
    lines += [
        "",
        "Hit@5 by question type:",
        "",
        "| Retriever | " + " | ".join(types) + " |",
        "|---" * (len(types) + 1) + "|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r['hit@5_by_type'].get(t, 0):.2f}" for t in types) + " |")
    lines += [
        "",
        "Missed at 5: " + "; ".join(f"**{n}**: {', '.join(r['misses@5']) or 'none'}" for n, r in results.items()),
    ]
    return "\n".join(lines) + "\n"


def _answers_markdown(result: dict[str, Any], header: str) -> str:
    s = result["summary"]
    faith = f"{s['faithfulness']:.2f} ({s['judged']} judged)" if s["faithfulness"] is not None else "not judged"
    status = f"Cases complete: {s['complete']}." + (
        f" Run paused ({s['stopped']}); re-run to resume." if s["stopped"] else ""
    )
    lines = [
        header,
        "",
        status,
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Answer accuracy (answerable questions) | {s['answer_accuracy']:.2f} |",
        f"| Citation precision | {s['citation_precision']:.2f} |",
        f"| Correct refusals (unanswerable questions) | {s['correct_refusal_rate']:.2f} |",
        f"| False refusals (answerable questions) | {s['false_refusal_rate']:.2f} |",
        f"| Faithfulness (LLM judge) | {faith} |",
        f"| Latency p50 / p95 | {s['p50_latency_ms']:.0f} ms / {s['p95_latency_ms']:.0f} ms |",
        f"| Tokens in / out (whole run) | {s['tokens_in']} / {s['tokens_out']} |",
        f"| Answered by | {', '.join(f'{k}: {v}' for k, v in s['answered_by'].items())} |",
        "",
        "| Case | Type | Correct | Answer | Citations |",
        "|---|---|---|---|---|",
    ]
    for r in result["cases"]:
        ok = "refused ✓" if not r["answerable_gold"] and not r["answered"] else ("✓" if r["correct"] else "✗")
        answer = r["answer"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {r['id']} | {r['type']} | {ok} | {answer[:160]} | {'; '.join(r['citations'])} |")
    return "\n".join(lines) + "\n"


def _write_answers(out: Path, answers: dict[str, Any], header: str) -> None:
    (out / "answers.json").write_text(json.dumps(answers, indent=2), encoding="utf-8")
    (out / "answers.md").write_text("# Answer evaluation\n\n" + _answers_markdown(answers, header), encoding="utf-8")
    print(_answers_markdown(answers, header).split("\n| Case")[0])


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")


def run(
    dataset: Path,
    corpus: Path,
    out: Path,
    *,
    with_answers: bool = False,
    settings: Settings | None = None,
    min_hit_at_5: float | None = None,
    fresh: bool = False,
    judge_only: bool = False,
) -> int:
    settings = settings or get_settings()
    cases = load_cases(dataset)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    if judge_only:
        # Judge cached answers without re-embedding anything (embedding quota is separate).
        llm = build_llm(settings)
        if llm is None:
            raise SystemExit("--judge-only needs an LLM configuration (DOCQA_LLM is extractive)")
        cache = out / f"answers_cache-{_slug(build_embedder(settings).name)}-{_slug(llm.model)}.jsonl"
        if not cache.exists():
            raise SystemExit(f"no cached answers at {cache}; run with --answers first")
        config = f"embedder `{build_embedder(settings).name}`, reranker `{settings.reranker}`, llm `{settings.llm}`"
        header = f"Run {stamp} on {len(cases)} questions ({sum(c.answerable for c in cases)} answerable); {config}."
        answers = evaluate_answers(None, cases, judge=build_judge(settings), cache=cache)
        _write_answers(out, answers, header)
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        service = build_service(corpus, settings, Path(tmp))
        config = f"embedder `{service.embedder.name}`, reranker `{settings.reranker}`, llm `{settings.llm}`"
        header = f"Run {stamp} on {len(cases)} questions ({sum(c.answerable for c in cases)} answerable); {config}."

        retrieval = evaluate_retrieval(service, cases)
        (out / "retrieval.json").write_text(json.dumps(retrieval, indent=2), encoding="utf-8")
        (out / "retrieval.md").write_text(
            "# Retrieval evaluation\n\n" + _retrieval_markdown(retrieval, header), encoding="utf-8"
        )
        print(_retrieval_markdown(retrieval, header))

        if with_answers:
            llm = build_llm(settings)
            answer_cache: Path | None = None
            if llm is not None:
                # Evaluate the model itself: a silent extractive fallback would blur the numbers.
                service.generator = LLMGenerator(llm, fallback=None)
                # One cache per configuration, so changing the model or embedder never reuses old answers.
                answer_cache = out / f"answers_cache-{_slug(service.embedder.name)}-{_slug(llm.model)}.jsonl"
                if fresh:
                    answer_cache.unlink(missing_ok=True)
            answers = evaluate_answers(service, cases, judge=build_judge(settings), cache=answer_cache)
            _write_answers(out, answers, header)

    if min_hit_at_5 is not None and retrieval["hybrid"]["hit@5"] < min_hit_at_5:
        log.error("hybrid hit@5 %.3f is below the gate %.3f", retrieval["hybrid"]["hit@5"], min_hit_at_5)
        return 1
    return 0
