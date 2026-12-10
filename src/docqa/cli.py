"""Command line: serve the API, ingest a folder, ask a question, run the evaluation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from docqa.config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docqa", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the API and web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    ingest = sub.add_parser("ingest", help="ingest files or folders")
    ingest.add_argument("paths", nargs="+", type=Path)

    ask = sub.add_parser("ask", help="ask a question about the ingested documents")
    ask.add_argument("question")

    evaluate = sub.add_parser("eval", help="run the evaluation harness")
    evaluate.add_argument("--dataset", type=Path, default=Path("eval/golden.jsonl"))
    evaluate.add_argument("--corpus", type=Path, default=Path("eval/corpus"))
    evaluate.add_argument("--out", type=Path, default=Path("eval/results"))
    evaluate.add_argument("--answers", action="store_true", help="also generate and grade answers (uses the LLM)")
    evaluate.add_argument("--judge-only", action="store_true", help="only judge cached answers (no embedding calls)")
    evaluate.add_argument("--fresh", action="store_true", help="ignore cached answers from earlier runs")
    evaluate.add_argument("--min-hit-at-5", type=float, help="exit 1 if hybrid hit@5 is below this (CI gate)")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.command == "serve":
        import uvicorn

        from docqa.api.app import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0

    if args.command == "eval":
        from docqa.evaluation.runner import run

        return run(
            args.dataset,
            args.corpus,
            args.out,
            with_answers=args.answers,
            min_hit_at_5=args.min_hit_at_5,
            fresh=args.fresh,
            judge_only=args.judge_only,
        )

    from docqa.service import DocQAService

    service = DocQAService(get_settings())
    if args.command == "ingest":
        files = [
            p for path in args.paths for p in (sorted(path.rglob("*")) if path.is_dir() else [path]) if p.is_file()
        ]
        for file in files:
            try:
                result = service.ingest(file.name, file.read_bytes())
            except ValueError as exc:
                print(f"skip {file}: {exc}", file=sys.stderr)
                continue
            state = "already ingested" if result.duplicate else f"{result.document.chunk_count} chunks"
            print(f"{file}: {state}")
        return 0

    answer = service.ask(args.question)
    print(answer.text)
    for c in answer.citations:
        print(f'  [{c.marker}] {c.chunk.location}: "{c.quote}"')
    return 0 if answer.answerable else 1
