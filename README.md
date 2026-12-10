# Grounded Doc Q&A

[![CI](https://github.com/daniyalmalik10/grounded-doc-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/daniyalmalik10/grounded-doc-qa/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![mypy strict](https://img.shields.io/badge/mypy-strict-blue)

Upload PDFs, Word files or Markdown, ask questions, and get answers that **cite the file and page**
they came from. Every citation is checked against the source text before the answer is returned,
and the system says "I couldn't find this" instead of guessing.

![Answer with verified citations to pages 3 and 4 of the sample contract](docs/screenshot.png)

**Live demo:** deployed to Hugging Face Spaces by [`deploy-space.yml`](.github/workflows/deploy-space.yml)
on every merge to `main`, with a sample contract preloaded ([`demo/`](demo)).

The interesting parts are not the chat box but what is behind it:

- **Hybrid retrieval**: BM25 and vector search fused with Reciprocal Rank Fusion, with an optional
  cross-encoder or LLM reranker.
- **Verified citations**: the model must quote each source it cites; quotes that are not in the
  source are dropped, and an answer with no verifiable citation is refused
  ([ADR 0001](docs/adr/0001-grounding-and-citation-verification.md)).
- **An evaluation harness**: 53 labelled questions, a retrieval ablation (BM25 / vector / hybrid /
  reranked), answer accuracy, citation precision, refusal rates and LLM-judged faithfulness. It also
  runs in CI as a regression gate ([docs/evaluation.md](docs/evaluation.md)).
- **Runs for free**: Gemini free tier, then a local model through Ollama, then an offline extractive
  answerer, so a request always gets an answer
  ([ADR 0003](docs/adr/0003-free-first-provider-chain.md)).

## Architecture

```mermaid
flowchart LR
    U[Web UI / API client] -->|upload| A[FastAPI]
    U -->|question| A
    A --> S[DocQAService]
    S -->|parse| L[Loaders<br/>PDF pages, DOCX & MD sections]
    L --> C[Chunker<br/>sentence-aware, never crosses a page]
    C --> E[Embedder<br/>hashing / Gemini / Ollama]
    E --> DB[(SQLite or PostgreSQL<br/>documents, chunks, vectors)]
    S --> R[HybridRetriever]
    R --> B[BM25]
    R --> V[Vector index]
    B & V --> F[RRF fusion] --> RR[Reranker<br/>optional]
    RR --> G[Generator<br/>JSON answer + quotes]
    G --> Q[Citation verifier] --> A
    G -.-> P[LLM chain<br/>Gemini → Ollama → extractive]
```

| Module | Responsibility |
|---|---|
| [`ingestion/loaders.py`](src/docqa/ingestion/loaders.py) | PDF per page, DOCX and Markdown per heading (tables kept as rows), text repair |
| [`ingestion/chunking.py`](src/docqa/ingestion/chunking.py) | ~180-word chunks with sentence overlap; one page or section per chunk, so one citation target |
| [`retrieval/`](src/docqa/retrieval) | BM25, exact cosine index, RRF, rerankers |
| [`generation.py`](src/docqa/generation.py) | Prompt, JSON parsing, quote verification, refusal |
| [`llm/`](src/docqa/llm) | Gemini, Ollama and Claude clients, fallback chain |
| [`service.py`](src/docqa/service.py) | The one entry point used by the API, CLI and evaluation |
| [`evaluation/`](src/docqa/evaluation) | Metrics, LLM judge, report writer |

## Quick start

```bash
uv sync
cp .env.example .env          # optional: add a free GEMINI_API_KEY
uv run docqa serve            # http://127.0.0.1:8000, API docs at /docs
```

Or with Docker: `docker compose up` (add `--profile local` to also start Ollama).

From the command line:

```bash
uv run docqa ingest eval/corpus
uv run docqa ask "What is the hotel limit in Munich?"
# Offline (no key), the extractive answerer returns the best source sentences:
# The nightly hotel limit is 130 euros in Germany and 160 euros in Hamburg, Munich and Frankfurt
# because of local prices. [1] Breakfast is included in these limits. [1]
#   [1] travel_policy.md, § Hotels: "The nightly hotel limit is 130 euros in Germany and 160 euros ..."
```

### API

| Method | Path | |
|---|---|---|
| `POST` | `/api/documents` | Upload a file (multipart). Same content twice is detected by hash and not re-indexed |
| `GET` | `/api/documents` | List documents |
| `DELETE` | `/api/documents/{id}` | Delete a document and its chunks |
| `POST` | `/api/ask` | `{"question": "...", "document_ids": [...], "top_k": 5}` returns answer, citations, retrieved passages with per-signal scores, token usage and latency |
| `GET` | `/api/health` | Status, document and chunk counts, embedder |

## Evaluation

Retrieval on the 45 answerable questions ([full report](eval/results/gemini-embeddings/retrieval.md)):

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.89 | 0.98 | 0.98 | 0.93 |
| Vector, `gemini-embedding-001` | **0.96** | 1.00 | 1.00 | **0.98** |
| Hybrid (BM25 + Gemini vectors, RRF) | 0.93 | 0.98 | 1.00 | 0.96 |
| Vector, offline hashing baseline (CI) | 0.91 | 0.96 | 0.98 | 0.94 |

What this shows:
- Semantic embeddings fix the paraphrase questions BM25 misses (paraphrase Hit@5: 0.88 → 1.00).
- On this small, clean corpus, fusing in BM25 slightly *lowers* Hit@1 compared with vectors alone:
  BM25's wrong first hits pull some answers from rank 1 to rank 2. Hybrid is kept as the default
  because keyword matching protects exact identifiers (codes, names, numbers) that embeddings blur,
  which this corpus barely tests. A larger corpus with such queries is on the roadmap, and the
  ablation makes the trade-off visible rather than assumed.

Answers on all 53 questions, generated by `gemini-3.5-flash-lite` on top of Gemini-embedding hybrid
retrieval ([full report](eval/results/gemini/answers.md)):

| Metric | Gemini 3.5 Flash-Lite | Offline extractive (CI) |
|---|---|---|
| Answer accuracy (answerable) | **0.98** (44/45) | 0.87 |
| Citation precision | **1.00** | 0.80 |
| Correct refusals (unanswerable, incl. a prompt injection) | **1.00** (8/8) | 0.62 |
| False refusals | 0.02 (1/45) | 0.07 |
| Faithfulness (LLM judge, `gemini-3-flash-preview`) | **1.00** (44/44) | n/a |
| Tokens for the whole run | 37.9k in / 3.2k out | 0 |

The one miss (`tr-07`) was a bug the evaluation found: Gemini cited two sources as `[1, 2]`, the
citation verifier only understood `[1][2]`, dropped both citations and refused a correct answer.
Grouped markers are now normalised (with a regression test); the report above predates the fix.

The run is free: it uses Google's free tier, caches finished cases and resumes after a quota or
overload pause (`uv run docqa eval --answers` again continues where it stopped). The faithfulness
judge runs on a separate, stronger model with its own daily quota, batching five answers per request.

Details and limitations: [docs/evaluation.md](docs/evaluation.md).

## Decisions and trade-offs

- **Citations are verified, not trusted** ([ADR 0001](docs/adr/0001-grounding-and-citation-verification.md)).
  Cost: a correct answer with a paraphrased quote is refused; tracked as the false-refusal rate.
- **Chunks never cross a page.** Every chunk has exactly one page to cite. A passage split by a page
  break is recovered by overlap and top-k.
- **RRF instead of weighted score sums.** BM25 scores are unbounded and cosine is in [-1, 1];
  RRF needs only ranks, so there is no weight to tune per corpus.
- **SQL as source of truth, indexes in memory** ([ADR 0002](docs/adr/0002-in-memory-indexes-over-sqlite.md)).
  No extra services, exact search; the swap to pgvector is contained in one class.
- **Let the model judge relevance.** A word-overlap refusal gate saved LLM calls but refused misspelled and vague questions, so it now runs only in offline mode; with an LLM, unanswerable questions are refused by the model (8/8 in the evaluation).
- **Typo-tolerant keyword search.** A query word the index has never seen is matched to the closest
  indexed word (edit distance 1 to 3 by length), so "excersice" still finds "exercise".
- **Loose quotes are snapped to the source.** Small local models paraphrase their quotes. A quote that
  shares 80% of its words and every number with a passage is replaced by that passage's exact text;
  anything looser is dropped, so a quote shown to the user is always real document text.
- **Embedder is recorded per chunk.** Switching embedders without re-indexing fails at start-up
  instead of silently returning nonsense.

## Development

```bash
uv sync                       # add --extra rerank for the cross-encoder, --extra anthropic for Claude
uv run pytest --cov           # 69 tests, ~95% coverage, no network
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run python scripts/make_corpus.py   # regenerate the evaluation corpus (deterministic)
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs lint, `mypy --strict`, tests with a
coverage floor, the offline evaluation gate, and builds and smoke-tests the Docker image.

## Roadmap
- Streaming answers; background ingestion for large files
- OCR for scanned PDFs
- Tracing (Langfuse/OpenTelemetry) and per-request cost
- A larger public corpus for the evaluation
