# ADR 0002: In-memory BM25 and vector indexes, SQL database as source of truth

**Status:** accepted, December 2026

## Context
Hybrid retrieval needs a keyword index (BM25) and a vector index. Options considered:

| Option | For | Against |
|---|---|---|
| PostgreSQL + pgvector + full-text search | One system, ANN at scale | Postgres FTS ranking is not BM25; a database to run for a demo |
| Elasticsearch / OpenSearch | Real BM25 + kNN | Heavy to operate for a portfolio-sized corpus |
| Chroma / Qdrant + separate BM25 | Simple vector API | Two stores to keep consistent |
| **SQL for storage, BM25 + exact cosine in memory** | No extra services, exact results, easy to test | Memory-bound; one process |

## Decision
Documents, chunks and embeddings live in SQL via SQLAlchemy Core (SQLite by default, PostgreSQL by
changing `DOCQA_DATABASE_URL`). At start-up the service rebuilds BM25 and a numpy matrix from the
database. Vector search is exact brute-force cosine.

## Consequences
- At 100k chunks with 768-dim vectors the matrix is ~300 MB and a query takes a few milliseconds,
  which is more than this project needs.
- The app is a single process (writes are serialised with a lock). Scaling out means moving the
  vector side to pgvector/HNSW and BM25 to a search engine; the `HybridRetriever` interface keeps
  that change local.
- Each chunk records which embedder produced it. If the configured embedder changes, start-up fails
  with a clear message instead of silently mixing incompatible vectors.
