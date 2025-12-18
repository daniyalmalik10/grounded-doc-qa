# ADR 0003: Free-first provider chain with an offline fallback

**Status:** accepted, December 2026

## Context
The project must be cheap to run as a public demo and fully testable in CI without secrets.

## Decision
- `DOCQA_LLM=auto`: Gemini (free tier) if a key is set, then a local model through Ollama. Only
  transient failures (rate limit, overload, timeout, connection) fall through to the next provider;
  a bad request does not.
- If every provider is unavailable, the request is answered by the extractive answerer, which returns
  the best-matching source sentences with citations. It cannot synthesise, but it never invents.
- Claude is available as an optional provider (`DOCQA_LLM=anthropic`) for quality comparisons.
- Embeddings: an offline hashing embedder (lexical baseline used in CI), Gemini embeddings, or Ollama.

## Consequences
- CI runs the full pipeline, including the evaluation gate, with no network and no key.
- Offline numbers are a floor, not the headline: the README reports both.
