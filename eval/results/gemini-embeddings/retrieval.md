# Retrieval evaluation

Run 2026-02-28 on 53 questions (45 answerable); embedder `gemini/gemini-embedding-001-768`, reranker `none`, llm `extractive`.

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| bm25 | 0.89 | 0.98 | 0.98 | 0.93 |
| vector | 0.96 | 1.00 | 1.00 | 0.98 |
| hybrid | 0.93 | 0.98 | 1.00 | 0.96 |

Hit@5 by question type:

| Retriever | distractor | factual | paraphrase | table |
|---|---|---|---|---|
| bm25 | 1.00 | 1.00 | 0.88 | 1.00 |
| vector | 1.00 | 1.00 | 1.00 | 1.00 |
| hybrid | 1.00 | 1.00 | 1.00 | 1.00 |

Missed at 5: **bm25**: tr-05; **vector**: none; **hybrid**: none
