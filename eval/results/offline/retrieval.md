# Retrieval evaluation

Run 2026-12-10 on 53 questions (45 answerable); embedder `hashing-1024`, reranker `none`, llm `extractive`.

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| bm25 | 0.89 | 0.98 | 0.98 | 0.93 |
| vector | 0.91 | 0.96 | 0.98 | 0.94 |
| hybrid | 0.91 | 0.98 | 0.98 | 0.94 |

Hit@5 by question type:

| Retriever | distractor | factual | paraphrase | table |
|---|---|---|---|---|
| bm25 | 1.00 | 1.00 | 0.88 | 1.00 |
| vector | 1.00 | 1.00 | 0.88 | 1.00 |
| hybrid | 1.00 | 1.00 | 0.88 | 1.00 |

Missed at 5: **bm25**: tr-05; **vector**: tr-05; **hybrid**: tr-05
