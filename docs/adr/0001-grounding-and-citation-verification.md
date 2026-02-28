# ADR 0001: Verify every citation before an answer is returned

**Status:** accepted, December 2025

## Context
The point of a document Q&A tool is that people can trust an answer without re-reading the
document. LLMs cite confidently and sometimes wrongly: the marker points at a source that does
not contain the claim, or the "quote" is paraphrased or invented.

## Decision
- The prompt asks for JSON: the answer with `[n]` markers, and for each cited source a short quote
  copied from it.
- `generation.verify` checks each quote against the text of the source it claims, ignoring case,
  punctuation and spacing. A citation whose quote is not found is dropped, and so is its marker.
- If no citation survives, the answer is replaced by a refusal. An unsupported answer is worse
  than no answer.
- In offline mode (no LLM), a lexical gate refuses questions whose content words do not appear in
  the retrieved chunks. With an LLM the gate is off: it wrongly refused misspelled and vague
  questions ("What is the Excersice for?"), and the model already refuses unanswerable ones.
- Source text is wrapped in `<source>` tags and the prompt says it is data, not instructions
  (prompt-injection hygiene; the golden set has an injection case).

## Consequences
- Citation precision is measurable and enforced at runtime, not just in evaluation.
- A correct answer can still be refused if the model paraphrases its quote. The eval tracks this
  as the false-refusal rate.
- Quote verification proves the citation points at real text; it does not prove the answer says
  only what that text says. That is measured separately by the LLM-judge faithfulness metric.
