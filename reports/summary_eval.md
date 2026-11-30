# Phase 8 — Query-focused summaries with citations

50 TEST research queries (stratified by style), full flow: embed → hybrid search → top 8 passages, max 3 per paper (reranker off) → `qwen3.5:9b` summary (thinking off, num_ctx 8192) → deterministic citation check.
Judge: `qwen3.5:9b` at temperature 0. It is the same model as the summarizer (as planned), so scores may be lenient. 95% bootstrap CIs over responses.

| Metric | Value |
|---|---|
| Faithfulness (share of a response's claims its cited passages support) | 0.905 [0.849–0.954] (n = 50) |
| Claims supported, pooled | 0.925 of 294 claims |
| Citation accuracy (share of citations whose passage supports the claim) | 0.828 [0.765–0.887] (n = 50) |
| Citation accuracy, pooled | 0.832 |
| Query relevance (1–5) | 4.24 [3.88–4.56] (n = 50) |
| Responses with any sentence dropped by the citation check | 46% |
| Responses flagged (> 30% of sentences dropped) | 12% |
| "Passages do not answer" responses | 0% |
| Source paper among the 8 passages / cited | 72% / 70% |
| Papers cited per response (mean) | 3.5 |
| End-to-end latency p50 / p95 | 24.8 s / 29.8 s |

**Median time per stage (ms)**: embed 303, hybrid_search 546, rerank 0, summarize 23,469, check_citations 1

**By query style (means)**

| Style | faithfulness | citation_accuracy | relevance |
|---|---|---|---|
| concept_paraphrase | 0.842 | 0.752 | 4.059 |
| keyword_query | 0.924 | 0.876 | 4.588 |
| natural_question | 0.951 | 0.858 | 4.062 |

Review file: `reports/summary_review.csv` (20 responses; column `your_verdict` is for your notes).
