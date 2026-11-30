# Phase 8 — Query-focused summaries with citations

50 TEST research queries (stratified by style), full flow: embed → hybrid search → rerank (`cross-encoder/ms-marco-MiniLM-L6-v2`, top 8, max 3 per paper) → `qwen3.5:9b` summary (thinking off, num_ctx 8192) → deterministic citation check.
Judge: `qwen3.5:9b` at temperature 0. It is the same model as the summarizer (as planned), so scores may be lenient. 95% bootstrap CIs over responses.

| Metric | Value |
|---|---|
| Faithfulness (share of a response's claims its cited passages support) | 0.868 [0.799–0.931] (n = 50) |
| Claims supported, pooled | 0.907 of 289 claims |
| Citation accuracy (share of citations whose passage supports the claim) | 0.811 [0.751–0.869] (n = 50) |
| Citation accuracy, pooled | 0.837 |
| Query relevance (1–5) | 4.22 [3.84–4.60] (n = 50) |
| Responses with any sentence dropped by the citation check | 38% |
| Responses flagged (> 30% of sentences dropped) | 12% |
| "Passages do not answer" responses | 0% |
| Source paper among the 8 passages / cited | 66% / 66% |
| Papers cited per response (mean) | 3.6 |
| End-to-end latency p50 / p95 | 26.4 s / 32.2 s |

**Median time per stage (ms)**: embed 307, hybrid_search 556, rerank 209, summarize 25,235, check_citations 1

**By query style (means)**

| Style | faithfulness | citation_accuracy | relevance |
|---|---|---|---|
| concept_paraphrase | 0.816 | 0.751 | 3.824 |
| keyword_query | 0.950 | 0.894 | 4.765 |
| natural_question | 0.836 | 0.788 | 4.062 |

Review file: `reports/summary_review_rerank_on.csv` (20 responses; column `your_verdict` is for your notes).
