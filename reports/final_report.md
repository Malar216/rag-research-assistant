# A query-focused research assistant for NLP papers, built on one laptop

*Final report for the case study. The sections follow the deck. Every number comes from a file in
`reports/` that the pipeline regenerates; 95% bootstrap confidence intervals are in brackets.*

## 1. Problem

A researcher asks a question, for example *"How does transfer learning help low-resource
machine translation?"*. They want the few passages across the literature that answer it, and a
short summary they can trust. The goal is a system that:

- finds the most relevant passages across a corpus of papers;
- writes a 4–8 sentence summary focused on the query, with **every claim cited** to a retrieved
  passage;
- runs entirely on a **MacBook Air M5 (16 GB, fanless)**, with small open-source models and no
  paid APIs;
- is one linear pipeline (no agents, no routing), built so that swapping the vector DB, model
  host or data source is a config change.

Personalization (user profiles, saved papers) is out of scope; section 10 says where it would fit.

## 2. Methodology

**Flow:** query → embed (fine-tuned MiniLM) → hybrid search in Milvus (exact dense + BM25,
fused with RRF) → top 8 passages, at most 3 per paper → Qwen3.5-9B summary with
`[paper_id:chunk_id]` citations → deterministic citation check.

**How it was built:** a scaffold (Phase 0) plus 11 phases, each closed by tests, a progress entry
and a review.

| Phase | What was decided |
|---|---|
| Data | QASPER, split by paper, eligibility rules for evaluation questions |
| Chunking | 7 chunkers compared on evidence recall; `fixed-256` chosen |
| Queries | Synthetic training questions and research queries (Ministral 3 8B) plus QASPER human questions |
| Baselines | BM25, MiniLM, SPECTER2, BGE-base, all with exact search |
| Fine-tuning | MiniLM, contrastive loss, BM25 hard negatives |
| Index | Milvus Lite: FLAT (exact) dense + built-in BM25, hybrid RRF |
| Rerank | Small cross-encoder, evaluated, then switched off |
| Summary | Cited summaries, citation check, Qwen-as-judge |
| Hardening, report | Tests, performance, scaling, this report |

**Two evaluation modes, kept strictly apart:**

| | Paper search | Passage retrieval |
|---|---|---|
| Question | Can the system find the right paper among all 1,585? | Within a paper, does it rank the evidence passage high? |
| Queries | Synthetic research queries written from a paper's title and abstract | Real QASPER questions with annotated evidence |
| Metrics | Recall@10, nDCG@10, MRR@10 (ranx) | Evidence Recall@1/3/5 |

**No leakage:** test papers never appear in training data or hard negatives, and a test asserts
this for every training file. Validation papers are used only to choose models.

## 3. Data and EDA

QASPER (`allenai/qasper`, CC BY 4.0) has 1,585 NLP papers with full text by section and
paragraph, and 5,049 questions with human-marked evidence. The split is by paper: **888 train /
281 validation / 416 test**.

**Which questions are scored:** 4,295 (85%); 1,309 of them are on test papers. Left out:

- 410 unanswerable questions;
- 216 whose evidence is only a table or figure;
- 8 whose evidence is only a heading;
- 120 with no evidence at all.

**Finding that shaped chunking:**
- 9.4% of evidence paragraphs are longer than MiniLM's 256-token window.
- 28% of the highlighted answers inside those paragraphs would be cut off by truncation.
- So chunks had to be built from the document structure and kept within 256 tokens, rather than
  truncated.

*Figures: `reports/eda.md`.*

## 4. Chunking comparison

7 chunkers were scored on validation (888 questions) with off-the-shelf MiniLM, BM25 and random
ranking:

- section-based (128 / 256 tokens);
- paragraph-based (128 / 256 tokens);
- fixed 256-token windows with 32-token overlap;
- two parent–child variants (paragraph children, section parents).

| Chunker | Evidence R@3 (MiniLM) | Note |
|---|---|---|
| **fixed-256** | **0.608** [0.574–0.642] | best on the plan's metric; chosen |
| parent–child (paragraph-128 → section-480) | 0.557 | contains the exact answer more often (+0.06) |
| section-256 | 0.475 | |
| paragraph-*, section-128 | 0.44–0.45 | |

Fixed windows win because they are evenly sized and overlap, so evidence near a boundary is not
split away. Every chunk carries its title prefix, and chunk ids double as citation labels.

![Chunking comparison](figures/chunking_comparison.png)

## 5. Model selection (baselines, test split)

| Model | Paper R@10 | Passage R@3 | p95 per query |
|---|---|---|---|
| BM25 | 0.687 | 0.561 | 2 ms |
| **MiniLM (off-the-shelf)** | **0.788** | **0.642** | 5 ms |
| BGE-base (5× larger) | 0.765 | 0.630 | 11 ms |
| SPECTER2 (scientific model; base model for chunks, as planned) | 0.678 | 0.513 | 11 ms |

- **Small model wins:** MiniLM beats the 5× larger BGE-base on paper search (paired difference
  +0.023) and ties it on passages, while being 2.5× faster per query and 6× faster to embed.
- **SPECTER2 loses to BM25** in both setups (the model card's setup scores 0.645 / 0.499): it was
  trained on titles, abstracts and citation links, not on
  short questions against passages from the body of a paper.
- **Loading SPECTER2:** its adapters were applied without the `adapters` library, which conflicts
  with transformers 5. The result was checked against the official library: identical vectors.

## 6. Fine-tuning

**Data:** 8,055 training pairs from train papers only:
- 5,957 questions written by Ministral 3 8B from 3,000 passages, stratified by section;
- 2,098 QASPER human questions paired with their evidence passage.

Each pair gets 3 hard negatives from BM25. Excluded as negatives:
- the positive passage itself, and passages from the same section;
- passages covering another evidence paragraph of a human question;
- passages sharing no word with the query.

**Training:**
- MiniLM, `CachedMultipleNegativesRankingLoss` (batch 64; the plain loss ran out of the GPU's
  memory);
- learning rate 2e-5, 3 epochs, 10% warmup;
- batches never contain two pairs from the same paper;
- 35 minutes of training on the laptop GPU (43.5 minutes including evaluation), with the best
  epoch picked on validation.

![Training curve](figures/training_curve.png)

**Result: a clear gain within papers, a small loss across papers.**

| Test | Off-the-shelf | Fine-tuned | Paired change |
|---|---|---|---|
| Passage R@1 | 0.376 | **0.532** | **+0.157** |
| Passage R@3 | 0.642 | **0.785** | **+0.143** [+0.117, +0.170] |
| Paper R@10 | 0.788 | 0.745 | −0.044 [−0.064, −0.023] |

**Why paper search did not improve:**
- The training questions were written from single passages, so they are narrow. Paper-search
  queries describe a whole paper.
- 58% of the hard negatives come from other sections of the same paper. That teaches
  within-paper discrimination, which is exactly what passage retrieval needs.

The fine-tuned model was kept, and hybrid search recovers paper search (next section).

## 7. Retrieval ablation (test, exact search throughout)

![Retrieval ablation](figures/ablation.png)

| Step | Paper R@10 | Passage R@3 | Paper p95 |
|---|---|---|---|
| BM25 | 0.687 [0.662–0.712] | 0.561 [0.534–0.588] | 2 ms |
| MiniLM (off-the-shelf) | 0.788 [0.765–0.812] | 0.642 [0.615–0.667] | 5 ms |
| SPECTER2 | 0.678 [0.652–0.704] | 0.513 [0.486–0.540] | 11 ms |
| MiniLM fine-tuned | 0.745 [0.718–0.769] | **0.785** [0.762–0.806] | 5 ms |
| **+ hybrid (deployed)** | **0.804** [0.779–0.825] | 0.739 [0.714–0.762] | 207 ms |
| + reranker (not used) | 0.795 [0.771–0.818] | 0.713 [0.687–0.738] | 388 ms |

- **Hybrid search:** adds BM25's exact term matching. Paper search rises by +0.059
  [+0.037, +0.079] over the fine-tuned model alone, to the best result of any system. Passage
  ranking drops 0.046, but stays well above every off-the-shelf model.
- **Reranker:** the plan's 1.11 GB `bge-reranker-base` was declined, so a 91 MB MS MARCO MiniLM
  cross-encoder was tested. It lowered passage recall (−0.026 [−0.054, −0.001]) and added 181 ms
  at p95, so it is **switched off**. The pipeline still hands the summarizer 8 passages, at most
  3 per paper.
- **Exact search sanity check:** Milvus dense search returned the identical top 10 as FAISS
  exact search for 200 of 200 validation queries.

*Worked examples where BM25 misses the paper and the system ranks it first:
`reports/examples.md`.*

## 8. Summary quality

The deployed configuration was run on 50 test queries, stratified by style. Qwen3.5-9B judged each
claim against only the passages it cites. The judge is the same model as the summarizer, as
planned, so it may be lenient.

![Summary quality](figures/summary_quality.png)

| Metric | Value |
|---|---|
| Faithfulness (claims supported by their cited passages) | **0.905** [0.849–0.954] |
| Citation accuracy (citations whose passage supports the claim) | **0.828** [0.765–0.887] |
| Query relevance | **4.24 / 5** [3.88–4.56]; 43 of 50 rated 4 or 5 |
| Source paper among the 8 passages | 72% |
| Papers cited per summary | 3.5 |
| Responses with a sentence dropped by the citation check | 46% (12% flagged) |

**What the citation check drops:**
- Almost all dropped sentences are honest, uncited caveats, such as "the passages do not
  describe X". The prompt allows only one exact no-answer sentence, so these fall outside it.
- Two sentences cited a passage that was never retrieved; the check caught both.
- No summary reaches the user with an invented citation.

**Reranker on vs off:** with the same 50 queries, summary quality is the same within noise
(off minus on: faithfulness +0.037 [−0.029, +0.108], citation accuracy +0.017; neither is
significant).

## 9. Deployment and scaling

**On this laptop:**

| Stage | Measured |
|---|---|
| Chunking | 7,458 papers/min |
| Embedding | 287 chunks/s (MPS) |
| Milvus ingest | 5,239 rows/s |
| LLM | 20.1 output tokens/s |

| Query time | Median |
|---|---|
| Embed | 0.3 s |
| Hybrid search | 0.55 s |
| Summary (LLM) | 23.5 s |
| **End to end** | **24.8 s** (p95 29.8 s) |

![Latency by stage](figures/latency_by_stage.png)

**At scale** (linear extrapolation, `reports/scaling.md`):

| | 100k papers (2.7M chunks) | 1M papers (27M chunks) |
|---|---|---|
| Embedding on this Mac | 2.7 h | ~1 day |
| Exact hybrid search | ~7 s per query | ~68 s per query |

**What changes**, each in one place:

| Change | Where |
|---|---|
| Milvus Standalone or Zilliz Cloud | the URI in config |
| Approximate index (HNSW / IVF / DISKANN) | `index.create_collection` |
| GPU batch embedding | `embed.py` |
| vLLM or an API LLM | `llm.py` only |
| Daily updates | already safe: every stage is keyed by paper or chunk id and skips finished work |

The LLM's cost grows with traffic, not with corpus size.

## 10. Limitations and future work

**Limitations:**
- **Paper search under-counts:** paper-search relevance is the query's source paper only, so
  other genuinely relevant papers count as misses. Recall is a lower bound.
- **Synthetic queries:** they were written by an LLM from abstracts. Keyword queries favor BM25;
  concept paraphrases are hardest. The 100-query human check was parked, so query quality has no
  human estimate yet.
- **Lenient judge:** the summary judge is the summarizer's own model, and 50 queries give wide
  intervals.
- **Narrow fine-tuning data:** passage-level training questions only. Paper-level queries from
  train abstracts, other-paper negatives, or a stronger false-negative filter are the next
  experiments.
- **Reranking untested at full strength:** only a small general reranker could be tested; the
  plan's bge-reranker-base was not.

**Future work:**
- **Personalization:** one new function in `pipeline.answer_query`. The user's profile becomes a
  third hybrid leg (a profile vector fused by RRF) or a rerank score blended before the
  per-paper cap. It needs per-user relevance data to evaluate.
- **Also:** query rewriting, a UI, and full-text sources beyond QASPER.

---

**Reports:**
`eda.md`, `chunking_comparison.md`, `baselines.md`, `index_eval.md`, `ablation.md`,
`summary_eval.md` (and `_rerank_on`), `performance.md`, `scaling.md`, `examples.md`,
`code_snippets.md`, `results.csv`, `per_query.csv`.

