# rpa: a research assistant for NLP papers (proof of concept)

**research query → hybrid retrieval (fine-tuned MiniLM + BM25 in Milvus, exact search) → top 8
passages (at most 3 per paper) → query-focused summary with a citation on every sentence
(Qwen3.5-9B) → deterministic citation check.**

It runs on one laptop (MacBook Air M5, 16 GB) with small open models and no paid APIs. The
corpus is QASPER: 1,585 NLP papers. The full write-up is in `reports/final_report.md`.

```console
$ rpa query "How does transfer learning help low-resource neural machine translation?"

Transfer learning helps low-resource neural machine translation by training a high-resource
parent model and transferring its learned parameters to initialize and constrain a low-resource
child model [1]. This approach significantly improves BLEU scores ... [1]. ...

Sources
[1] Transfer Learning for Low-Resource Neural Machine Translation — Abstract  [1604.02201:c0000]
    The encoder-decoder framework for neural machine translation (NMT) has been shown ...
...
(embed 0.3s, hybrid_search 0.6s, select_passages 0.0s, summarize 22.2s, check_citations 0.0s, total 23.1s)
```

## Setup on a Mac (Apple Silicon)

Prerequisites: Python 3.11, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com)
0.30 or newer. You need about 25 GB of free disk: models, the dataset and the index.

```bash
git clone https://github.com/Malar216/rag-research-assistant.git && cd rag-research-assistant

# 1. Environment from the pinned lock file, then the package itself
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python --no-deps -e .
bash scripts/fix_openmp.sh        # torch + faiss share one OpenMP runtime

# 2. Local LLMs (about 13.6 GB in total)
ollama pull qwen3.5:9b            # summarizer + judge
ollama pull ministral-3:8b        # synthetic training/evaluation queries (offline only)

# 3. Check
.venv/bin/pytest                  # fast tests (about 15 s)
```

Hugging Face models and the dataset download on first use into `models/hf_cache/`:
- MiniLM (90 MB);
- the reranker (91 MB);
- SPECTER2 and BGE-base (about 440 MB each, evaluation only);
- QASPER.

## One-command build and evaluation

```bash
.venv/bin/rpa build-all    # every offline stage, in order; reruns skip finished work
.venv/bin/rpa eval --all   # every evaluation; writes reports/*.md, results.csv, figures
```

| `build-all` stage | Output | First run on the M5 |
|---|---|---|
| `load-data` | `data/processed/` papers + questions (with eligibility) | 8 s (plus the dataset download) |
| `chunk` | `data/chunks/<variant>/` for all 7 chunkers (`fixed-256` is used) | ~1.7 min |
| `generate-queries` | `data/queries/`: 8,055 train pairs, 1,238 test and 832 validation research queries | **~5 h** (Ministral) |
| `mine-negatives` | `train_triplets.jsonl` (3 BM25 hard negatives per pair) | 15 s |
| `train` | `models/minilm-ft/<run>/`, `models/minilm-ft/best` | ~44 min (35 min training + evaluation) |
| `ingest` | `data/index/milvus.db` (FLAT dense + BM25) | ~2.5 min (embedding) + 11 s |

| `eval --all` stage | Report | First run |
|---|---|---|
| `eda` | `reports/eda.md` | 13 s |
| `chunking` | `reports/chunking_comparison.md` | ~4.5 min |
| `baselines` | `reports/baselines.md` (BM25, MiniLM, SPECTER2, BGE-base) | 56 min (embedding) |
| `index` | `reports/index_eval.md` (Milvus = FAISS check, dense / hybrid rows) | ~5 min |
| `rerank` | `reports/ablation.md` (full ablation) | ~9 min |
| `summary` | `reports/summary_eval.md`, `summary_review.csv` (Qwen as judge) | 38 min |

Also available: `rpa perf` writes `reports/performance.md` and `scaling.md`; `rpa deck` writes
the figures, `examples.md` and `code_snippets.md`. Each stage also has its own command; see
`rpa --help`.

Only one heavy job should run at a time on this laptop: LLM generation, training, bulk
embedding or summary evaluation. Long stages log their progress and resume after an
interruption.

## Using it

```bash
# Full flow: cited summary + numbered sources (24.8 s median, almost all LLM time)
.venv/bin/rpa query "What evaluation metrics are used for abstractive summarization of dialogues?"

# Passages only, no LLM (~1 s): rank, [paper_id:chunk_id], title, section, snippet
.venv/bin/rpa search "curriculum learning for low-resource NMT"
.venv/bin/rpa search "curriculum learning for low-resource NMT" --rerank   # add the cross-encoder
```

From Python, `rpa.pipeline.answer_query(query, cfg)` returns a dict with these keys:
- `summary`, `citations`, `sources`;
- `sentences` (each sentence's citation verdict), `flagged`, `dropped`;
- `passages`, `timings_ms`.

## Config reference (`configs/config.yaml`)

Every path, model name, URI, size and threshold lives in this file. Environment variables
override any key: `RPA__<SECTION>__<KEY>=value`, for example `RPA__INDEX__URI=https://...`.

| Section | What it controls |
|---|---|
| `paths` | data, models, reports, prompts and Hugging Face cache folders |
| `data` | QASPER revision, answerable rule, heading-evidence rule |
| `chunking` | the 7 chunker variants, `default: fixed-256`, section-name normalization |
| `embedding` | base embedding model, max length 256, batch size |
| `llm` | Ollama host, models, and `num_ctx` / `num_predict` / temperature per role; thinking off; retries |
| `queries` | synthetic query prompts, sample size, filters, output files |
| `baselines` | baseline systems (BM25, MiniLM, SPECTER2 ×2, BGE-base) with pinned revisions |
| `training` | hard-negative mining, loss, lr, epochs, batch, checkpoint selection |
| `index` | Milvus URI/token, collection, FLAT/COSINE, RRF k = 60, top 50, fine-tuned encoder |
| `rerank` | cross-encoder model, `enabled: false`, top 8, max 3 per paper |
| `summarize`, `cite` | summary prompt and sentence range; citation pattern, drop threshold, no-answer sentence |
| `judge` | Phase 8 judge prompts, 50 queries, output files |
| `eval` | k values, bootstrap settings, results files, ablation steps |
| `perf`, `deck`, `search` | measurement sizes, deck assets, `rpa search` output |

## Repository

```
configs/config.yaml   all settings
prompts/              versioned prompts (queries, summary, judge)
scripts/              fix_openmp.sh, audit_style.py
src/rpa/              one module per step, plain functions; pipeline.answer_query is the whole flow
tests/                pytest; end-to-end tests: pytest -m slow
reports/              Markdown reports, results.csv, per_query.csv, figures/
data/, models/        generated (git-ignored)
```

## Results (TEST split; 95% CIs in reports/)

| System | Paper search R@10 | Passage evidence R@3 |
|---|---|---|
| BM25 | 0.687 | 0.561 |
| MiniLM, off-the-shelf | 0.788 | 0.642 |
| MiniLM, fine-tuned (dense) | 0.745 | **0.785** |
| **+ hybrid with BM25 (deployed)** | **0.804** | 0.739 |

Summaries on 50 test queries: faithfulness 0.905, citation accuracy 0.828, relevance 4.24 / 5,
and 24.8 s median end to end.

## Licenses

| Component | License | Use here |
|---|---|---|
| QASPER (`allenai/qasper`) | CC BY 4.0 | corpus and evaluation questions |
| `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | base of the fine-tuned retriever |
| Fine-tuned MiniLM (`models/minilm-ft`) | derived from Apache-2.0 MiniLM, trained on QASPER (CC BY 4.0) and Ministral-generated questions | not published |
| `qwen3.5:9b` (Ollama) | Apache-2.0 | summarizer and judge |
| `ministral-3:8b` (Ollama) | Apache-2.0 | synthetic queries |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | Apache-2.0 (trained on MS MARCO; check its data terms before commercial use) | optional reranker (off) |
| `BAAI/bge-base-en-v1.5` | MIT | evaluation baseline |
| `allenai/specter2_base` | Apache-2.0 | evaluation baseline |
| `allenai/specter2_adhoc_query`, `allenai/specter2` (adapters) | not stated on the Hub repos | evaluation baseline only |
| Milvus Lite, pymilvus, faiss-cpu, bm25s, ranx, sentence-transformers | Apache-2.0 / MIT | libraries |

## Future enhancements (not built)

- **Personalization:** user profiles and saved papers, added as one function in
  `pipeline.answer_query`: a profile leg in hybrid search, or a profile score before the
  per-paper cap. See `reports/scaling.md`.
- **A UI** on top of a FastAPI service.
- **More sources** beyond QASPER (`load_data.py`), with daily updates.
- **Query rewriting**, and paper-level training queries to lift dense paper search.
