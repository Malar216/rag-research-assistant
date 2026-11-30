# Phase 4 — Baselines (exact search)

Corpus: 1,585 papers, 43,368 chunks (`fixed-256`). All search is exact: FAISS `IndexFlatIP` on L2-normalized vectors (= cosine) and bm25s. No approximate index.

**Modes**
- *Paper search*: each synthetic research query searches all chunks; the top 1000 chunks are aggregated to papers (paper score = best chunk score). The query's source paper is the one relevant paper. Recall@10, nDCG@10, MRR@10 with ranx.
- *Passage retrieval*: each eligible QASPER question ranks only its own paper's chunks. Evidence recall@k = one of the top-k chunks covers an evidence paragraph.
- 95% percentile-bootstrap CIs over queries (1000 resamples). Latency per query on this Mac (query encoding + search, after warm-up), p50/p95 in ms.

**Systems**
- `bm25`: bm25s over chunk text, stopwords `en`, no stemming.
- `minilm`: `sentence-transformers/all-MiniLM-L6-v2`.
- `specter2`: `allenai/specter2_base`; queries + `allenai/specter2_adhoc_query`, chunks + `allenai/specter2`; CLS, title[SEP]text.
- `specter2-base`: `allenai/specter2_base`; queries + `allenai/specter2_adhoc_query`, chunks + `no adapter (base model)`; CLS, title[SEP]text.
- `bge-base`: `BAAI/bge-base-en-v1.5`, query prefix “Represent this sentence for searching relevant passages:”.

**Hand-checked subset**: not scored yet (keep column empty).

## Paper search — validation (832 queries)

| System | recall@10 | ndcg@10 | mrr@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| `bm25` | 0.734 [0.703–0.764] | 0.581 [0.551–0.608] | 0.532 [0.502–0.561] | 1.8 | 2.4 |
| `minilm` | 0.793 [0.764–0.817] | 0.621 [0.592–0.649] | 0.566 [0.533–0.597] | 4.3 | 4.6 |
| `specter2` | 0.649 [0.615–0.681] | 0.487 [0.456–0.516] | 0.435 [0.404–0.463] | 10.4 | 11.1 |
| `specter2-base` | 0.689 [0.657–0.721] | 0.510 [0.480–0.537] | 0.454 [0.423–0.481] | 10.4 | 11.2 |
| `bge-base` | 0.817 [0.791–0.840] | 0.641 [0.613–0.666] | 0.585 [0.555–0.613] | 10.7 | 11.4 |

## Passage retrieval — validation (888 questions)

| System | evidence_recall@1 | evidence_recall@3 | evidence_recall@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| `bm25` | 0.252 [0.223–0.282] | 0.535 [0.502–0.570] | 0.696 [0.667–0.729] | 1.1 | 1.8 |
| `minilm` | 0.321 [0.291–0.350] | 0.608 [0.574–0.642] | 0.753 [0.724–0.783] | 3.1 | 3.8 |
| `specter2` | 0.232 [0.206–0.259] | 0.473 [0.441–0.507] | 0.623 [0.591–0.655] | 7.8 | 8.5 |
| `specter2-base` | 0.242 [0.215–0.270] | 0.481 [0.448–0.512] | 0.623 [0.591–0.657] | 7.9 | 8.6 |
| `bge-base` | 0.311 [0.280–0.341] | 0.580 [0.546–0.614] | 0.711 [0.680–0.741] | 8.2 | 8.8 |

### Paper search recall@10 by query style — validation

| Style | `bm25` | `minilm` | `specter2` | `specter2-base` | `bge-base` |
|---|---|---|---|---|---|
| concept_paraphrase | 0.674 | 0.801 | 0.645 | 0.710 | 0.808 |
| keyword_query | 0.804 | 0.772 | 0.641 | 0.669 | 0.801 |
| natural_question | 0.724 | 0.807 | 0.662 | 0.687 | 0.844 |

### Paired differences vs `minilm` — validation

Paired bootstrap over the same queries; significant = the CI excludes 0.

| Mode | Metric | System | Difference [95% CI] | Significant |
|---|---|---|---|---|
| paper search | recall@10 | `bm25` − `minilm` | -0.059 [-0.095, -0.025] | yes |
| paper search | recall@10 | `specter2` − `minilm` | -0.144 [-0.179, -0.113] | yes |
| paper search | recall@10 | `specter2-base` − `minilm` | -0.105 [-0.137, -0.075] | yes |
| paper search | recall@10 | `bge-base` − `minilm` | +0.024 [-0.002, +0.050] | no |
| passage retrieval | evidence_recall@3 | `bm25` − `minilm` | -0.073 [-0.111, -0.038] | yes |
| passage retrieval | evidence_recall@3 | `specter2` − `minilm` | -0.135 [-0.176, -0.096] | yes |
| passage retrieval | evidence_recall@3 | `specter2-base` − `minilm` | -0.127 [-0.164, -0.089] | yes |
| passage retrieval | evidence_recall@3 | `bge-base` − `minilm` | -0.028 [-0.061, +0.007] | no |

## Paper search — test (1,238 queries)

| System | recall@10 | ndcg@10 | mrr@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| `bm25` | 0.687 [0.662–0.712] | 0.531 [0.507–0.554] | 0.482 [0.458–0.507] | 1.9 | 2.4 |
| `minilm` | 0.788 [0.765–0.812] | 0.608 [0.584–0.630] | 0.551 [0.526–0.576] | 4.3 | 4.5 |
| `specter2` | 0.645 [0.620–0.671] | 0.462 [0.438–0.484] | 0.405 [0.380–0.428] | 10.5 | 11.1 |
| `specter2-base` | 0.678 [0.652–0.704] | 0.501 [0.478–0.525] | 0.446 [0.423–0.470] | 10.5 | 11.2 |
| `bge-base` | 0.765 [0.741–0.789] | 0.606 [0.584–0.630] | 0.556 [0.532–0.580] | 10.7 | 11.3 |

## Passage retrieval — test (1,309 questions)

| System | evidence_recall@1 | evidence_recall@3 | evidence_recall@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| `bm25` | 0.257 [0.235–0.281] | 0.561 [0.534–0.588] | 0.729 [0.707–0.753] | 1.1 | 1.8 |
| `minilm` | 0.376 [0.351–0.403] | 0.642 [0.615–0.667] | 0.775 [0.750–0.796] | 3.1 | 3.8 |
| `specter2` | 0.227 [0.205–0.249] | 0.499 [0.472–0.525] | 0.633 [0.606–0.657] | 7.8 | 8.6 |
| `specter2-base` | 0.269 [0.246–0.292] | 0.513 [0.486–0.540] | 0.666 [0.641–0.690] | 7.9 | 8.6 |
| `bge-base` | 0.347 [0.319–0.374] | 0.630 [0.606–0.655] | 0.768 [0.743–0.789] | 8.3 | 9.0 |

### Paper search recall@10 by query style — test

| Style | `bm25` | `minilm` | `specter2` | `specter2-base` | `bge-base` |
|---|---|---|---|---|---|
| concept_paraphrase | 0.641 | 0.775 | 0.628 | 0.680 | 0.756 |
| keyword_query | 0.736 | 0.798 | 0.649 | 0.692 | 0.743 |
| natural_question | 0.685 | 0.792 | 0.659 | 0.661 | 0.797 |

### Paired differences vs `minilm` — test

Paired bootstrap over the same queries; significant = the CI excludes 0.

| Mode | Metric | System | Difference [95% CI] | Significant |
|---|---|---|---|---|
| paper search | recall@10 | `bm25` − `minilm` | -0.101 [-0.127, -0.073] | yes |
| paper search | recall@10 | `specter2` − `minilm` | -0.143 [-0.173, -0.116] | yes |
| paper search | recall@10 | `specter2-base` − `minilm` | -0.111 [-0.138, -0.082] | yes |
| paper search | recall@10 | `bge-base` − `minilm` | -0.023 [-0.045, -0.002] | yes |
| passage retrieval | evidence_recall@3 | `bm25` − `minilm` | -0.081 [-0.115, -0.045] | yes |
| passage retrieval | evidence_recall@3 | `specter2` − `minilm` | -0.143 [-0.177, -0.110] | yes |
| passage retrieval | evidence_recall@3 | `specter2-base` − `minilm` | -0.128 [-0.161, -0.096] | yes |
| passage retrieval | evidence_recall@3 | `bge-base` − `minilm` | -0.011 [-0.039, +0.017] | no |
