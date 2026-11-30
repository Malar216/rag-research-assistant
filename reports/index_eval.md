# Phase 6 — Milvus index (exact FLAT + BM25, hybrid RRF)

Collection `chunks` at `data/index/milvus.db`: dense FLAT / COSINE (exact) + built-in BM25; hybrid = RRF(k = 60).

**Sanity check (VALIDATION, 200 queries, top-10)**: 200 identical to FAISS exact, 0 differ only by score ties, 0 mismatched.

## Paper search — test

| System | recall@10 | ndcg@10 | mrr@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| `minilm` | 0.788 [0.765–0.812] | 0.608 [0.584–0.630] | 0.551 [0.526–0.576] | 4.3 | 4.5 |
| `minilm-ft` | 0.745 [0.718–0.769] | 0.563 [0.541–0.586] | 0.506 [0.483–0.530] | 4.3 | 4.9 |
| `minilm-ft-milvus-dense` | 0.745 [0.718–0.769] | 0.563 [0.541–0.586] | 0.506 [0.483–0.530] | 40.7 | 41.5 |
| `minilm-ft-hybrid` | 0.804 [0.779–0.825] | 0.633 [0.610–0.655] | 0.579 [0.554–0.603] | 146.6 | 206.7 |

## Passage retrieval — test

| System | evidence_recall@1 | evidence_recall@3 | evidence_recall@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| `minilm` | 0.376 [0.351–0.403] | 0.642 [0.615–0.667] | 0.775 [0.750–0.796] | 3.1 | 3.8 |
| `minilm-ft` | 0.532 [0.504–0.558] | 0.785 [0.762–0.806] | 0.877 [0.859–0.894] | 3.1 | 3.8 |
| `minilm-ft-milvus-dense` | 0.532 [0.504–0.558] | 0.785 [0.762–0.806] | 0.877 [0.859–0.894] | 12.0 | 12.9 |
| `minilm-ft-hybrid` | 0.448 [0.419–0.475] | 0.739 [0.714–0.762] | 0.862 [0.843–0.881] | 23.2 | 35.2 |
