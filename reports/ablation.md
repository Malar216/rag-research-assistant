# Retrieval ablation (exact search)

Each step adds one component. Paper search: the synthetic research query must find its source paper among all 1,585 (top 10). Passage retrieval: a QASPER question ranks its own paper's chunks (evidence recall). Reranker metrics are scored before the per-paper cap. 95% bootstrap CIs; p95 latency per query on this Mac (encode + search [+ rerank]).
Reranker: `cross-encoder/ms-marco-MiniLM-L6-v2` over the top 50 hybrid passages.

## Test

| Step | System | paper recall@10 | paper mrr@10 | paper p95 ms | passage evidence_recall@1 | passage evidence_recall@3 | passage p95 ms |
|---|---|---|---|---|---|---|---|
| BM25 | `bm25` | 0.687 [0.662–0.712] | 0.482 [0.458–0.507] | 2 | 0.257 [0.235–0.281] | 0.561 [0.534–0.588] | 2 |
| MiniLM (off-the-shelf) | `minilm` | 0.788 [0.765–0.812] | 0.551 [0.526–0.576] | 5 | 0.376 [0.351–0.403] | 0.642 [0.615–0.667] | 4 |
| SPECTER2 | `specter2-base` | 0.678 [0.652–0.704] | 0.446 [0.423–0.470] | 11 | 0.269 [0.246–0.292] | 0.513 [0.486–0.540] | 9 |
| MiniLM fine-tuned | `minilm-ft` | 0.745 [0.718–0.769] | 0.506 [0.483–0.530] | 5 | 0.532 [0.504–0.558] | 0.785 [0.762–0.806] | 4 |
| + hybrid (Milvus) | `minilm-ft-hybrid` | 0.804 [0.779–0.825] | 0.579 [0.554–0.603] | 207 | 0.448 [0.419–0.475] | 0.739 [0.714–0.762] | 35 |
| + reranker | `minilm-ft-hybrid-rerank` | 0.795 [0.771–0.818] | 0.574 [0.549–0.597] | 388 | 0.383 [0.358–0.409] | 0.713 [0.687–0.738] | 186 |

**Reference systems (not steps)**

| Step | System | paper recall@10 | paper mrr@10 | paper p95 ms | passage evidence_recall@1 | passage evidence_recall@3 | passage p95 ms |
|---|---|---|---|---|---|---|---|
| BGE-base | `bge-base` | 0.765 [0.741–0.789] | 0.556 [0.532–0.580] | 11 | 0.347 [0.319–0.374] | 0.630 [0.606–0.655] | 9 |
| SPECTER2 (card setup) | `specter2` | 0.645 [0.620–0.671] | 0.405 [0.380–0.428] | 11 | 0.227 [0.205–0.249] | 0.499 [0.472–0.525] | 9 |
| MiniLM-ft dense (Milvus) | `minilm-ft-milvus-dense` | 0.745 [0.718–0.769] | 0.506 [0.483–0.530] | 42 | 0.532 [0.504–0.558] | 0.785 [0.762–0.806] | 13 |

**Change at each step (paired bootstrap)**

| Step | paper search recall@10 | passage retrieval evidence_recall@3 |
|---|---|---|
| BM25 → MiniLM (off-the-shelf) | +0.101 [+0.073, +0.127] | +0.081 [+0.045, +0.115] |
| MiniLM (off-the-shelf) → SPECTER2 | -0.111 [-0.138, -0.082] | -0.128 [-0.161, -0.096] |
| SPECTER2 → MiniLM fine-tuned | +0.067 [+0.038, +0.094] | +0.271 [+0.241, +0.305] |
| MiniLM fine-tuned → + hybrid (Milvus) | +0.059 [+0.037, +0.079] | -0.046 [-0.070, -0.024] |
| + hybrid (Milvus) → + reranker | -0.009 [-0.027, +0.009] | -0.026 [-0.054, -0.001] |
