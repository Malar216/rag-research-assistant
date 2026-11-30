# Performance on this Mac (MacBook Air M5, 16 GB, MPS)

Corpus: 1,585 papers, 43,368 chunks.

## Offline stages

| Stage | Throughput | Sample |
|---|---|---|
| Chunking (`fixed-256`) | 7,458 papers/min | 200 papers, 28.2 chunks/paper |
| Embedding (fine-tuned MiniLM, MPS) | 287 chunks/s | 4,096 chunks, 384-d |
| Ingest (Milvus Lite, incl. BM25 function) | 5,239 rows/s | 10,000 rows, throwaway collection |
| LLM `qwen3.5:9b` (Ollama) | 20.1 output tok/s, 389 prompt tok/s | 5 summaries, median 325 tokens |

## Retrieval latency per stage (warm, 50 TEST queries)

| Stage | p50 ms | p95 ms |
|---|---|---|
| embed | 7.94 | 13.00 |
| hybrid_search | 107.69 | 181.48 |
| select_passages | 0.00 | 0.01 |

## End-to-end `answer_query` latency (50 TEST queries, Phase 8 run)

| Stage | p50 s | p95 s |
|---|---|---|
| check_citations | 0.00 | 0.00 |
| embed | 0.30 | 0.51 |
| hybrid_search | 0.55 | 1.50 |
| select_passages | 0.00 | 0.00 |
| summarize | 23.47 | 29.02 |
| total | 24.75 | 29.85 |

The LLM summary is almost all of the end-to-end time; retrieval stays under a second.

Hybrid search takes about 0.1 s with the LLM idle (table above) but about 0.5 s inside full runs, where Milvus Lite (CPU) shares the 16 GB machine with the 9B LLM.
