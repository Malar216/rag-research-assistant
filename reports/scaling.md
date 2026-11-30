# Scaling notes

Linear extrapolation of the throughput measured on this Mac (reports/performance.md). It shows which part breaks first; real numbers at scale depend on the hardware.

| Papers | Chunks | Chunking | Embedding (this Mac) | Ingest | Vectors (float32) | Index on disk | Exact hybrid search p50 |
|---|---|---|---|---|---|---|---|
| 1,585 (today) | 0.04 M | 13 s | 2.5 min | 8 s | 0.1 GB | 0.2 GB | 108 ms |
| 100,000 | 2.74 M | 13.4 min | 2.7 h | 8.7 min | 4.2 GB | 11.0 GB | 6.8 s |
| 1,000,000 | 27.36 M | 2.2 h | 26.5 h | 1.5 h | 42.0 GB | 110.1 GB | 67.9 s |

**What breaks first**
- *Embedding* on one laptop GPU: about a day at 1M papers, so it becomes a batch job on GPUs (or many workers), writing the same per-chunk vectors.
- *Exact search*: cost grows with the number of chunks. At millions of chunks a FLAT index is too slow per query, so switch to an approximate index (HNSW in memory, or IVF / DISKANN on disk) and keep exact search offline to measure the ANN recall.
- *Milvus Lite* is a single-process, pure-Python engine for one machine; use Milvus Standalone or Zilliz Cloud (a URI change).
- *The LLM* cost is per query, not per paper: corpus size does not change it, traffic does (vLLM batching or an API).

## What changes, and where

| Change | Config | Code touched |
|---|---|---|
| Milvus Standalone / Zilliz Cloud instead of Milvus Lite | config `index.uri`, `index.token` | none (`index.get_client` reads the URI) |
| Approximate index (HNSW, IVF, DISKANN) once exact search gets slow | config `index.index_type` + index params | `index.create_collection` (pass the params) |
| GPU embedding job for the corpus | config `device`, `embedding.batch_size` | `embed.py`; shard `baselines.chunk_vectors` across workers |
| vLLM or an API LLM instead of Ollama | config `llm.*` | `llm.py` only (`generate_raw`) |
| Parallel / bulk ingestion | config `index.ingest_batch_size` | `index.ingest_chunks` (workers, or Milvus bulk insert from the Parquet chunks) |
| Daily new-paper updates | a new raw source | `load_data.py`; chunking, embedding and ingest are already keyed by paper/chunk id and skip finished work |
| Full-text sources beyond QASPER | config `data.*` | `load_data.normalize_papers` |

## Future: profile-based personalization (not built)
Personalization would be one new function called inside `pipeline.answer_query`, with no change to the other steps:
- **Retrieval**: add the user's profile (interests, saved papers) as a third hybrid leg (a profile vector as another `AnnSearchRequest`, fused by RRF with a small weight), or as a Milvus filter / boost on paper fields.
- **Rerank**: re-order the candidate passages with a profile score (similarity to saved papers) blended with the retrieval score, before the per-paper cap.
- Evaluation would need per-user relevance judgments, which QASPER does not have.
