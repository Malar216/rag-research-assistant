"""Throughput and latency on this Mac (Phase 9), and the scale-up notes derived from them.

Every measurement runs the project's own functions on a sample (sizes in ``perf`` config):
chunking (papers/min), embedding (chunks/s), Milvus ingest (rows/s, into a throwaway
collection in a temporary folder), per-stage query latency (p50/p95) and LLM tokens/s.
"""

import copy
import json
import logging
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rpa.config import resolve_path
from rpa.io_utils import read_jsonl, read_parquet
from rpa.load_data import corpus_paths

logger = logging.getLogger(__name__)


def percentiles(values) -> dict:
    """{"p50", "p95"} of a list of numbers (ms or s)."""
    v = np.asarray(values, dtype=float)
    return {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}


def measure_chunking(cfg: dict) -> dict:
    """Chunk ``perf.chunk_papers`` papers with the default chunker; papers/min, chunks/paper."""
    from rpa.chunk import chunk_corpus
    from rpa.embed import load_tokenizer

    papers = read_parquet(corpus_paths(cfg)[0]).head(cfg["perf"]["chunk_papers"])
    tokenizer = load_tokenizer(cfg["embedding"]["model"])
    start = time.perf_counter()
    chunks, _ = chunk_corpus(papers, cfg["chunking"]["default"], cfg, tokenizer)
    seconds = time.perf_counter() - start
    return {
        "papers": len(papers),
        "seconds": seconds,
        "papers_per_min": len(papers) / seconds * 60,
        "chunks_per_paper": len(chunks) / len(papers),
    }


def measure_embedding(cfg: dict, chunks: pd.DataFrame) -> dict:
    """Embed ``perf.embed_chunks`` chunks with the indexed encoder (after one warm-up batch)."""
    from rpa.embed import encode
    from rpa.index import index_encoder

    spec, texts = index_encoder(cfg), chunks["text"].head(cfg["perf"]["embed_chunks"]).tolist()
    encode(spec, texts[: spec["batch_size"]], "chunk", cfg["device"])
    start = time.perf_counter()
    vectors = encode(spec, texts, "chunk", cfg["device"])
    seconds = time.perf_counter() - start
    return {
        "chunks": len(texts),
        "seconds": seconds,
        "chunks_per_s": len(texts) / seconds,
        "dim": int(vectors.shape[1]),
    }


def measure_ingest(cfg: dict, chunks: pd.DataFrame) -> dict:
    """Ingest ``perf.ingest_rows`` chunks (random vectors) into a throwaway Milvus Lite file in
    a temporary folder; the folder is removed afterwards. Includes the BM25 function."""
    from rpa.index import connect, create_collection, get_client, ingest_chunks

    rows = chunks.head(cfg["perf"]["ingest_rows"])
    vectors = np.random.default_rng(cfg["seed"]).normal(size=(len(rows), cfg["index"]["dim"]))
    with tempfile.TemporaryDirectory() as tmp:
        tcfg = copy.deepcopy(cfg)
        tcfg["index"].update(uri=str(Path(tmp) / "perf.db"), collection="perf")
        client = get_client(tcfg)
        create_collection(client, tcfg)
        start = time.perf_counter()
        ingest_chunks(client, rows, vectors.astype(np.float32), tcfg)
        seconds = time.perf_counter() - start
        client.close()
        connect.cache_clear()
    return {"rows": len(rows), "seconds": seconds, "rows_per_s": len(rows) / seconds}


def measure_query_stages(cfg: dict) -> dict:
    """Retrieval-stage latency (ms) over ``perf.latency_queries`` TEST queries, warm."""
    from rpa.evaluate import summary_sample
    from rpa.pipeline import search_passages

    queries = summary_sample(cfg)["query"].head(cfg["perf"]["latency_queries"]).tolist()
    search_passages(queries[0], cfg)  # warm-up: model loads, first connection
    stages: dict[str, list[float]] = {}
    for q in queries:
        for stage, ms in search_passages(q, cfg)["timings_ms"].items():
            stages.setdefault(stage, []).append(ms)
    return {stage: percentiles(v) for stage, v in stages.items()}


def measure_llm(cfg: dict) -> dict:
    """Summarizer speed over ``perf.llm_calls`` real prompts: prompt and output tokens/s."""
    from rpa.evaluate import summary_sample
    from rpa.llm import generate_raw, llm_options
    from rpa.pipeline import search_passages
    from rpa.summarize import build_prompt

    model, opts = cfg["llm"]["summarizer_model"], llm_options(cfg, "summarize")
    out_tps, prompt_tps, out_tokens = [], [], []
    for q in summary_sample(cfg)["query"].head(cfg["perf"]["llm_calls"]):
        r = generate_raw(build_prompt(q, search_passages(q, cfg)["passages"], cfg), model, **opts)
        out_tps.append(r.eval_count / (r.eval_duration / 1e9))
        prompt_tps.append(r.prompt_eval_count / (r.prompt_eval_duration / 1e9))
        out_tokens.append(r.eval_count)
    return {
        "model": model,
        "calls": len(out_tps),
        "output_tokens_per_s": float(np.median(out_tps)),
        "prompt_tokens_per_s": float(np.median(prompt_tps)),
        "output_tokens_median": float(np.median(out_tokens)),
    }


LEGACY_STAGES = {"rerank": "select_passages"}  # stage name in runs before the rename


def end_to_end_latency(cfg: dict) -> dict:
    """End-to-end and per-stage latency (s) from the Phase 8 evaluation run (50 queries)."""
    rows = read_jsonl(resolve_path(cfg, cfg["judge"]["results_jsonl"]))
    for r in rows:
        r["timings_ms"] = {LEGACY_STAGES.get(k, k): v for k, v in r["timings_ms"].items()}
    stages = {k for r in rows for k in r["timings_ms"]}
    return {
        "queries": len(rows),
        **{
            k: {p: v / 1000 for p, v in percentiles([r["timings_ms"][k] for r in rows]).items()}
            for k in sorted(stages)
        },
    }


def run_performance(cfg: dict) -> dict:
    """Stage entry point: every measurement, saved to ``perf.json_file`` and rendered to
    reports/performance.md and reports/scaling.md."""
    from rpa.generate_queries import load_default_chunks

    chunks = load_default_chunks(cfg)
    perf = {
        "corpus": {"papers": int(chunks["paper_id"].nunique()), "chunks": len(chunks)},
        "chunking": measure_chunking(cfg),
        "embedding": measure_embedding(cfg, chunks),
        "ingest": measure_ingest(cfg, chunks),
        "retrieval_ms": measure_query_stages(cfg),
        "llm": measure_llm(cfg),
        "end_to_end_s": end_to_end_latency(cfg),
    }
    p = cfg["perf"]
    resolve_path(cfg, p["json_file"]).write_text(json.dumps(perf, indent=2))
    from rpa.scaling import render_performance, render_scaling

    resolve_path(cfg, p["report_file"]).write_text(render_performance(perf, cfg))
    resolve_path(cfg, p["scaling_file"]).write_text(render_scaling(perf, cfg))
    return perf
