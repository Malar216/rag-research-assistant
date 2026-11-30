"""reports/performance.md and reports/scaling.md from the measured numbers (rpa.perf).

Scale estimates are linear extrapolations of what was measured on this Mac. They say what
breaks first, not what a production cluster would achieve.
"""

from rpa.config import resolve_path

# What changes at scale, and the one place each change touches (swapping a backend
# means editing one module or one config value).
SWAPS = [
    (
        "Milvus Standalone / Zilliz Cloud instead of Milvus Lite",
        "config `index.uri`, `index.token`",
        "none (`index.get_client` reads the URI)",
    ),
    (
        "Approximate index (HNSW, IVF, DISKANN) once exact search gets slow",
        "config `index.index_type` + index params",
        "`index.create_collection` (pass the params)",
    ),
    (
        "GPU embedding job for the corpus",
        "config `device`, `embedding.batch_size`",
        "`embed.py`; shard `baselines.chunk_vectors` across workers",
    ),
    ("vLLM or an API LLM instead of Ollama", "config `llm.*`", "`llm.py` only (`generate_raw`)"),
    (
        "Parallel / bulk ingestion",
        "config `index.ingest_batch_size`",
        "`index.ingest_chunks` (workers, or Milvus bulk insert from the Parquet chunks)",
    ),
    (
        "Daily new-paper updates",
        "a new raw source",
        "`load_data.py`; chunking, embedding and ingest are already keyed by paper/chunk id and "
        "skip finished work",
    ),
    ("Full-text sources beyond QASPER", "config `data.*`", "`load_data.normalize_papers`"),
]


def fmt_duration(seconds: float) -> str:
    """'42 s', '7.5 min', '3.2 h' or '4.1 days'."""
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    if seconds < 86400 * 2:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


def index_bytes_per_chunk(perf: dict, cfg: dict) -> float:
    """Milvus Lite file size per chunk, measured from the built index folder."""
    folder = resolve_path(cfg, cfg["paths"]["index_dir"])
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    return size / perf["corpus"]["chunks"]


def scale_row(papers: int, perf: dict, cfg: dict, label: str | None = None) -> dict:
    """Extrapolated chunks, build times, storage and exact-search latency for ``papers``."""
    corpus = perf["corpus"]
    chunks = papers * corpus["chunks"] / corpus["papers"]
    search_ms = perf["retrieval_ms"]["hybrid_search"]["p50"] * chunks / corpus["chunks"]
    search = f"{search_ms / 1000:.1f} s" if search_ms > 1000 else f"{search_ms:.0f} ms"
    vector_gb = chunks * cfg["index"]["dim"] * 4 / 1e9
    return {
        "Papers": label or f"{papers:,}",
        "Chunks": f"{chunks / 1e6:.2f} M",
        "Chunking": fmt_duration(papers / perf["chunking"]["papers_per_min"] * 60),
        "Embedding (this Mac)": fmt_duration(chunks / perf["embedding"]["chunks_per_s"]),
        "Ingest": fmt_duration(chunks / perf["ingest"]["rows_per_s"]),
        "Vectors (float32)": f"{vector_gb:.1f} GB",
        "Index on disk": f"{chunks * index_bytes_per_chunk(perf, cfg) / 1e9:.1f} GB",
        "Exact hybrid search p50": search,
    }


def md_rows(rows: list[dict]) -> list[str]:
    """A Markdown table from a list of same-keyed dicts."""
    head = list(rows[0])
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows],
    ]


def offline_rows(perf: dict) -> list[dict]:
    """One row per offline stage: throughput and the sample it was measured on."""
    c, e, i, llm = perf["chunking"], perf["embedding"], perf["ingest"], perf["llm"]
    llm_speed = (
        f"{llm['output_tokens_per_s']:.1f} output tok/s, "
        f"{llm['prompt_tokens_per_s']:,.0f} prompt tok/s"
    )
    return [
        {
            "Stage": "Chunking (`fixed-256`)",
            "Throughput": f"{c['papers_per_min']:,.0f} papers/min",
            "Sample": f"{c['papers']} papers, {c['chunks_per_paper']:.1f} chunks/paper",
        },
        {
            "Stage": "Embedding (fine-tuned MiniLM, MPS)",
            "Throughput": f"{e['chunks_per_s']:,.0f} chunks/s",
            "Sample": f"{e['chunks']:,} chunks, {e['dim']}-d",
        },
        {
            "Stage": "Ingest (Milvus Lite, incl. BM25 function)",
            "Throughput": f"{i['rows_per_s']:,.0f} rows/s",
            "Sample": f"{i['rows']:,} rows, throwaway collection",
        },
        {
            "Stage": f"LLM `{llm['model']}` (Ollama)",
            "Throughput": llm_speed,
            "Sample": f"{llm['calls']} summaries, median {llm['output_tokens_median']:.0f} tokens",
        },
    ]


def latency_rows(stages: dict, unit: str, scale: float = 1.0) -> list[dict]:
    """{stage: {p50, p95}} as table rows, values divided by ``scale``."""
    return [
        {
            "Stage": k,
            f"p50 {unit}": f"{v['p50'] / scale:.2f}",
            f"p95 {unit}": f"{v['p95'] / scale:.2f}",
        }
        for k, v in stages.items()
    ]


def render_performance(perf: dict, cfg: dict) -> str:
    """reports/performance.md: throughput per offline stage and latency per online stage."""
    e2e = {k: v for k, v in perf["end_to_end_s"].items() if k != "queries"}
    n_e2e, n_lat = perf["end_to_end_s"]["queries"], cfg["perf"]["latency_queries"]
    return (
        "\n".join(
            [
                "# Performance on this Mac (MacBook Air M5, 16 GB, MPS)",
                "",
                f"Corpus: {perf['corpus']['papers']:,} papers, "
                f"{perf['corpus']['chunks']:,} chunks.",
                "",
                "## Offline stages",
                "",
                *md_rows(offline_rows(perf)),
                "",
                f"## Retrieval latency per stage (warm, {n_lat} TEST queries)",
                "",
                *md_rows(latency_rows(perf["retrieval_ms"], "ms")),
                "",
                f"## End-to-end `answer_query` latency ({n_e2e} TEST queries, Phase 8 run)",
                "",
                *md_rows(latency_rows(e2e, "s")),
                "",
                "The LLM summary is almost all of the end-to-end time; "
                "retrieval stays under a second.",
                "",
                "Hybrid search takes about 0.1 s with the LLM idle (table above) but about "
                "0.5 s inside full runs, where Milvus Lite (CPU) shares the 16 GB machine with "
                "the 9B LLM.",
            ]
        )
        + "\n"
    )


SCALING_NOTES = [
    "**What breaks first**",
    "- *Embedding* on one laptop GPU: about a day at 1M papers, so it becomes a batch job on GPUs "
    "(or many workers), writing the same per-chunk vectors.",
    "- *Exact search*: cost grows with the number of chunks. At millions of chunks a FLAT "
    "index is too slow per query, so switch to an approximate index (HNSW in memory, or IVF / "
    "DISKANN on disk) and keep exact search offline to measure the ANN recall.",
    "- *Milvus Lite* is a single-process, pure-Python engine for one machine; use Milvus "
    "Standalone or Zilliz Cloud (a URI change).",
    "- *The LLM* cost is per query, not per paper: corpus size does not change it, traffic "
    "does (vLLM batching or an API).",
]
PERSONALIZATION_NOTES = [
    "## Future: profile-based personalization (not built)",
    "Personalization would be one new function called inside `pipeline.answer_query`, with "
    "no change to the other steps:",
    "- **Retrieval**: add the user's profile (interests, saved papers) as a third hybrid leg "
    "(a profile vector as another `AnnSearchRequest`, fused by RRF with a small weight), or "
    "as a Milvus filter / boost on paper fields.",
    "- **Rerank**: re-order the candidate passages with a profile score (similarity to saved "
    "papers) blended with the retrieval score, before the per-paper cap.",
    "- Evaluation would need per-user relevance judgments, which QASPER does not have.",
]


def render_scaling(perf: dict, cfg: dict) -> str:
    """reports/scaling.md: extrapolation to 100k / 1M papers, swaps, personalization hook."""
    today = perf["corpus"]["papers"]
    rows = [
        scale_row(today, perf, cfg, f"{today:,} (today)"),
        *[scale_row(n, perf, cfg) for n in cfg["perf"]["scale_papers"]],
    ]
    swaps = [{"Change": a, "Config": b, "Code touched": c} for a, b, c in SWAPS]
    return (
        "\n".join(
            [
                "# Scaling notes",
                "",
                "Linear extrapolation of the throughput measured on this Mac "
                "(reports/performance.md). "
                "It shows which part breaks first; real numbers at scale depend on the hardware.",
                "",
                *md_rows(rows),
                "",
                *SCALING_NOTES,
                "",
                "## What changes, and where",
                "",
                *md_rows(swaps),
                "",
                *PERSONALIZATION_NOTES,
            ]
        )
        + "\n"
    )
