"""The online flow, top to bottom: query -> embed -> hybrid search -> rerank -> summarize ->
citation check. Each step is one call into its own module; ``answer_query`` is the whole flow.
"""

import time

from rpa.cite import check_citations
from rpa.embed import encode
from rpa.index import get_client, hybrid_search, index_encoder
from rpa.rerank import cap_per_paper, rerank, reranker_from_cfg
from rpa.summarize import summarize


def timed(timings: dict, step: str, fn, *args, **kwargs):
    """Call ``fn(*args, **kwargs)`` and record its wall time in ms under ``timings[step]``."""
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    timings[step] = (time.perf_counter() - start) * 1000
    return result


def embed_query(query: str, cfg: dict):
    """The query's vector from the indexed (fine-tuned) encoder."""
    return encode(index_encoder(cfg), [query], "query", cfg["device"])[0]


def select_passages(query: str, candidates: list[dict], cfg: dict, use_reranker: bool) -> list:
    """The summarizer's input: the top ``rerank.top_k`` passages with at most
    ``rerank.max_per_paper`` per paper, ordered by the cross-encoder (or by hybrid score)."""
    r = cfg["rerank"]
    if not use_reranker:
        return cap_per_paper(candidates, r["top_k"], r["max_per_paper"])
    return rerank(
        reranker_from_cfg(cfg),
        query,
        candidates[: r["depth"]],
        r["top_k"],
        r["max_per_paper"],
        r["batch_size"],
    )


def search_passages(query: str, cfg: dict, rerank_passages: bool | None = None) -> dict:
    """Passages only (no LLM): embed -> hybrid search -> rerank. ``rerank_passages=False``
    keeps hybrid order (same top-k and per-paper cap). Returns {query, passages, timings_ms}."""
    use_reranker = cfg["rerank"]["enabled"] if rerank_passages is None else rerank_passages
    t: dict = {}
    query_vec = timed(t, "embed", embed_query, query, cfg)
    candidates = timed(t, "hybrid_search", hybrid_search, get_client(cfg), query, query_vec, cfg)
    passages = timed(t, "select_passages", select_passages, query, candidates, cfg, use_reranker)
    return {"query": query, "passages": passages, "timings_ms": t}


def answer_query(query: str, cfg: dict) -> dict:
    """The full flow for one research query, with per-stage timings (ms).

    Returns {query, summary, citations, sources, flagged, dropped, dropped_share, no_answer,
    sentences, raw_summary, passages, timings_ms}.
    """
    t: dict = {}
    query_vec = timed(t, "embed", embed_query, query, cfg)
    candidates = timed(t, "hybrid_search", hybrid_search, get_client(cfg), query, query_vec, cfg)
    passages = timed(
        t, "select_passages", select_passages, query, candidates, cfg, cfg["rerank"]["enabled"]
    )
    raw = timed(t, "summarize", summarize, query, passages, cfg)
    checked = timed(t, "check_citations", check_citations, raw, passages, cfg)
    t["total"] = sum(t.values())
    return {"query": query, **checked, "raw_summary": raw, "passages": passages, "timings_ms": t}
