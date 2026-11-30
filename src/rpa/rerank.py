"""Cross-encoder reranking of the hybrid-search passages (Phase 7).

The cross-encoder reads (query, passage) together, so it ranks the 50 hybrid candidates more
precisely than either retrieval leg. The returned top-k keeps at most ``max_per_paper`` passages
per paper, so the summary can draw on several papers.
"""

import logging
from functools import lru_cache

import numpy as np

from rpa.embed import pick_device

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def load_reranker(
    name: str, device: str = "auto", revision: str | None = None, max_length: int = 512
):
    """Load (and cache) a sentence-transformers CrossEncoder on mps/cpu."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(name, device=pick_device(device), revision=revision, max_length=max_length)
    logger.info("Loaded reranker %s on %s", name, model.device)
    return model


def score_passages(model, query: str, passages: list[dict], batch_size: int = 32) -> np.ndarray:
    """Cross-encoder relevance score of each passage's ``chunk_text`` for ``query``."""
    if not passages:
        return np.zeros(0, dtype=np.float32)
    pairs = [(query, p["chunk_text"]) for p in passages]
    return np.asarray(
        model.predict(pairs, batch_size=batch_size, show_progress_bar=False), dtype=np.float32
    )


def cap_per_paper(ranked: list[dict], top_k: int, max_per_paper: int) -> list[dict]:
    """The first ``top_k`` passages of ``ranked`` with at most ``max_per_paper`` per paper."""
    out, per_paper = [], {}
    for p in ranked:
        if per_paper.get(p["paper_id"], 0) < max_per_paper:
            out.append(p)
            per_paper[p["paper_id"]] = per_paper.get(p["paper_id"], 0) + 1
            if len(out) == top_k:
                break
    return out


def rerank(
    model,
    query: str,
    passages: list[dict],
    top_k: int | None = None,
    max_per_paper: int | None = None,
    batch_size: int = 32,
) -> list[dict]:
    """Score ``passages`` with the cross-encoder and sort them, best first (each gains a
    ``rerank_score``). With ``top_k``, return that many with the per-paper cap applied;
    without it, return all of them uncapped (used for evaluation)."""
    scores = score_passages(model, query, passages, batch_size)
    order = np.argsort(-scores, kind="stable")
    ranked = [{**passages[i], "rerank_score": float(scores[i])} for i in order]
    if top_k is None:
        return ranked
    return cap_per_paper(ranked, top_k, max_per_paper or top_k)


def reranker_from_cfg(cfg: dict):
    """The configured reranker model."""
    r = cfg["rerank"]
    return load_reranker(r["model"], cfg["device"], r["revision"], r["max_length"])
