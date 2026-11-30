"""Baseline retrieval with exact search: BM25 (bm25s) and dense (FAISS IndexFlatIP on
L2-normalized vectors = exact cosine). Also the per-system chunk-vector cache.

No approximate indexes anywhere.
"""

import json
import logging
import time

import bm25s
import faiss
import numpy as np
import pandas as pd

from rpa.config import config_hash, resolve_path
from rpa.embed import encode
from rpa.io_utils import ensure_parent, write_manifest

logger = logging.getLogger(__name__)


# ---------- BM25 ----------


def bm25_tokenize(texts: list[str], stopwords: str = "en") -> list[list[str]]:
    """Lowercase word tokens (2+ chars) without stopwords, as lists of strings."""
    return bm25s.tokenize(texts, stopwords=stopwords, return_ids=False, show_progress=False)


def bm25_index(texts: list[str], stopwords: str = "en") -> bm25s.BM25:
    """Build a BM25 index over ``texts`` (IDF over these texts)."""
    retriever = bm25s.BM25()
    retriever.index(
        bm25s.tokenize(texts, stopwords=stopwords, show_progress=False), show_progress=False
    )
    return retriever


def bm25_scores(query: str, texts: list[str], stopwords: str = "en") -> np.ndarray:
    """BM25 score of every text for one query, with IDF computed over ``texts`` only.

    Used for within-paper ranking, where the paper's chunks are the whole collection.
    """
    query_tokens = bm25_tokenize([query], stopwords)[0]
    if not query_tokens:
        return np.zeros(len(texts), dtype=np.float32)
    return bm25_index(texts, stopwords).get_scores(query_tokens).astype(np.float32)


def bm25_search(query: str, index: bm25s.BM25, k: int, stopwords: str = "en") -> tuple:
    """Exact BM25 top-k over a prebuilt index: (row positions, scores), best first.

    Only texts sharing at least one query term (score > 0) are returned, so a query with no
    usable tokens returns empty arrays.
    """
    query_tokens = bm25_tokenize([query], stopwords)[0]
    if not query_tokens:
        return np.array([], dtype=int), np.array([], dtype=np.float32)
    scores = index.get_scores(query_tokens)
    top = np.argsort(-scores, kind="stable")[:k]
    top = top[scores[top] > 0]  # a zero score shares no term with the query: not a match
    return top, scores[top].astype(np.float32)


# ---------- dense, exact ----------


def dense_scores(query_vec: np.ndarray, chunk_vecs: np.ndarray) -> np.ndarray:
    """Exact cosine scores (inputs are L2-normalized, so a dot product)."""
    return chunk_vecs @ query_vec


def flat_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    """FAISS exact inner-product index over L2-normalized vectors (= exact cosine)."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


def dense_search_exact(query_vec: np.ndarray, index: faiss.IndexFlatIP, k: int) -> tuple:
    """Exact top-k: (row positions, cosine scores), best first."""
    scores, rows = index.search(np.ascontiguousarray(query_vec[None, :], dtype=np.float32), k)
    keep = rows[0] >= 0
    return rows[0][keep], scores[0][keep]


def aggregate_to_papers(chunk_hits: list[dict], k: int | None = None) -> list[tuple[str, float]]:
    """Paper ranking from chunk hits ({paper_id, score}); paper score = its best chunk score.

    Returns [(paper_id, score)] best first (ties keep the order of the first hit), top ``k``.
    """
    best: dict[str, float] = {}
    for hit in chunk_hits:
        pid, score = hit["paper_id"], float(hit["score"])
        if pid not in best or score > best[pid]:
            best[pid] = score
    ranked = sorted(best.items(), key=lambda x: -x[1])
    return ranked[:k] if k else ranked


# ---------- chunk vectors per system (cached stage files) ----------


def vector_path(cfg: dict, system: str, chunker_version: str):
    """data/embeddings/<system>/<chunker_version>.npy"""
    return resolve_path(cfg, cfg["paths"]["embeddings_dir"]) / system / f"{chunker_version}.npy"


def cached_vectors(path, key: str) -> np.ndarray | None:
    """The cached vectors at ``path`` if its manifest carries ``key``, else None."""
    manifest = path.with_name(path.name + ".manifest.json")
    if path.exists() and manifest.exists() and json.loads(manifest.read_text())["cache_key"] == key:
        return np.load(path)
    return None


def embed_in_steps(spec: dict, texts: list[str], step: int, device: str, label: str) -> tuple:
    """Embed ``texts`` as chunks in steps of ``step``, logging chunks/s and ETA.
    Returns (vectors, seconds)."""
    start, parts = time.perf_counter(), []
    for i in range(0, len(texts), step):
        parts.append(encode(spec, texts[i : i + step], role="chunk", device=device))
        done, elapsed = min(i + step, len(texts)), time.perf_counter() - start
        rate = done / elapsed
        logger.info(
            "%s: %d/%d chunks (%.0f chunks/s, ETA %.0f min)",
            label,
            done,
            len(texts),
            rate,
            (len(texts) - done) / rate / 60,
        )
    return np.concatenate(parts), time.perf_counter() - start


def chunk_vectors(
    cfg: dict, system: str, chunks: pd.DataFrame, spec: dict | None = None
) -> np.ndarray:
    """Embed every chunk for ``system`` (rows aligned with ``chunks``), cached on disk.

    The cache is reused when the system spec, chunk uids and chunker version are unchanged
    (checked through the manifest); otherwise it is rebuilt. Logs chunks/s.
    """
    spec = spec or cfg["baselines"]["systems"][system]
    version = chunks["chunker_version"].iloc[0]
    path = vector_path(cfg, system, version)
    identity = {k: v for k, v in spec.items() if k != "model_key"}
    identity["model"] = spec.get("model_key", spec.get("model"))  # not the absolute path
    key = config_hash({"spec": identity, "uids": chunks["uid"].tolist()})
    cached = cached_vectors(path, key)
    if cached is not None:
        return cached
    vectors, seconds = embed_in_steps(
        spec, chunks["text"].tolist(), cfg["baselines"]["embed_log_every"], cfg["device"], system
    )
    logger.info(
        "%s: embedded %d chunks in %.0fs (%.0f chunks/s)",
        system,
        len(chunks),
        seconds,
        len(chunks) / seconds,
    )
    ensure_parent(path)
    np.save(path, vectors)
    counts = {"rows": len(vectors), "dim": vectors.shape[1]}
    extra = {"system": system, "cache_key": key, "chunks_per_s": len(chunks) / seconds}
    write_manifest(path, [version], cfg, counts, extra=extra)
    return vectors
