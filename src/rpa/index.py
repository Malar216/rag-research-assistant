"""Milvus index: one row per chunk, exact dense search (FLAT) + built-in BM25, hybrid with RRF.

The only module that talks to the vector DB. Milvus Lite (a local file) today; Milvus
Standalone or Zilliz Cloud later by changing ``index.uri`` / ``index.token`` in config.

The primary key ``chunk_id`` holds the global chunk uid ``<paper_id>:c####``, which is also the
citation label, so it is unique across papers.
"""

import json
import logging
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pymilvus import (
    AnnSearchRequest,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
    RRFRanker,
)

from rpa.config import resolve_path

logger = logging.getLogger(__name__)

SCALAR_FIELDS = [
    "paper_id",
    "split",
    "section",
    "position",
    "title",
    "chunk_text",
    "chunker_version",
]
OUTPUT_FIELDS = ["chunk_id", *SCALAR_FIELDS]


@lru_cache(maxsize=4)
def connect(uri: str, token: str) -> MilvusClient:
    """One cached connection per URI. A new client per query leaves idle connections whose
    keepalive pings make the Milvus Lite server refuse new ones ("Too many pings")."""
    return MilvusClient(uri=uri, token=token)


def get_client(cfg: dict) -> MilvusClient:
    """MilvusClient for ``index.uri``: a local .db path (Milvus Lite) or a server/Zilliz URL.
    Loads the collection if it exists, so it can be searched right away."""
    uri = cfg["index"]["uri"]
    if not uri.startswith(("http://", "https://", "tcp://")):
        path = resolve_path(cfg, uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        uri = str(path)
    client = connect(uri, cfg["index"]["token"] or "")
    if client.has_collection(cfg["index"]["collection"]):
        client.load_collection(cfg["index"]["collection"])  # a reopened collection is "released"
    return client


def collection_schema(cfg: dict):
    """Schema: chunk_id (pk), scalar metadata, chunk_text (analyzed), dense vector, and a
    sparse field filled by the built-in BM25 function from chunk_text."""
    ix, n = cfg["index"], cfg["index"]["max_chars"]
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=n["chunk_id"])
    for name in ("paper_id", "split", "section", "title", "chunker_version"):
        schema.add_field(name, DataType.VARCHAR, max_length=n[name])
    schema.add_field("position", DataType.INT64)
    schema.add_field(
        "chunk_text",
        DataType.VARCHAR,
        max_length=n["chunk_text"],
        enable_analyzer=True,
        analyzer_params={"type": ix["bm25_analyzer"]},
    )
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=ix["dim"])
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(
        Function(
            name="bm25",
            function_type=FunctionType.BM25,
            input_field_names=["chunk_text"],
            output_field_names=["sparse"],
        )
    )
    return schema


def create_collection(client: MilvusClient, cfg: dict) -> bool:
    """Create the chunk collection with a FLAT (exact) dense index and the BM25 sparse index.

    Does nothing if it already exists. Returns True if it was created.
    """
    ix = cfg["index"]
    if client.has_collection(ix["collection"]):
        return False
    params = client.prepare_index_params()
    params.add_index(field_name="dense", index_type=ix["index_type"], metric_type=ix["metric"])
    params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    client.create_collection(ix["collection"], schema=collection_schema(cfg), index_params=params)
    logger.info("created collection %s (%s / %s)", ix["collection"], ix["index_type"], ix["metric"])
    return True


def chunk_rows(chunks: pd.DataFrame, vectors: np.ndarray) -> list[dict]:
    """Milvus rows from chunk records (uid -> chunk_id) and their dense vectors."""
    rows = chunks[["uid", *[f for f in SCALAR_FIELDS if f != "chunk_text"], "text"]]
    rows = rows.rename(columns={"uid": "chunk_id", "text": "chunk_text"})
    records = rows.to_dict("records")
    for r, v in zip(records, vectors, strict=True):
        r["position"], r["dense"] = int(r["position"]), v.astype(np.float32).tolist()
    return records


def existing_ids(client: MilvusClient, cfg: dict, ids: list[str]) -> set[str]:
    """The subset of ``ids`` already in the collection."""
    found = client.get(cfg["index"]["collection"], ids=ids, output_fields=["chunk_id"])
    return {r["chunk_id"] for r in found}


def ingest_chunks(
    client: MilvusClient, chunks: pd.DataFrame, vectors: np.ndarray, cfg: dict
) -> dict:
    """Insert chunks that are not in the collection yet, in batches (idempotent, resumable).

    Logs progress and rows/s. Returns {"inserted", "skipped", "rows_per_s"}.
    """
    ix, start = cfg["index"], time.perf_counter()
    inserted = skipped = 0
    for i in range(0, len(chunks), ix["ingest_batch_size"]):
        batch = chunks.iloc[i : i + ix["ingest_batch_size"]]
        have = existing_ids(client, cfg, batch["uid"].tolist())
        new = ~batch["uid"].isin(have).to_numpy()
        if new.any():
            rows = chunk_rows(batch[new], vectors[i : i + len(batch)][new])
            client.insert(ix["collection"], rows)
        inserted, skipped = inserted + int(new.sum()), skipped + int((~new).sum())
        logger.info(
            "ingest: %d/%d (%d new)", min(i + len(batch), len(chunks)), len(chunks), new.sum()
        )
    client.flush(ix["collection"])
    seconds = time.perf_counter() - start
    return {"inserted": inserted, "skipped": skipped, "rows_per_s": round(inserted / seconds, 1)}


def hit_record(hit: dict, score: float) -> dict:
    """Flatten one Milvus hit to {chunk_id, paper_id, ..., score}."""
    entity = hit.get("entity", hit)
    return {
        "chunk_id": hit.get("chunk_id", entity.get("chunk_id")),
        **{f: entity.get(f) for f in SCALAR_FIELDS},
        "score": float(score),
    }


def dense_search(
    client: MilvusClient, query_vec: np.ndarray, cfg: dict, limit: int, filter: str = ""
) -> list[dict]:
    """Exact cosine top-``limit`` over the FLAT index. Best first."""
    hits = client.search(
        cfg["index"]["collection"],
        data=[query_vec.astype(np.float32).tolist()],
        anns_field="dense",
        limit=limit,
        filter=filter,
        output_fields=OUTPUT_FIELDS,
        search_params={"metric_type": cfg["index"]["metric"]},
    )[0]
    return [hit_record(h, h["distance"]) for h in hits]


def bm25_search_milvus(
    client: MilvusClient, query: str, cfg: dict, limit: int, filter: str = ""
) -> list[dict]:
    """BM25 top-``limit`` from the built-in function. Milvus Lite returns the score negated,
    so it is flipped here: higher = better."""
    hits = client.search(
        cfg["index"]["collection"],
        data=[query],
        anns_field="sparse",
        limit=limit,
        filter=filter,
        output_fields=OUTPUT_FIELDS,
        search_params={"metric_type": "BM25"},
    )[0]
    return [hit_record(h, abs(h["distance"])) for h in hits]


def hybrid_search(
    client: MilvusClient,
    query: str,
    query_vec: np.ndarray,
    cfg: dict,
    top_k: int | None = None,
    filter: str = "",
) -> list[dict]:
    """Dense (exact) + BM25 candidates fused with RRF(k = ``index.rrf_k``). Returns the top
    ``top_k`` (default ``index.top_k``) passages as dicts with an RRF ``score``, best first."""
    ix = cfg["index"]
    n = ix["candidates_per_leg"] if top_k is None else max(top_k, ix["candidates_per_leg"])
    reqs = [
        AnnSearchRequest(
            data=[query_vec.astype(np.float32).tolist()],
            anns_field="dense",
            param={"metric_type": ix["metric"]},
            limit=n,
            expr=filter or None,
        ),
        AnnSearchRequest(
            data=[query],
            anns_field="sparse",
            param={"metric_type": "BM25"},
            limit=n,
            expr=filter or None,
        ),
    ]
    hits = client.hybrid_search(
        ix["collection"],
        reqs=reqs,
        ranker=RRFRanker(ix["rrf_k"]),
        limit=top_k or ix["top_k"],
        output_fields=OUTPUT_FIELDS,
    )[0]
    return [hit_record(h, h["distance"]) for h in hits]


def search_index(
    client: MilvusClient, mode: str, query: str, query_vec, cfg: dict, limit: int, filter: str = ""
) -> list[dict]:
    """One entry point for evaluation: ``mode`` = dense | bm25 | hybrid."""
    if mode == "dense":
        return dense_search(client, query_vec, cfg, limit, filter)
    if mode == "bm25":
        return bm25_search_milvus(client, query, cfg, limit, filter)
    if mode == "hybrid":
        return hybrid_search(client, query, query_vec, cfg, limit, filter)
    raise ValueError(f"unknown search mode {mode!r}")


def index_encoder(cfg: dict) -> dict:
    """Encoder spec of the indexed embedding model (``index.embedding_model``)."""
    from rpa.embed import encoder_spec

    return encoder_spec(cfg, resolve_path(cfg, cfg["index"]["embedding_model"]))


def encoder_record_path(cfg: dict) -> Path:
    """data/index/<collection>.encoder.json: which encoder built the collection's vectors."""
    return (
        resolve_path(cfg, cfg["paths"]["index_dir"]) / f"{cfg['index']['collection']}.encoder.json"
    )


def check_encoder(client: MilvusClient, cfg: dict, encoder: dict, rebuild: bool) -> None:
    """Refuse to add vectors from a different encoder to an existing collection (stale vectors
    would mix silently). With ``rebuild`` the old collection is dropped first."""
    ix, record = cfg["index"], encoder_record_path(cfg)
    if not client.has_collection(ix["collection"]):
        return
    from rpa.embed import model_key

    models_dir = Path(cfg["paths"]["models_dir"]).name
    built_with = json.loads(record.read_text())["model"] if record.exists() else None
    built_with = model_key(built_with, models_dir) if built_with else None
    if rebuild:
        logger.warning("dropping collection %s (rebuild requested)", ix["collection"])
        client.drop_collection(ix["collection"])
    elif built_with != encoder["model_key"]:
        raise ValueError(
            f"collection {ix['collection']} was built with {built_with}, "
            f"not {encoder['model_key']}; "
            "rerun with `rpa ingest --rebuild` to drop and rebuild it"
        )


def run_ingest(cfg: dict, rebuild: bool = False) -> dict:
    """Stage entry point: create the collection and ingest every chunk of the default chunker
    with the fine-tuned model's vectors (cached in data/embeddings/). Idempotent; refuses to
    mix encoders unless ``rebuild`` drops the old collection."""
    from rpa.baselines import chunk_vectors
    from rpa.generate_queries import load_default_chunks

    encoder = index_encoder(cfg)
    chunks = load_default_chunks(cfg)
    vectors = chunk_vectors(cfg, cfg["index"]["embedding_system"], chunks, encoder)
    client = get_client(cfg)
    check_encoder(client, cfg, encoder, rebuild)
    created = create_collection(client, cfg)
    encoder_record_path(cfg).write_text(json.dumps({"model": encoder["model_key"]}, indent=2))
    stats = ingest_chunks(client, chunks, vectors, cfg)
    total = client.get_collection_stats(cfg["index"]["collection"])["row_count"]
    return {
        "created": created,
        **stats,
        "rows_in_collection": int(total),
        "encoder": encoder["model"],
    }
