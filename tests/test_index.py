"""Milvus index on a throwaway Milvus Lite file: schema, idempotent ingest, known answers."""

import copy

import numpy as np
import pandas as pd
import pytest

from rpa.index import connect, create_collection, get_client, ingest_chunks, search_index

TEXTS = [
    "Paper A\nspeech recognition with recurrent transducers",
    "Paper A\nneural machine translation with attention",
    "Paper B\ndependency parsing with graph networks",
    "Paper B\nsentiment analysis of product reviews",
    "Paper C\nnamed entity recognition in clinical notes",
]


@pytest.fixture
def toy(cfg, tmp_path):
    cfg = copy.deepcopy(cfg)
    cfg["index"].update(
        uri=str(tmp_path / "toy.db"),
        collection="toy",
        dim=8,
        candidates_per_leg=5,
        top_k=5,
        ingest_batch_size=2,
    )
    chunks = pd.DataFrame(
        {
            "uid": [f"{p}:c000{i}" for p, i in zip("AABBC", [0, 1, 0, 1, 0], strict=True)],
            "paper_id": list("AABBC"),
            "split": "test",
            "section": "Method",
            "position": [0, 1, 0, 1, 0],
            "title": [t.split("\n")[0] for t in TEXTS],
            "text": TEXTS,
            "chunker_version": "toy-v1",
        }
    )
    vecs = np.eye(5, 8, dtype=np.float32)  # chunk i points along axis i
    client = get_client(cfg)
    yield cfg, client, chunks, vecs
    client.close()
    connect.cache_clear()


def test_schema_has_flat_dense_and_bm25_sparse(toy):
    cfg, client, _, _ = toy
    assert create_collection(client, cfg) is True
    assert create_collection(client, cfg) is False  # already there
    fields = {f["name"] for f in client.describe_collection("toy")["fields"]}
    assert {"chunk_id", "paper_id", "section", "title", "chunk_text", "dense", "sparse"} <= fields
    dense = client.describe_index("toy", "dense")
    assert dense["index_type"] == "FLAT" and dense["metric_type"] == "COSINE"
    assert client.describe_index("toy", "sparse")["metric_type"] == "BM25"


def test_reingest_is_idempotent(toy):
    cfg, client, chunks, vecs = toy
    create_collection(client, cfg)
    assert ingest_chunks(client, chunks.head(3), vecs[:3], cfg)["inserted"] == 3
    again = ingest_chunks(client, chunks, vecs, cfg)  # resumes: only the 2 missing rows
    assert again == {**again, "inserted": 2, "skipped": 3}
    assert client.get_collection_stats("toy")["row_count"] == 5


def test_known_answer_queries(toy):
    cfg, client, chunks, vecs = toy
    create_collection(client, cfg)
    ingest_chunks(client, chunks, vecs, cfg)
    q_vec = vecs[2]  # dense answer: chunk B:c0000
    assert search_index(client, "dense", "", q_vec, cfg, 3)[0]["chunk_id"] == "B:c0000"
    bm25 = search_index(client, "bm25", "clinical entity recognition", None, cfg, 3)
    assert bm25[0]["chunk_id"] == "C:c0000" and bm25[0]["score"] > 0  # sign flipped
    hybrid = search_index(client, "hybrid", "dependency parsing graph", q_vec, cfg, 3)
    assert hybrid[0]["chunk_id"] == "B:c0000"  # top of both legs
    inside = search_index(client, "hybrid", "parsing", q_vec, cfg, 5, filter='paper_id == "A"')
    assert {h["paper_id"] for h in inside} == {"A"}
    assert hybrid[0]["title"] == "Paper B" and hybrid[0]["chunk_text"].startswith("Paper B\n")


def test_reopened_collection_is_searchable(toy):
    cfg, client, chunks, vecs = toy
    create_collection(client, cfg)
    ingest_chunks(client, chunks, vecs, cfg)
    client.close()
    connect.cache_clear()  # a real reopen: new process / new connection
    reopened = get_client(cfg)
    assert search_index(reopened, "dense", "", vecs[4], cfg, 1)[0]["chunk_id"] == "C:c0000"
    assert ingest_chunks(reopened, chunks, vecs, cfg)["skipped"] == 5
    reopened.close()


def test_client_is_reused(toy):
    cfg, client, _, _ = toy
    assert get_client(cfg) is client  # one connection per URI
