"""Baseline search functions and the Phase 4 metrics on toy data with known answers."""

import numpy as np
import pandas as pd
import pytest

from rpa.baselines import (
    aggregate_to_papers,
    bm25_index,
    bm25_search,
    dense_search_exact,
    flat_index,
)
from rpa.embed import specter2_text
from rpa.evaluate import paper_metrics, ranx_per_query, summarize_mode, upsert_results


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_dense_search_exact_matches_brute_force():
    rng = np.random.default_rng(0)
    vecs = unit(rng.normal(size=(200, 16)))
    q = unit(rng.normal(size=16))
    rows, scores = dense_search_exact(q, flat_index(vecs), 10)
    expected = np.argsort(-(vecs @ q))[:10]
    assert list(rows) == list(expected)
    assert np.allclose(scores, (vecs @ q)[expected], atol=1e-5)


def test_bm25_search_ranks_the_matching_text_first():
    texts = ["neural machine translation", "speech recognition with transducers", "parsing trees"]
    rows, scores = bm25_search("speech transducers", bm25_index(texts), 3)
    assert rows[0] == 1 and scores[0] > 0
    assert len(bm25_search("the of and", bm25_index(texts), 3)[0]) == 0  # stopwords only


def test_aggregate_to_papers_uses_max_chunk_score():
    hits = [
        {"paper_id": "A", "score": 0.5},
        {"paper_id": "B", "score": 0.9},
        {"paper_id": "A", "score": 0.95},
        {"paper_id": "C", "score": 0.1},
    ]
    assert aggregate_to_papers(hits) == [("A", 0.95), ("B", 0.9), ("C", 0.1)]
    assert aggregate_to_papers(hits, k=2) == [("A", 0.95), ("B", 0.9)]


def test_ranx_metrics_on_known_ranks(cfg):
    # relevant paper at rank 1, rank 2, rank 4, and missing
    qrels = {q: {"R": 1} for q in ("q1", "q2", "q4", "qx")}
    run = {
        "q1": {"R": 3.0, "X": 2.0},
        "q2": {"X": 3.0, "R": 2.0},
        "q4": {"X": 4.0, "Y": 3.0, "Z": 2.0, "R": 1.0},
        "qx": {"__none__": 0.0},
    }
    df = ranx_per_query(qrels, run, paper_metrics(cfg))
    assert df.loc[["q1", "q2", "q4", "qx"], "recall@10"].tolist() == [1, 1, 1, 0]
    assert df.loc[["q1", "q2", "q4", "qx"], "mrr@10"].tolist() == pytest.approx([1, 0.5, 0.25, 0])
    assert df.loc["q2", "ndcg@10"] == pytest.approx(1 / np.log2(3))
    assert df.loc["q4", "ndcg@10"] == pytest.approx(1 / np.log2(5))


def test_summarize_mode_reports_ci_and_latency(cfg):
    per_q = pd.DataFrame({"recall@10": [1, 0, 1, 1], "latency_ms": [1.0, 2.0, 3.0, 100.0]})
    out = summarize_mode(per_q, ["recall@10"], cfg)
    assert out["n"] == 4 and out["recall@10"] == 0.75
    assert out["recall@10_low"] <= 0.75 <= out["recall@10_high"]
    assert out["latency_p50_ms"] == 2.5 and out["latency_p95_ms"] > 50


def test_upsert_results_replaces_same_key(tmp_path):
    path = tmp_path / "results.csv"
    key = {"system": "bm25", "mode": "paper_search", "split": "test", "subset": "all"}
    upsert_results([{**key, "recall@10": 0.1}], path)
    upsert_results([{**key, "system": "minilm", "recall@10": 0.2}], path)
    out = upsert_results([{**key, "recall@10": 0.3}], path)
    assert len(out) == 2 and out.set_index("system").loc["bm25", "recall@10"] == 0.3


def test_specter2_text_uses_title_sep_body():
    assert specter2_text("Title\nbody text", "[SEP]") == "Title[SEP]body text"
    assert specter2_text("Title only", "[SEP]") == "Title only"


def test_zero_adapter_leaves_bert_unchanged_and_nonzero_changes_it():
    import torch
    from transformers import BertConfig, BertModel

    from rpa.embed import attach_bottleneck_adapter

    torch.manual_seed(0)
    cfg = BertConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        vocab_size=100,
    )
    plain = BertModel(cfg, add_pooling_layer=False).eval()
    ids = torch.tensor([[1, 5, 7, 2]])
    before = plain(input_ids=ids).last_hidden_state

    def weights(scale):  # random (not uniform: LayerNorm outputs sum to ~0)
        g = torch.Generator().manual_seed(1)
        return {
            i: {
                "down_w": scale * torch.randn(2, 32, generator=g),
                "down_b": torch.zeros(2),
                "up_w": scale * torch.randn(32, 2, generator=g),
                "up_b": torch.zeros(32),
            }
            for i in range(2)
        }

    zero = attach_bottleneck_adapter(BertModel(cfg, add_pooling_layer=False).eval(), weights(0.0))
    zero.load_state_dict(plain.state_dict(), strict=False)
    assert torch.allclose(zero(input_ids=ids).last_hidden_state, before, atol=1e-6)
    some = attach_bottleneck_adapter(BertModel(cfg, add_pooling_layer=False).eval(), weights(0.1))
    some.load_state_dict(plain.state_dict(), strict=False)
    assert not torch.allclose(some(input_ids=ids).last_hidden_state, before, atol=1e-4)


def test_model_key_is_location_independent():
    from rpa.embed import model_key

    a = "/Users/x/RAG/models/minilm-ft/run1/checkpoint-378"
    b = "/tmp/clone/models/minilm-ft/run1/checkpoint-378"
    assert model_key(a) == model_key(b) == "models/minilm-ft/run1/checkpoint-378"
    assert (
        model_key("sentence-transformers/all-MiniLM-L6-v2")
        == "sentence-transformers/all-MiniLM-L6-v2"
    )
