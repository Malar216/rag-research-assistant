"""Metric tests on toy inputs with known answers."""

import numpy as np
import pandas as pd

from rpa.evaluate import (
    bootstrap_ci,
    covers,
    hits_at_k,
    paired_diff_ci,
    passage_retrieval_run,
    rank_parents,
    recommend_chunker,
    span_hit_at_k,
)


def test_covers_paragraph_and_section_targets():
    assert covers(["s1p0", "s1p1"], {"s1p1"})
    assert not covers(["s1p0"], {"s2p0"})
    assert covers(["s2p4"], {"s2"})  # heading evidence in "section" mode
    assert not covers(["abs", "cap0"], {"s0p0"})


def test_rank_parents_uses_best_child_score():
    scores = np.array([0.1, 0.9, 0.5, 0.8])
    assert rank_parents(scores, ["p0", "p1", "p0", "p2"]) == ["p1", "p2", "p0"]


def test_hits_at_k():
    cover = {"p0": ["s0p0"], "p1": ["s1p0"], "p2": ["s2p0"]}
    assert hits_at_k(["p1", "p2", "p0"], cover, {"s0p0"}, [1, 3, 5]) == {1: 0, 3: 1, 5: 1}
    assert hits_at_k(["p1"], cover, {"s9p9"}, [1]) == {1: 0}


def test_span_hit_normalizes_whitespace_and_case():
    texts = {"p0": "We use a  BiLSTM\nencoder."}
    assert span_hit_at_k(["p0"], texts, ["a bilstm encoder"], 1) == 1
    assert span_hit_at_k(["p0"], texts, ["transformer"], 1) == 0


def test_bootstrap_ci():
    mean, lo, hi = bootstrap_ci([1, 1, 1, 1])
    assert mean == lo == hi == 1.0
    mean, lo, hi = bootstrap_ci([0, 1] * 200, n_samples=500)
    assert mean == 0.5 and lo < 0.5 < hi and hi - lo < 0.15
    assert paired_diff_ci([1, 1, 0], [1, 1, 0])[:3] == (0.0, 0.0, 0.0)


def test_recommend_ties_go_to_fewer_parents(cfg):
    cfg["eval"]["bootstrap_samples"] = 200
    rng = np.random.default_rng(0)
    base = rng.integers(0, 2, 300)
    rows = []
    for v, hits in {"big": base, "small": base, "bad": np.zeros(300, int)}.items():
        rows += [
            {"question_id": i, "variant": v, "model": "minilm", "hit@3": h}
            for i, h in enumerate(hits)
        ]
    stats = {
        "big": {"parents_per_paper": 20, "chunks_per_paper": 20},
        "small": {"parents_per_paper": 80, "chunks_per_paper": 80},
        "bad": {"parents_per_paper": 5, "chunks_per_paper": 5},
    }
    rule = {"model": "minilm", "metric": "hit@3"}
    choice, table = recommend_chunker(pd.DataFrame(rows), stats, cfg, rule)
    assert choice == "big"  # ties with "small", fewer parents; "bad" is clearly worse
    assert not table.set_index("variant").loc["bad", "tied_with_best"]


def test_passage_retrieval_run_bm25_finds_evidence(cfg):
    chunks = pd.DataFrame(
        {
            "paper_id": ["p1"] * 3,
            "chunk_id": ["c0", "c1", "c2"],
            "parent_id": ["c0", "c1", "c2"],
            "text": ["we study parsing", "a bilstm trained on squad data", "results table"],
        }
    )
    parents = chunks.assign(para_ids=[["s0p0"], ["s1p0"], ["s2p0"]], n_tokens=[3, 6, 2])
    questions = pd.DataFrame(
        [
            {
                "question_id": "q1",
                "paper_id": "p1",
                "question": "Which model is trained on SQuAD?",
                "evidence_para_ids": ["s1p0"],
                "evidence_section_ids": [],
                "highlighted_evidence": ["bilstm"],
            }
        ]
    )
    run = passage_retrieval_run(questions, chunks, parents, "bm25", cfg)
    assert (
        run.loc[0, "hit@1"] == 1 and run.loc[0, "span@3"] == 1 and run.loc[0, "span_findable"] == 1
    )


def test_recommend_second_tiebreak_is_fewer_children(cfg):
    cfg["eval"]["bootstrap_samples"] = 200
    hits = np.random.default_rng(1).integers(0, 2, 200)
    rows = [
        {"question_id": i, "variant": v, "model": "minilm", "hit@3": h}
        for v in ("pc-small-children", "pc-big-children")
        for i, h in enumerate(hits)
    ]
    stats = {
        "pc-small-children": {"parents_per_paper": 26, "chunks_per_paper": 85},
        "pc-big-children": {"parents_per_paper": 26, "chunks_per_paper": 51},
    }
    choice, _ = recommend_chunker(
        pd.DataFrame(rows), stats, cfg, {"model": "minilm", "metric": "hit@3"}
    )
    assert choice == "pc-big-children"
