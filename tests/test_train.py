"""Hard-negative mining, the false-negative filter, triplet table and paper-unique batches."""

from types import SimpleNamespace

import pandas as pd
import pytest

from rpa.baselines import bm25_index
from rpa.train import bm25_candidates, drop_false_negatives, paper_unique_sampler, triplet_table


def toy_chunks():
    rows = [
        ("A", "Method", "A:c0", ["s1p0"], "speech recognition transducer encoder"),
        ("A", "Method", "A:c1", ["s1p1"], "speech recognition transducer decoder"),
        ("A", "Results", "A:c2", ["s2p0"], "speech recognition transducer results"),
        ("A", "Intro", "A:c3", ["s0p0"], "speech recognition transducer intro"),
        ("B", "Method", "B:c0", ["s1p0"], "speech recognition transducer baseline"),
        ("C", "Method", "C:c0", ["s1p0"], "parsing with trees"),
    ]
    return pd.DataFrame(
        [
            {"paper_id": p, "section_raw": s, "uid": u, "para_ids": pi, "text": t, "split": "train"}
            for p, s, u, pi, t in rows
        ]
    )


def test_candidates_drop_positive_same_section_and_other_evidence(cfg):
    chunks = toy_chunks()
    index = bm25_index(chunks["text"].tolist())
    pos = chunks.iloc[0]
    uids = lambda rows: set(chunks.iloc[rows]["uid"])  # noqa: E731
    got = uids(bm25_candidates("speech recognition transducer", index, chunks, pos, cfg))
    assert got == {"A:c2", "A:c3", "B:c0"}  # positive + same-section A:c1 removed; C:c0 no match
    guarded = bm25_candidates("speech recognition transducer", index, chunks, pos, cfg, {"s2p0"})
    assert uids(guarded) == {"A:c3", "B:c0"}  # A:c2 covers another evidence paragraph


def test_false_negative_filter_drops_negatives_scored_above_positive():
    reranker = SimpleNamespace(predict=lambda pairs: [0.5, 0.9, 0.2, 0.5][: len(pairs)])
    assert drop_false_negatives("q", "pos", ["n1", "n2", "n3"], reranker) == [False, True, True]


def test_triplet_table_needs_full_negatives_and_train_papers():
    chunks = toy_chunks()
    base = {"pair_id": "x", "query": "q", "paper_id": "A", "positive_uid": "A:c0"}
    good = {**base, "negative_uids": ["A:c2", "B:c0"], "negative_paper_ids": ["A", "B"]}
    short = {**base, "pair_id": "y", "negative_uids": ["B:c0"], "negative_paper_ids": ["B"]}
    table = triplet_table([good, short], chunks, n_neg=2)
    assert list(table.columns) == ["anchor", "positive", "negative_1", "negative_2", "paper_id"]
    assert len(table) == 1
    leaked = chunks.assign(split=lambda d: d["split"].where(d["paper_id"] != "B", "test"))
    with pytest.raises(ValueError):
        triplet_table([good], leaked, n_neg=2)


def test_batches_never_repeat_a_paper():
    from datasets import Dataset

    papers = [f"P{i % 7}" for i in range(70)]
    data = Dataset.from_dict(
        {"anchor": [f"q{i}" for i in range(70)], "positive": [f"p{i}" for i in range(70)]}
    )
    sampler = paper_unique_sampler(papers)(data, batch_size=5, drop_last=False, seed=0)
    batches = list(sampler)
    assert sum(len(b) for b in batches) == 70
    assert all(len({papers[i] for i in b}) == len(b) for b in batches)


def test_sampler_pickles_for_checkpoints():
    import pickle

    assert pickle.loads(pickle.dumps(paper_unique_sampler(["A", "B"]))).keywords["paper_ids"] == [
        "A",
        "B",
    ]


def test_checkpoint_selection_and_curve(cfg, tmp_path):
    import copy
    import json
    import os

    from rpa.figures import plot_training_curve
    from rpa.train import checkpoint_epochs, select_best_checkpoint

    cfg = copy.deepcopy(cfg)
    cfg["training"]["best_link"] = str(tmp_path / "best")
    cfg["training"]["figure"] = str(tmp_path / "curve.png")
    run = tmp_path / "run"
    for step, epoch in ((126, 1.0), (252, 2.0), (378, 3.0)):
        (run / f"checkpoint-{step}").mkdir(parents=True)
        (run / f"checkpoint-{step}" / "trainer_state.json").write_text(json.dumps({"epoch": epoch}))
    assert [e for e, _ in checkpoint_epochs(run)] == [1.0, 2.0, 3.0]
    history = pd.DataFrame(
        [
            {
                "epoch": e,
                "checkpoint": f"checkpoint-{s}",
                "mode": m,
                "recall@10": r,
                "evidence_recall@3": r,
            }
            for (e, s, r) in ((1.0, 126, 0.80), (2.0, 252, 0.83), (3.0, 378, 0.83))
            for m in ("paper_search", "passage_retrieval")
        ]
    )
    best = select_best_checkpoint(cfg, history, run)
    assert best.name == "checkpoint-252"  # tie with epoch 3 -> earlier epoch
    assert (tmp_path / "best").resolve() == best.resolve()
    assert not os.readlink(tmp_path / "best").startswith("/")  # relative: survives a move
    results = pd.DataFrame(
        [
            {
                "system": "minilm",
                "split": "validation",
                "subset": "all",
                "mode": m,
                "recall@10": 0.79,
                "evidence_recall@3": 0.61,
            }
            for m in ("paper_search", "passage_retrieval")
        ]
    )
    log = [{"step": 10, "loss": 2.0}, {"step": 20, "loss": 1.5}]
    assert plot_training_curve(log, history, results, cfg).exists()
