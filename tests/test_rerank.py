"""Reranker: ordering by cross-encoder score and the per-paper cap (fake model, no download)."""

from types import SimpleNamespace

from rpa.rerank import cap_per_paper, rerank


def passages():
    # paper A has 4 strong passages, B and C one each
    texts = {"A1": 0.9, "A2": 0.8, "A3": 0.7, "A4": 0.6, "B1": 0.5, "C1": 0.4}
    return [{"chunk_id": k, "paper_id": k[0], "chunk_text": k} for k in reversed(texts)], texts


def fake_model(scores):
    return SimpleNamespace(predict=lambda pairs, **kw: [scores[p[1]] for p in pairs])


def test_rerank_sorts_by_cross_encoder_score_uncapped():
    ps, scores = passages()
    out = rerank(fake_model(scores), "q", ps)
    assert [p["chunk_id"] for p in out] == ["A1", "A2", "A3", "A4", "B1", "C1"]
    assert abs(out[0]["rerank_score"] - 0.9) < 1e-6  # float32 scores


def test_rerank_top_k_applies_per_paper_cap():
    ps, scores = passages()
    out = rerank(fake_model(scores), "q", ps, top_k=4, max_per_paper=3)
    assert [p["chunk_id"] for p in out] == ["A1", "A2", "A3", "B1"]  # A4 skipped by the cap


def test_cap_per_paper_keeps_order_and_handles_short_lists():
    ps, _ = passages()
    assert [p["chunk_id"] for p in cap_per_paper(ps, 8, 1)] == ["C1", "B1", "A4"]
    assert cap_per_paper([], 8, 3) == []
