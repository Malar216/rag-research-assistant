"""Phase 9 scaling arithmetic and the scaling report."""

from rpa.scaling import fmt_duration, render_scaling, scale_row

PERF = {
    "corpus": {"papers": 1000, "chunks": 25000},
    "chunking": {"papers_per_min": 600.0},
    "embedding": {"chunks_per_s": 250.0},
    "ingest": {"rows_per_s": 5000.0},
    "retrieval_ms": {"hybrid_search": {"p50": 50.0, "p95": 80.0}},
}


def test_fmt_duration_units():
    assert [fmt_duration(s) for s in (42, 450, 3 * 3600, 5 * 86400)] == [
        "42 s",
        "7.5 min",
        "3.0 h",
        "5.0 days",
    ]


def test_scale_row_is_linear_in_papers(cfg, monkeypatch):
    monkeypatch.setattr("rpa.scaling.index_bytes_per_chunk", lambda perf, cfg: 4000.0)
    row = scale_row(100_000, PERF, cfg)
    assert row["Chunks"] == "2.50 M"  # 25 chunks per paper
    assert row["Embedding (this Mac)"] == "2.8 h"  # 2.5M / 250 per s = 10,000 s
    assert row["Exact hybrid search p50"] == "5.0 s"  # 50 ms x 100
    assert row["Vectors (float32)"] == f"{2.5e6 * cfg['index']['dim'] * 4 / 1e9:.1f} GB"


def test_scaling_report_names_the_swaps_and_personalization(cfg, monkeypatch):
    monkeypatch.setattr("rpa.scaling.index_bytes_per_chunk", lambda perf, cfg: 4000.0)
    text = render_scaling(PERF, cfg)
    assert "HNSW" in text and "`llm.py` only" in text and "personalization" in text.lower()
