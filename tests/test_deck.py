"""Phase 9-10 helpers: scaling arithmetic, snippet extraction, deck figures on toy data."""

import copy

import pandas as pd

from rpa.deck import snippet_text, without_docstring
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


def test_snippets_drop_docstrings_and_read_files(cfg):
    src = 'def f(x):\n    """Doc\n    more."""\n    return x\n'
    assert without_docstring(src) == "def f(x):\n    return x"
    lang, code = snippet_text({"module": "rerank", "functions": ["cap_per_paper"]}, cfg)
    assert lang == "python" and code.startswith("def cap_per_paper") and '"""' not in code
    assert snippet_text({"file": cfg["summarize"]["prompt_file"]}, cfg)[0] == "text"


def test_deck_figures_render_from_toy_results(cfg, tmp_path):
    from rpa.figures import plot_ablation, plot_latency, plot_summary_quality

    cfg = copy.deepcopy(cfg)
    cfg["paths"]["figures_dir"] = str(tmp_path)
    rows = [
        {
            "system": s["system"],
            "split": "test",
            "subset": "all",
            "mode": mode,
            m: 0.5,
            f"{m}_low": 0.45,
            f"{m}_high": 0.55,
        }
        for s in cfg["eval"]["ablation"]["steps"]
        for mode, m in (("paper_search", "recall@10"), ("passage_retrieval", "evidence_recall@3"))
    ]
    assert plot_ablation(pd.DataFrame(rows), cfg).exists()
    summaries = [
        {"style": st, "faithfulness": 0.9, "citation_accuracy": 0.8, "relevance": r}
        for st, r in (("keyword_query", 5), ("natural_question", 4), ("concept_paraphrase", 1))
    ]
    assert plot_summary_quality(summaries, cfg).exists()
    perf = {
        "end_to_end_s": {
            "queries": 3,
            "embed": {"p50": 0.3, "p95": 0.4},
            "summarize": {"p50": 20.0, "p95": 25.0},
            "total": {"p50": 21, "p95": 26},
        }
    }
    assert plot_latency(perf, cfg).exists()
