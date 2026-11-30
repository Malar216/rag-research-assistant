"""End-to-end: `rpa search` and `rpa query` on fixed queries against the real index.

Marked slow (run with `pytest -m slow`). Skipped when the Milvus index has not been built;
the LLM test is also skipped when Ollama is not running or the summarizer is not installed.
"""

import json
import urllib.request

import pytest
from typer.testing import CliRunner

from rpa.cli import app
from rpa.config import load_config, resolve_path

pytestmark = pytest.mark.slow

CFG = load_config(env={})
# Fixed query with a known answer paper in the corpus (Zoph et al. 2016, arXiv 1604.02201).
QUERY = "How does transfer learning help low-resource neural machine translation?"
KNOWN_PAPER = "1604.02201"


def index_built() -> bool:
    return (
        resolve_path(CFG, CFG["paths"]["index_dir"]) / f"{CFG['index']['collection']}.encoder.json"
    ).exists()


def ollama_has(model: str) -> bool:
    try:
        with urllib.request.urlopen(f"{CFG['llm']['host']}/api/tags", timeout=2) as r:
            return any(m["name"] == model for m in json.load(r)["models"])
    except OSError:
        return False


needs_index = pytest.mark.skipif(not index_built(), reason="Milvus index not built (rpa ingest)")
needs_llm = pytest.mark.skipif(
    not ollama_has(CFG["llm"]["summarizer_model"]),
    reason="Ollama or the summarizer is not available",
)


@needs_index
def test_rpa_search_prints_ranked_passages_with_the_known_paper():
    result = CliRunner().invoke(app, ["search", QUERY])
    assert result.exit_code == 0, result.output
    assert " 1. [" in result.output and f"[{KNOWN_PAPER}:c" in result.output
    assert f"{CFG['rerank']['top_k']} passages" in result.output


@needs_index
def test_search_hands_off_top_k_with_per_paper_cap():
    from rpa.pipeline import search_passages

    passages = search_passages(QUERY, CFG)["passages"]
    per_paper = {}
    for p in passages:
        per_paper[p["paper_id"]] = per_paper.get(p["paper_id"], 0) + 1
    assert len(passages) == CFG["rerank"]["top_k"]
    assert max(per_paper.values()) <= CFG["rerank"]["max_per_paper"]


@needs_index
@needs_llm
def test_rpa_query_returns_a_cited_summary_from_retrieved_passages():
    from rpa.pipeline import answer_query

    out = answer_query(QUERY, CFG)
    retrieved = {p["chunk_id"] for p in out["passages"]}
    assert out["citations"] and set(out["citations"]) <= retrieved  # cite, don't invent
    assert not out["flagged"] and not out["no_answer"]
    assert any(s["paper_id"] == KNOWN_PAPER for s in out["sources"])
    cli = CliRunner().invoke(app, ["query", QUERY])
    assert cli.exit_code == 0 and "Sources" in cli.output and "[1]" in cli.output
