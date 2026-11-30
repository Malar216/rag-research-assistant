"""Case-study deck assets (Phase 10): figures, worked examples, and code snippets.

Snippets are cut from the live source (docstrings removed), so the deck always shows the code
that produced the numbers.
"""

import ast
import importlib
import inspect
import json
import logging
import textwrap

import pandas as pd

from rpa.config import resolve_path
from rpa.io_utils import read_jsonl

logger = logging.getLogger(__name__)


# ---------- code snippets ----------


def without_docstring(source: str) -> str:
    """A function's source with its docstring removed (dedented)."""
    source = textwrap.dedent(source)
    fn = ast.parse(source).body[0]
    doc = fn.body[0]
    if not (isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant)):
        return source.rstrip()
    lines = source.splitlines()
    return "\n".join(lines[: doc.lineno - 1] + lines[doc.end_lineno :]).rstrip()


def snippet_text(item: dict, cfg: dict) -> tuple[str, str]:
    """(language, code) for one configured snippet: functions of a module, or a text file."""
    if "file" in item:
        return "text", resolve_path(cfg, item["file"]).read_text().rstrip()
    module = importlib.import_module(f"rpa.{item['module']}")
    parts = [without_docstring(inspect.getsource(getattr(module, f))) for f in item["functions"]]
    return "python", "\n\n\n".join(parts)


def write_code_snippets(cfg: dict):
    """reports/code_snippets.md: the configured slide-sized snippets, in order."""
    lines = [
        "# Code snippets for the deck",
        "",
        "Cut from the source at build time (docstrings removed); see `src/rpa/`.",
    ]
    for item in cfg["deck"]["snippets"]:
        lang, code = snippet_text(item, cfg)
        where = item.get("file") or f"src/rpa/{item['module']}.py: " + ", ".join(
            f"`{f}`" for f in item["functions"]
        )
        lines += [
            "",
            f"## {item['title']}",
            "",
            f"*{where}*, {len(code.splitlines())} lines",
            "",
            f"```{lang}",
            code,
            "```",
        ]
    path = resolve_path(cfg, cfg["deck"]["snippets_file"])
    path.write_text("\n".join(lines) + "\n")
    return path


# ---------- worked examples ----------


def paper_ranks(cfg: dict) -> pd.DataFrame:
    """TEST paper-search rank of the source paper (0 = not in top 10) per query and system."""
    pq = pd.read_csv(resolve_path(cfg, cfg["eval"]["per_query_file"]), low_memory=False)
    pq = pq[(pq["mode"] == "paper_search") & (pq["split"] == "test") & (pq["subset"] == "all")]
    return pq.pivot(index="query_id", columns="system", values="rank")


def pick_examples(cfg: dict) -> list[dict]:
    """Queries where BM25 misses the source paper (not in its top 10) and the deployed system
    ranks it first: one per query style (fixed seed), ``deck.n_examples`` in total."""
    d = cfg["deck"]
    ranks = paper_ranks(cfg)
    wins = ranks[(ranks["bm25"] == 0) & (ranks[d["deployed_system"]] == 1)].index
    queries = pd.DataFrame(
        read_jsonl(
            resolve_path(cfg, cfg["paths"]["queries_dir"])
            / cfg["queries"]["eval_query_files"]["test"]
        )
    )
    cand = queries[queries["query_id"].isin(wins)]
    picks = cand.groupby("style").sample(1, random_state=cfg["seed"])
    return picks.head(d["n_examples"]).to_dict("records")


def bm25_top_papers(query: str, cfg: dict, index, chunks: pd.DataFrame, k: int = 3) -> list[str]:
    """Titles of BM25's top ``k`` papers for ``query`` (same aggregation as the evaluation)."""
    from rpa.baselines import aggregate_to_papers, bm25_search

    rows, scores = bm25_search(
        query, index, cfg["baselines"]["candidate_chunks"], cfg["eval"]["bm25_stopwords"]
    )
    hits = [
        {"paper_id": chunks["paper_id"].iloc[r], "score": s}
        for r, s in zip(rows, scores, strict=True)
    ]
    title = dict(zip(chunks["paper_id"], chunks["title"], strict=False))
    return [title[pid] for pid, _ in aggregate_to_papers(hits, k)]


def example_section(q: dict, bm25_titles: list[str], result: dict, title: str) -> list[str]:
    """Markdown for one worked example."""
    cited = any(s["paper_id"] == q["paper_id"] for s in result["sources"])
    sources = [
        f"{s['n']}. *{s['title']}*, {s['section']} `[{s['label']}]`" for s in result["sources"]
    ]
    return [
        f"## “{q['query']}”",
        "",
        f"*Style: {q['style'].replace('_', ' ')}. Source paper: **{title}** ({q['paper_id']}).*",
        "",
        "**BM25's top 3 papers** (the source paper is not in its top 10): "
        + "; ".join(f"*{t}*" for t in bm25_titles),
        "",
        f"**Full system**: the source paper ranks first; it is "
        f"{'cited' if cited else 'not cited'} in the summary.",
        "",
        "> " + result["summary"],
        "",
        *sources,
        "",
        f"*{result['timings_ms']['total'] / 1000:.1f} s end to end; "
        f"{result['dropped']} sentence(s) dropped by the citation check.*",
        "",
    ]


def write_examples(cfg: dict):
    """reports/examples.md: worked examples where BM25 misses and the full system finds."""
    from rpa.baselines import bm25_index
    from rpa.generate_queries import load_default_chunks
    from rpa.pipeline import answer_query

    chunks = load_default_chunks(cfg)
    index = bm25_index(chunks["text"].tolist(), cfg["eval"]["bm25_stopwords"])
    titles = dict(zip(chunks["paper_id"], chunks["title"], strict=False))
    lines = [
        "# Worked examples: BM25 misses, the full system finds",
        "",
        "Test research queries whose source paper BM25 does not rank in its top 10, while "
        "the deployed system (fine-tuned MiniLM + BM25 hybrid) ranks it first. Each shows "
        "the final cited summary from `rpa query`.",
        "",
    ]
    for q in pick_examples(cfg):
        result = answer_query(q["query"], cfg)
        lines += example_section(
            q, bm25_top_papers(q["query"], cfg, index, chunks), result, titles[q["paper_id"]]
        )
    path = resolve_path(cfg, cfg["deck"]["examples_file"])
    path.write_text("\n".join(lines))
    return path


# ---------- everything ----------


def build_deck_assets(cfg: dict) -> dict:
    """Stage entry point (Phase 10): figures, examples and code snippets."""
    from rpa.figures import plot_ablation, plot_latency, plot_summary_quality

    results = pd.read_csv(resolve_path(cfg, cfg["eval"]["results_file"]))
    summaries = read_jsonl(resolve_path(cfg, cfg["judge"]["results_jsonl"]))
    perf = json.loads(resolve_path(cfg, cfg["perf"]["json_file"]).read_text())
    out = {
        "ablation": plot_ablation(results, cfg),
        "summary_quality": plot_summary_quality(summaries, cfg),
        "latency": plot_latency(perf, cfg),
        "snippets": write_code_snippets(cfg),
        "examples": write_examples(cfg),
    }
    return {k: str(v) for k, v in out.items()}
