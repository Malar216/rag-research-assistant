"""Typer CLI. Each command is a thin wrapper over one library function.

Offline stages run in this order (``rpa build-all`` will chain them in Phase 11):
load-data -> eda -> chunk -> compare-chunkers -> generate-queries -> baselines
-> mine-negatives -> train -> ingest. Online: search, query. Evaluation: eval.
"""

import logging
from pathlib import Path
from typing import Annotated

import typer

from rpa.config import apply_cache_env, load_config

app = typer.Typer(
    help="Research assistant POC: query -> hybrid retrieval -> rerank -> cited summary.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", "-c", help="Config YAML (default: configs/config.yaml).")
]


@app.callback()
def main(ctx: typer.Context, config: ConfigOpt = None) -> None:
    """Load the config once and share it with every command via ``ctx.obj``."""
    cfg = load_config(config)
    logging.basicConfig(
        level=cfg.get("log_level", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for noisy in ("httpx", "httpx2", "huggingface_hub", "datasets", "bm25s", "milvus_lite"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("grpc._server").setLevel(logging.CRITICAL)  # Milvus Lite: optional RPCs

    apply_cache_env(cfg)
    ctx.obj = cfg


def not_implemented(phase: int) -> None:
    """Exit with a clear message for a command that a later phase will build."""
    typer.echo(f"Not implemented yet (Phase {phase}).", err=True)
    raise typer.Exit(code=2)


# ---------- Offline stages ----------


@app.command("load-data")
def load_data_cmd(
    ctx: typer.Context,
    force: Annotated[bool, typer.Option(help="Rebuild even if outputs exist.")] = False,
) -> None:
    """Phase 1: download QASPER and write papers/questions Parquet."""
    from rpa.load_data import build_corpus

    papers_path, questions_path = build_corpus(ctx.obj, force=force)
    typer.echo(f"papers: {papers_path}\nquestions: {questions_path}")


@app.command("eda")
def eda_cmd(ctx: typer.Context) -> None:
    """Phase 1: write reports/eda.md and figures."""
    from rpa.eda import run_eda

    typer.echo(f"report: {run_eda(ctx.obj)}")


@app.command("chunk")
def chunk_cmd(
    ctx: typer.Context,
    variant: Annotated[
        list[str] | None, typer.Option(help="Variant name(s) from config; default: all.")
    ] = None,
    force: Annotated[bool, typer.Option(help="Re-chunk even if up to date.")] = False,
) -> None:
    """Phase 2: chunk the corpus with every configured chunker variant."""
    from rpa.chunk import run_chunking

    for name, st in run_chunking(ctx.obj, variant, force).items():
        typer.echo(
            f"{name:30s} {st['chunks']:7,} chunks ({st['chunks_per_paper']:.1f}/paper), "
            f"{st['parents_per_paper']:.1f} parents/paper, "
            f"chunk tokens p50 {st['chunk_tokens']['p50']} max {st['chunk_tokens']['max']}"
        )


@app.command("compare-chunkers")
def compare_chunkers_cmd(ctx: typer.Context) -> None:
    """Phase 2: evidence Recall@1/3/5 per chunker x model, with CIs."""
    from rpa.evaluate import run_chunking_comparison

    typer.echo(f"report: {run_chunking_comparison(ctx.obj)}")


@app.command("generate-queries")
def generate_queries_cmd(
    ctx: typer.Context,
    dry_run: Annotated[
        bool, typer.Option("--dry-run/--full", help="Small sample (default) or the full run.")
    ] = True,
) -> None:
    """Phase 3: synthetic train questions, test research queries, human pairs (resumable)."""
    import json

    from rpa.generate_queries import run_queries

    typer.echo(json.dumps(run_queries(ctx.obj, dry_run=dry_run), indent=2))


@app.command("baselines")
def baselines_cmd(
    ctx: typer.Context,
    split: Annotated[
        list[str] | None, typer.Option(help="Split(s); default: baselines.splits in order.")
    ] = None,
    system: Annotated[
        list[str] | None, typer.Option(help="System(s); default: all baselines.systems.")
    ] = None,
) -> None:
    """Phase 4: BM25, MiniLM, SPECTER2, BGE-base on paper search + passage retrieval (exact)."""
    from rpa.evaluate import run_baselines

    typer.echo(f"Report: {run_baselines(ctx.obj, splits=split, systems=system)}")


@app.command("mine-negatives")
def mine_negatives_cmd(ctx: typer.Context) -> None:
    """Phase 5: BM25 hard negatives from TRAIN papers (resumable)."""
    import json

    from rpa.train import mine_hard_negatives

    typer.echo(json.dumps(mine_hard_negatives(ctx.obj), indent=2))


@app.command("train")
def train_cmd(
    ctx: typer.Context,
    run_id: Annotated[
        str | None, typer.Option(help="Resume this run (models/minilm-ft/<id>).")
    ] = None,
    benchmark: Annotated[
        int | None, typer.Option(help="Only time this many steps and project the full run.")
    ] = None,
    force: Annotated[
        bool, typer.Option(help="Train again even if the best model matches the config.")
    ] = False,
) -> None:
    """Phase 5: fine-tune MiniLM (MNRL), pick the best epoch on VALIDATION, evaluate on TEST."""
    import json

    from rpa.train import run_training

    typer.echo(json.dumps(run_training(ctx.obj, run_id, benchmark, force), indent=2))


@app.command("ingest")
def ingest_cmd(
    ctx: typer.Context,
    rebuild: Annotated[
        bool, typer.Option(help="Drop the collection first (needed after the encoder changes).")
    ] = False,
) -> None:
    """Phase 6: embed chunks with the fine-tuned model and load them into Milvus (idempotent)."""
    import json

    from rpa.index import run_ingest

    typer.echo(json.dumps(run_ingest(ctx.obj, rebuild), indent=2))


@app.command("build-all")
def build_all_cmd(
    ctx: typer.Context,
    only: Annotated[list[str] | None, typer.Option(help="Run only these stages.")] = None,
) -> None:
    """Every offline stage in order (load-data → chunk → generate-queries → mine-negatives →
    train → ingest), skipping finished work."""
    import json

    from rpa.build import build_all

    typer.echo(json.dumps(build_all(ctx.obj, only), indent=2))


# ---------- Online + evaluation ----------


@app.command("search")
def search_cmd(
    ctx: typer.Context,
    question: Annotated[str, typer.Argument(help="Research question.")],
    rerank: Annotated[
        bool | None,
        typer.Option(
            "--rerank/--no-rerank",
            help="Cross-encoder reranking; default: config rerank.enabled (currently off).",
        ),
    ] = None,
) -> None:
    """Retrieve passages only (no LLM): hybrid search, top 8 with at most 3 per paper."""
    from rpa.pipeline import search_passages

    cfg = ctx.obj
    result = search_passages(question, cfg, rerank_passages=rerank)
    for line in format_passages(result["passages"][: cfg["search"]["print_k"]], cfg):
        typer.echo(line)
    timings = ", ".join(f"{k} {v:.0f} ms" for k, v in result["timings_ms"].items())
    typer.echo(f"\n{len(result['passages'])} passages ({timings})")


def format_passages(passages: list[dict], cfg: dict) -> list[str]:
    """Printable lines: rank, score, [paper_id:chunk_id], title, section, then a snippet."""
    width, lines = cfg["search"]["snippet_chars"], []
    for i, p in enumerate(passages, 1):
        body = p["chunk_text"].split("\n", 1)[-1].replace("\n", " ")
        snippet = body[:width] + ("…" if len(body) > width else "")
        lines += [
            f"{i:>2}. [{p['chunk_id']}]  "
            + (f"rerank {p['rerank_score']:.2f}  " if "rerank_score" in p else "")
            + f"hybrid {p['score']:.4f}",
            f"    {p['title']}  —  {p['section']}",
            f"    {snippet}",
        ]
    return lines


@app.command("query")
def query_cmd(
    ctx: typer.Context,
    question: Annotated[str, typer.Argument(help="Research question.")],
) -> None:
    """Full flow: hybrid search, top 8 passages, cited summary, citation check."""
    from rpa.pipeline import answer_query

    cfg = ctx.obj
    result = answer_query(question, cfg)
    for line in format_answer(result, cfg):
        typer.echo(line)


def format_answer(result: dict, cfg: dict) -> list[str]:
    """The checked summary with labels shown as [n], then the numbered sources and timings."""
    import re

    number = {s["label"]: s["n"] for s in result["sources"]}
    text = result["summary"]
    for label, n in number.items():
        text = text.replace(label, str(n))
    text = re.sub(r"\]\s*\[", "][", text)
    lines = ["", text, ""]
    if result["flagged"]:
        lines.append(f"(flagged: {result['dropped']} sentence(s) dropped by the citation check)")
    lines.append("Sources")
    for s in result["sources"]:
        lines += [
            f"[{s['n']}] {s['title']} — {s['section']}  [{s['label']}]",
            f"    {s['snippet']}",
        ]
    timings = ", ".join(f"{k} {v / 1000:.1f}s" for k, v in result["timings_ms"].items())
    return [*lines, "", f"({timings})"]


@app.command("eval")
def eval_cmd(
    ctx: typer.Context,
    stage: Annotated[
        str,
        typer.Option(help="eda | chunking | baselines | index | rerank | summary."),
    ] = "index",
    all_: Annotated[bool, typer.Option("--all", help="Run every evaluation.")] = False,
) -> None:
    """Run evaluations and write reports (results.csv + Markdown)."""
    import json

    from rpa.eda import run_eda
    from rpa.evaluate import (
        run_baselines,
        run_chunking_comparison,
        run_index_eval,
        run_rerank_eval,
        run_summary_eval,
    )

    runners = {
        "eda": run_eda,
        "chunking": run_chunking_comparison,
        "baselines": run_baselines,
        "index": run_index_eval,
        "rerank": run_rerank_eval,
        "summary": run_summary_eval,
    }
    for name in list(runners) if all_ else [stage]:
        typer.echo(json.dumps(runners[name](ctx.obj), indent=2, default=str))


@app.command("perf")
def perf_cmd(ctx: typer.Context) -> None:
    """Phase 9: measure throughput and latency on this machine; write performance + scaling."""
    import json

    from rpa.perf import run_performance

    typer.echo(json.dumps(run_performance(ctx.obj), indent=2))


@app.command("deck")
def deck_cmd(ctx: typer.Context) -> None:
    """Phase 10: deck figures, worked examples (runs the LLM) and code snippets."""
    import json

    from rpa.deck import build_deck_assets

    typer.echo(json.dumps(build_deck_assets(ctx.obj), indent=2))


if __name__ == "__main__":
    app()
