"""Evaluation: retrieval metrics, bootstrap confidence intervals, and the two retrieval modes.

Paper search (Phase 4): a synthetic research query searches all papers' chunks (exact search);
papers are ranked by their best chunk; the query's source paper is the one relevant paper.

Passage retrieval within a paper: each eligible QASPER question ranks only its own paper's
chunks. Children are scored; parents are ranked by their best child (for non parent-child
chunkers each chunk is its own parent). A hit at k means one of the top-k parents covers an
evidence paragraph.
"""

import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rpa.baselines import (
    aggregate_to_papers,
    bm25_index,
    bm25_scores,
    bm25_search,
    chunk_vectors,
    dense_scores,
    dense_search_exact,
    flat_index,
)
from rpa.chunk import CHUNK_FILES, chunk_stats, variant_dir
from rpa.config import resolve_path
from rpa.eda import GRID, TEXT, TEXT_2, md_table, save_figure, style_axes
from rpa.embed import embed_texts, encode, load_embedder
from rpa.generate_queries import eval_queries_path
from rpa.index import get_client, search_index
from rpa.io_utils import read_jsonl, read_parquet, save_config_copy
from rpa.load_data import corpus_paths
from rpa.rerank import rerank, reranker_from_cfg

logger = logging.getLogger(__name__)


# ---------- metrics ----------


def evidence_targets(question: dict, heading_evidence: str) -> set[str]:
    """Paragraph ids that count as a hit; with ``section`` mode, also heading section ids."""
    targets = set(question["evidence_para_ids"])
    if heading_evidence == "section":
        targets |= set(question["evidence_section_ids"])
    return targets


def covers(para_ids, targets: set[str]) -> bool:
    """True if a chunk covering ``para_ids`` hits a target (para id, or section id ``s{i}``)."""
    return any(p in targets or p.split("p")[0] in targets for p in para_ids)


def rank_parents(scores: np.ndarray, parent_ids: list[str]) -> list[str]:
    """Order distinct parents by their best child score (ties keep document order)."""
    order = np.argsort(-scores, kind="stable")
    return list(dict.fromkeys(parent_ids[i] for i in order))


def hits_at_k(ranked: list[str], parent_cover: dict, targets: set[str], ks: list[int]) -> dict:
    """{k: 1 if any of the top-k parents covers a target, else 0}."""
    first = next((i for i, p in enumerate(ranked) if covers(parent_cover[p], targets)), None)
    return {k: int(first is not None and first < k) for k in ks}


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace (for answer-span matching)."""
    return re.sub(r"\s+", " ", text).strip().lower()


def span_hit_at_k(ranked: list[str], parent_text: dict, spans: list[str], k: int) -> int:
    """1 if a top-k parent's text contains any highlighted answer span (normalized)."""
    spans = [normalize_text(s) for s in spans if s.strip()]
    return int(any(s in normalize_text(parent_text[p]) for p in ranked[:k] for s in spans))


def bootstrap_ci(values, n_samples: int = 1000, ci: float = 0.95, seed: int = 0) -> tuple:
    """(mean, low, high) of ``values`` with a percentile bootstrap over items."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_samples, len(v)))].mean(axis=1)
    alpha = (1 - ci) / 2
    return float(v.mean()), float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def paired_diff_ci(a, b, n_samples: int = 1000, ci: float = 0.95, seed: int = 0) -> tuple:
    """Bootstrap CI of mean(a - b) over the same questions (paired comparison)."""
    return bootstrap_ci(np.asarray(a, float) - np.asarray(b, float), n_samples, ci, seed)


# ---------- passage retrieval within a paper ----------


def score_chunks(model: str, question: str, q_vec, texts: list[str], vecs, rng, stopwords: str):
    """Scores of one paper's chunks for one question: ``bm25``, ``random``, or any dense model
    (exact cosine of ``q_vec`` against ``vecs``)."""
    if model == "bm25":
        return bm25_scores(question, texts, stopwords)
    if model == "random":
        return rng.random(len(texts))
    if q_vec is None or vecs is None:
        raise ValueError(f"dense model {model!r} needs question and chunk vectors")
    return dense_scores(q_vec, vecs)


def question_row(q: dict, ranked: list[str], info: pd.DataFrame, cfg: dict) -> dict:
    """Metrics for one question from its ranked parent ids: hit@k for every k, answer-span
    hit at the middle k, whether the span is findable at all, and context tokens."""
    ks = cfg["eval"]["passage_k"]
    targets = evidence_targets(q, cfg["data"]["heading_evidence"])
    hits = hits_at_k(ranked, info["para_ids"].to_dict(), targets, ks)
    k_mid = ks[len(ks) // 2]
    spans, texts = list(q["highlighted_evidence"]), info["text"].to_dict()
    return {
        "question_id": q["question_id"],
        "paper_id": q["paper_id"],
        **{f"hit@{k}": h for k, h in hits.items()},
        f"span@{k_mid}": span_hit_at_k(ranked, texts, spans, k_mid),
        "span_findable": span_hit_at_k(ranked, texts, spans, len(ranked)),
        f"tokens@{k_mid}": int(info.loc[ranked[:k_mid], "n_tokens"].sum()),
    }


def passage_retrieval_run(
    questions: pd.DataFrame,
    chunks: pd.DataFrame,
    parents: pd.DataFrame,
    model: str,
    cfg: dict,
    chunk_vecs: np.ndarray | None = None,
    question_vecs: np.ndarray | None = None,
    scorer=None,
) -> pd.DataFrame:
    """Per-question hits@k, answer-span hit and context tokens for one chunker x model.

    Input: eligible questions; chunks (children) and parents of the same papers; for dense
    models, vectors aligned with ``chunks`` rows and ``questions`` rows. ``scorer(question,
    q_vec, paper_chunks) -> scores`` replaces ``score_chunks`` (used for the Milvus index).
    Output: one row per question, with ``search_ms`` (scoring + ranking time).
    """
    rng = np.random.default_rng(cfg["seed"])
    by_paper = chunks.groupby("paper_id").indices  # paper_id -> row positions
    pkey = parents.set_index(["paper_id", "parent_id"])
    rows = []
    for qi, q in enumerate(questions.to_dict("records")):
        idx = by_paper[q["paper_id"]]
        sub = chunks.iloc[idx]
        q_vec = question_vecs[qi] if question_vecs is not None else None
        start = time.perf_counter()
        if scorer:
            scores = scorer(q, q_vec, sub)
        else:
            vecs = chunk_vecs[idx] if chunk_vecs is not None else None
            scores = score_chunks(
                model,
                q["question"],
                q_vec,
                sub["text"].tolist(),
                vecs,
                rng,
                cfg["eval"]["bm25_stopwords"],
            )
        ranked = rank_parents(np.asarray(scores), sub["parent_id"].tolist())
        search_ms = (time.perf_counter() - start) * 1000
        rows.append(
            {**question_row(q, ranked, pkey.loc[q["paper_id"]], cfg), "search_ms": search_ms}
        )
    return pd.DataFrame(rows)


# ---------- chunker comparison (Phase 2) ----------


def eligible_questions(questions: pd.DataFrame, split: str) -> pd.DataFrame:
    """Questions scored for passage retrieval in ``split`` (see load_data.apply_eligibility)."""
    return questions[questions["eval_eligible"] & (questions["split"] == split)].reset_index(
        drop=True
    )


def summarize_runs(per_question: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Mean and bootstrap CI per chunker x model x metric.

    Span recall is averaged only over questions whose answer span occurs in the paper's text.
    """
    e = cfg["eval"]
    metrics = [c for c in per_question.columns if c.startswith(("hit@", "span@", "tokens@"))]
    rows = []
    for (variant, model), g in per_question.groupby(["variant", "model"], sort=False):
        for m in metrics:
            vals = g.loc[g["span_findable"] == 1, m] if m.startswith("span@") else g[m]
            mean, lo, hi = bootstrap_ci(vals, e["bootstrap_samples"], e["ci"], cfg["seed"])
            rows.append(
                {
                    "variant": variant,
                    "model": model,
                    "metric": m,
                    "mean": mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n": len(vals),
                }
            )
    return pd.DataFrame(rows)


def recommend_chunker(per_question: pd.DataFrame, stats: dict, cfg: dict, rule: dict) -> tuple:
    """Pick the chunker under one rule {model, metric}; ties go to fewer, larger chunks.

    A variant ties with the best when the paired-bootstrap 95% CI of their difference
    includes 0. Among tied variants the one with the fewest parents (returned units) per
    paper wins, then the fewest children (retrieved units). Span metrics use only questions
    whose answer span occurs in the paper text.
    Returns (variant, comparison DataFrame).
    """
    metric = rule["metric"]
    g = per_question[per_question["model"] == rule["model"]]
    if metric.startswith("span@"):
        g = g[g["span_findable"] == 1]
    wide = g.pivot(index="question_id", columns="variant", values=metric).dropna()
    best = wide.mean().idxmax()
    rows = []
    for v in wide.columns:
        d, lo, hi = paired_diff_ci(
            wide[v], wide[best], cfg["eval"]["bootstrap_samples"], cfg["eval"]["ci"], cfg["seed"]
        )
        rows.append(
            {
                "variant": v,
                metric: wide[v].mean(),
                "diff_vs_best": d,
                "diff_low": lo,
                "diff_high": hi,
                "tied_with_best": hi >= 0,
                "parents_per_paper": stats[v]["parents_per_paper"],
                "chunks_per_paper": stats[v]["chunks_per_paper"],
            }
        )
    table = pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)
    tied = table[table["tied_with_best"]]
    choice = tied.sort_values(["parents_per_paper", "chunks_per_paper"]).iloc[0]["variant"]
    return choice, table


def lift_over_random(summary: pd.DataFrame, variant: str, model: str, metric: str) -> float:
    """Model score minus the random-ranking score for the same chunker (chunk-size floor)."""

    def cell(m: str) -> float:
        sel = (summary.variant == variant) & (summary.model == m) & (summary.metric == metric)
        return float(summary.loc[sel, "mean"].iloc[0])

    return cell(model) - cell("random")


def run_variant(variant: str, questions: pd.DataFrame, q_vecs, embedder, cfg: dict) -> tuple:
    """Score one chunker variant with every comparison model. Returns (per-question df, stats)."""
    split = cfg["eval"]["chunking_split"]
    chunks, parents = (read_parquet(variant_dir(cfg, variant) / f) for f in CHUNK_FILES)
    chunks = chunks[chunks["split"] == split].reset_index(drop=True)
    parents = parents[parents["split"] == split].reset_index(drop=True)
    vecs = embed_texts(embedder, chunks["text"].tolist(), cfg["embedding"]["batch_size"])
    runs = []
    for model in cfg["eval"]["chunking_models"]:
        start = time.time()
        run = passage_retrieval_run(questions, chunks, parents, model, cfg, vecs, q_vecs)
        runs.append(run.assign(variant=variant, model=model))
        logger.info(
            "%s x %s: hit@3 %.3f (%.1fs)", variant, model, run["hit@3"].mean(), time.time() - start
        )
    return pd.concat(runs, ignore_index=True), chunk_stats(chunks, parents)


def run_chunking_comparison(cfg: dict) -> Path:
    """Stage entry point: compare every chunker variant on within-paper passage retrieval.

    Writes reports/chunking_comparison.md, chunking_results.csv (summary with CIs),
    chunking_per_question.csv, a figure and a config copy. Returns the report path.
    """
    e = cfg["embedding"]
    questions = eligible_questions(
        read_parquet(corpus_paths(cfg)[1]), cfg["eval"]["chunking_split"]
    )
    embedder = load_embedder(e["model"], cfg["device"], e["max_seq_length"])
    q_vecs = embed_texts(embedder, questions["question"].tolist(), e["batch_size"])
    per_q, stats = [], {}
    for variant in cfg["chunking"]["variants"]:
        run, stats[variant] = run_variant(variant, questions, q_vecs, embedder, cfg)
        per_q.append(run)
    per_q = pd.concat(per_q, ignore_index=True)
    summary = summarize_runs(per_q, cfg)
    recs = {
        name: recommend_chunker(per_q, stats, cfg, cfg["eval"][name])
        for name in ("chunking_primary", "chunking_secondary")
    }
    reports = resolve_path(cfg, cfg["paths"]["reports_dir"])
    per_q.to_csv(reports / "chunking_per_question.csv", index=False)
    summary.to_csv(reports / "chunking_results.csv", index=False)
    figure = plot_chunking(
        summary, cfg, resolve_path(cfg, cfg["paths"]["figures_dir"]) / "chunking_comparison.png"
    )
    report = reports / "chunking_comparison.md"
    report.write_text(render_chunking_report(summary, stats, recs, len(questions), figure, cfg))
    save_config_copy(cfg, reports / "chunking_config")
    return report


def ci_cell(summary: pd.DataFrame, variant: str, model: str, metric: str, digits: int = 3) -> str:
    """'mean [low–high]' for one summary cell (tokens shown as integers)."""
    r = summary[
        (summary.variant == variant) & (summary.model == model) & (summary.metric == metric)
    ].iloc[0]
    if metric.startswith("tokens@"):
        return f"{r['mean']:.0f}"
    return f"{r['mean']:.{digits}f} [{r['ci_low']:.{digits}f}–{r['ci_high']:.{digits}f}]"


def chunking_table(summary: pd.DataFrame, stats: dict, cfg: dict) -> pd.DataFrame:
    """The comparison table: chunker x model x Recall@k (CI) x span recall x size columns."""
    ks = cfg["eval"]["passage_k"]
    k_mid = ks[len(ks) // 2]
    rows = []
    for (variant, model), _ in summary.groupby(["variant", "model"], sort=False):
        st = stats[variant]
        rows.append(
            {
                "chunker": variant,
                "model": model,
                **{f"R@{k}": ci_cell(summary, variant, model, f"hit@{k}") for k in ks},
                f"answer-span R@{k_mid}": ci_cell(summary, variant, model, f"span@{k_mid}"),
                f"lift over random R@{k_mid}": "—"
                if model == "random"
                else f"{lift_over_random(summary, variant, model, f'hit@{k_mid}'):+.3f}",
                f"tokens in top-{k_mid}": ci_cell(summary, variant, model, f"tokens@{k_mid}"),
                "retrieval units/paper": f"{st['chunks_per_paper']:.1f}",
                "returned units/paper": f"{st['parents_per_paper']:.1f}",
            }
        )
    return pd.DataFrame(rows).set_index("chunker")


MODEL_COLORS = {"minilm": "#257de0", "bm25": "#f47230", "random": "#8c8c8c"}


def plot_metric_panel(ax, summary: pd.DataFrame, metric: str, variants: list[str]) -> list:
    """One dot-plot panel: ``metric`` per chunker and model with 95% CI whiskers."""
    data = summary[summary["metric"] == metric]
    models = list(dict.fromkeys(data["model"]))
    handles = []
    for j, model in enumerate(models):
        d = data[data["model"] == model].set_index("variant").loc[variants]
        y = np.arange(len(variants)) + (j - (len(models) - 1) / 2) * 0.22
        color = MODEL_COLORS.get(model, TEXT_2)
        err = [d["mean"] - d["ci_low"], d["ci_high"] - d["mean"]]
        handles.append(
            ax.errorbar(
                d["mean"],
                y,
                xerr=err,
                fmt="o",
                ms=5,
                color=color,
                ecolor=color,
                elinewidth=1.5,
                capsize=0,
                label=model,
            )
        )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return handles


def plot_chunking(summary: pd.DataFrame, cfg: dict, path: Path) -> Path:
    """Two panels (primary and secondary rule metrics) per chunker and model, 95% CIs."""
    e = cfg["eval"]
    metrics = [e["chunking_primary"]["metric"], e["chunking_secondary"]["metric"]]
    titles = {
        "hit": "unit covers an evidence paragraph",
        "span": "text contains the answer",
    }
    variants = list(dict.fromkeys(summary["variant"]))[::-1]
    fig = Figure(layout="constrained", figsize=(8, 4.8))
    axes = fig.subplots(1, 2, sharey=True)
    for ax, metric in zip(axes, metrics, strict=True):
        handles = plot_metric_panel(ax, summary, metric, variants)
        style_axes(ax, metric, titles[metric.split("@")[0]])
    axes[0].set_yticks(range(len(variants)), variants)
    fig.suptitle(
        f"Chunker comparison: within-paper retrieval, {e['chunking_split']} (95% CI)",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=12,
    )
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=len(handles),
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
    )
    return save_figure(fig, path)


def rule_section(name: str, rule: dict, choice: str, table: pd.DataFrame) -> list[str]:
    """Markdown for one recommendation rule: heading, explanation and its comparison table."""
    metric = rule["metric"]
    view = table.assign(
        **{
            metric: table[metric].map("{:.3f}".format),
            "difference vs best [95% CI]": [
                f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                for d, lo, hi in zip(
                    table["diff_vs_best"], table["diff_low"], table["diff_high"], strict=True
                )
            ],
            "parents_per_paper": table["parents_per_paper"].map("{:.1f}".format),
        }
    )[["variant", metric, "difference vs best [95% CI]", "tied_with_best", "parents_per_paper"]]
    return [
        f"### Rule `{name}`: {rule['model']} {metric} → **`{choice}`**",
        md_table(view.set_index("variant"), index_name="variant"),
    ]


def chunk_size_table(stats: dict) -> pd.DataFrame:
    """Chunk and parent counts and token percentiles per chunker variant."""

    def joined(d: dict) -> str:
        return "/".join(str(x) for x in d.values())

    return pd.DataFrame(
        {
            v: {
                "chunks": st["chunks"],
                "chunks/paper": round(st["chunks_per_paper"], 1),
                "chunk tokens p5/p50/p95/max": joined(st["chunk_tokens"]),
                "parents/paper": round(st["parents_per_paper"], 1),
                "parent tokens p5/p50/p95/max": joined(st["parent_tokens"]),
            }
            for v, st in stats.items()
        }
    ).T


def chunking_intro(n_questions: int, cfg: dict) -> str:
    """The task and metric definitions of the chunking report."""
    return (
        f"Task: within-paper passage retrieval on **{cfg['eval']['chunking_split']}** "
        f"({n_questions} eligible QASPER questions; rule `{cfg['data']['answerable_rule']}`, "
        f"heading evidence `{cfg['data']['heading_evidence']}`). Each question ranks only its "
        "own paper's chunks. **R@k** = share of questions where one of the top-k *returned* "
        "units covers an evidence paragraph (any overlap counts). For parent-child chunkers the "
        "children are scored and the parents returned (a parent's score is its best child's). "
        "**Answer-span R@3** = the top-3 returned text contains a highlighted answer span "
        "(only questions whose span occurs in the paper text). **Lift over random** = model "
        "R@3 minus random-ranking R@3 for the same chunker; bigger or overlapping units raise "
        "the random floor. **Tokens in top-3** = context the summarizer would read. 95% "
        f"bootstrap CIs over questions ({cfg['eval']['bootstrap_samples']} resamples). Models: "
        "off-the-shelf MiniLM (exact cosine), BM25 (bm25s, IDF within the paper), random."
    )


def render_chunking_report(summary, stats, recs, n_questions, figure, cfg) -> str:
    """Assemble reports/chunking_comparison.md."""
    reports = resolve_path(cfg, cfg["paths"]["reports_dir"])
    rules = []
    for name, (choice, table) in recs.items():
        rules += rule_section(name, cfg["eval"][name], choice, table)
    parts = [
        "# Chunking comparison",
        chunking_intro(n_questions, cfg),
        "## Results",
        md_table(chunking_table(summary, stats, cfg), index_name="chunker"),
        f"![Chunking comparison]({figure.relative_to(reports).as_posix()})",
        "## Recommendation rules (in code: `evaluate.recommend_chunker`)",
        "Each rule picks the best variant on its metric; a variant ties with the best when the "
        "paired-bootstrap 95% CI of the difference includes 0; among tied variants the one with "
        "the fewest returned units per paper wins, then the fewest retrieved units (fewer, "
        "larger chunks).",
        *rules,
        "## Chunk sizes (validation papers)",
        md_table(chunk_size_table(stats), index_name="chunker"),
    ]
    return "\n\n".join(parts) + "\n"


# ---------- Phase 4: paper search and passage retrieval for any system ----------

RESULT_KEY = ["system", "mode", "split", "subset"]
KEEP_VALUES = {"y", "yes", "1", "true", "keep"}


def paper_metrics(cfg: dict) -> list[str]:
    """ranx metric names for paper search, e.g. recall@10, ndcg@10, mrr@10."""
    k = cfg["eval"]["paper_k"]
    return [f"recall@{k}", f"ndcg@{k}", f"mrr@{k}"]


def passage_metrics(cfg: dict) -> list[str]:
    """Column names for within-paper evidence recall, e.g. evidence_recall@1/3/5."""
    return [f"evidence_recall@{k}" for k in cfg["eval"]["passage_k"]]


def ranx_per_query(qrels: dict, run: dict, metrics: list[str]) -> pd.DataFrame:
    """Per-query ranx scores, indexed by query id.

    ``qrels`` {query_id: {doc_id: relevance}}, ``run`` {query_id: {doc_id: score}}. A query with
    no retrieved docs must carry a dummy doc (it then scores 0).
    """
    from ranx import Qrels, Run, evaluate

    ranx_run = Run(run)
    evaluate(Qrels(qrels), ranx_run, metrics, make_comparable=True)
    return pd.DataFrame({m: pd.Series(ranx_run.scores[m]) for m in metrics})


def timed_query_vectors(spec: dict, texts: list[str], cfg: dict) -> tuple:
    """Embed queries one at a time, as at serving time: (vectors, encode_ms per query).

    BM25 has no query vector: returns (None, zeros). The first ``warmup_queries`` calls are
    repeated untimed so model loading and kernel compilation do not count as latency.
    """
    if spec["kind"] == "bm25":
        return None, np.zeros(len(texts))
    if spec["kind"] == "milvus":
        spec = spec["encoder"]
    for text in texts[: cfg["baselines"]["warmup_queries"]]:
        encode(spec, [text], "query", cfg["device"])
    vectors, ms = [], []
    for text in texts:
        start = time.perf_counter()
        vectors.append(encode(spec, [text], "query", cfg["device"])[0])
        ms.append((time.perf_counter() - start) * 1000)
    return np.stack(vectors), np.array(ms)


def search_corpus(kind: str, query: str, q_vec, index, k: int, stopwords: str) -> tuple:
    """Corpus-wide top-k chunks: (row positions, scores) from BM25, the FAISS index, or the
    Milvus collection (``index`` = {"client", "mode", "pos_of", "cfg"})."""
    if kind == "bm25":
        return bm25_search(query, index, k, stopwords)
    if kind == "milvus":
        hits = search_index(index["client"], index["mode"], query, q_vec, index["cfg"], k)
        hits = rerank_head(index, query, hits)
        rows = np.array([index["pos_of"][h["chunk_id"]] for h in hits], dtype=int)
        return rows, np.array([h["score"] for h in hits], dtype=np.float32)
    return dense_search_exact(q_vec, index, k)


def rerank_head(index: dict, query: str, hits: list[dict]) -> list[dict]:
    """With a reranker in ``index``: rerank the first ``rerank.depth`` hits (no per-paper cap,
    so metrics are scored before the cap) and keep the rest in their original order below.
    Scores become rank-based (higher = better), since the two parts are not comparable."""
    if not index.get("reranker"):
        return hits
    r = index["cfg"]["rerank"]
    head = rerank(index["reranker"], query, hits[: r["depth"]], batch_size=r["batch_size"])
    ordered = head + hits[r["depth"] :]
    return [{**h, "score": float(len(ordered) - i)} for i, h in enumerate(ordered)]


def milvus_scorer(index: dict):
    """Within-paper scorer over the Milvus collection (filter on paper_id). Returned chunks
    get descending rank scores; chunks the search did not return score 0."""

    def score(question: dict, q_vec, paper_chunks: pd.DataFrame) -> np.ndarray:
        hits = search_index(
            index["client"],
            index["mode"],
            question["question"],
            q_vec,
            index["cfg"],
            len(paper_chunks),
            filter=f'paper_id == "{question["paper_id"]}"',
        )
        hits = rerank_head(index, question["question"], hits)
        rank = {h["chunk_id"]: len(hits) - i for i, h in enumerate(hits)}
        return np.array([rank.get(u, 0) for u in paper_chunks["uid"]], dtype=float)

    return score


def paper_search_run(
    queries: pd.DataFrame, spec: dict, index, chunk_papers: np.ndarray, q_vecs, encode_ms, cfg
) -> pd.DataFrame:
    """Per query: ranx paper metrics, the target paper's rank (0 = not in top k) and latency.

    Latency = query encoding + exact search over all chunks + aggregation to papers.
    """
    k, n_chunks = cfg["eval"]["paper_k"], cfg["baselines"]["candidate_chunks"]
    run, rows = {}, []
    for i, q in enumerate(queries.to_dict("records")):
        start = time.perf_counter()
        vec = None if q_vecs is None else q_vecs[i]
        idx, scores = search_corpus(
            spec["kind"], q["query"], vec, index, n_chunks, cfg["eval"]["bm25_stopwords"]
        )
        hits = [{"paper_id": chunk_papers[j], "score": s} for j, s in zip(idx, scores, strict=True)]
        ranked = aggregate_to_papers(hits, k)
        ms = encode_ms[i] + (time.perf_counter() - start) * 1000
        run[q["query_id"]] = dict(ranked) or {"__none__": 0.0}
        ids = [pid for pid, _ in ranked]
        rank = ids.index(q["paper_id"]) + 1 if q["paper_id"] in ids else 0
        rows.append(
            {**{c: q[c] for c in ("query_id", "paper_id", "style")}, "rank": rank, "latency_ms": ms}
        )
    qrels = {q["query_id"]: {q["paper_id"]: 1} for q in queries.to_dict("records")}
    scores = ranx_per_query(qrels, run, paper_metrics(cfg))
    return pd.DataFrame(rows).join(scores, on="query_id")


def passage_mode_run(questions, chunks, parents, system, spec, chunk_vecs, cfg) -> pd.DataFrame:
    """Within-paper evidence recall@k per question, with latency (encode + score the paper)."""
    q_vecs, encode_ms = timed_query_vectors(spec, questions["question"].tolist(), cfg)
    model = "bm25" if spec["kind"] == "bm25" else system
    scorer = milvus_scorer(chunk_vecs) if spec["kind"] == "milvus" else None
    vecs = None if scorer else chunk_vecs
    run = passage_retrieval_run(questions, chunks, parents, model, cfg, vecs, q_vecs, scorer)
    renamed = {f"hit@{k}": f"evidence_recall@{k}" for k in cfg["eval"]["passage_k"]}
    return run.rename(columns=renamed).assign(latency_ms=encode_ms + run["search_ms"])


def summarize_mode(per_q: pd.DataFrame, metrics: list[str], cfg: dict) -> dict:
    """Mean + bootstrap CI per metric, and latency p50/p95, for one system x mode x split."""
    e = cfg["eval"]
    out: dict = {"n": len(per_q)}
    for m in metrics:
        mean, low, high = bootstrap_ci(per_q[m], e["bootstrap_samples"], e["ci"], cfg["seed"])
        out.update({m: mean, f"{m}_low": low, f"{m}_high": high})
    out["latency_p50_ms"] = float(np.percentile(per_q["latency_ms"], 50))
    out["latency_p95_ms"] = float(np.percentile(per_q["latency_ms"], 95))
    return out


def hand_checked_ids(cfg: dict) -> set[str] | None:
    """Query ids marked keep in the hand-check CSV, or None while the ``keep`` column is empty."""
    path = resolve_path(cfg, cfg["paths"]["queries_dir"]) / cfg["queries"]["hand_check_file"]
    if not path.exists():
        return None
    sheet = pd.read_csv(path, dtype=str)
    filled = sheet["keep"].dropna().str.strip().str.lower()
    filled = filled[filled != ""]
    if filled.empty:
        return None
    return set(sheet.loc[filled.index[filled.isin(KEEP_VALUES)], "query_id"])


def load_eval_data(cfg: dict) -> dict:
    """Everything the baseline runs read: chunks, parents, questions and queries per split."""
    papers_path, questions_path = corpus_paths(cfg)
    default = variant_dir(cfg, cfg["chunking"]["default"])
    chunks, parents = (read_parquet(default / f) for f in CHUNK_FILES)
    queries_dir = resolve_path(cfg, cfg["paths"]["queries_dir"])
    questions = read_parquet(questions_path)
    return {
        "n_papers": len(read_parquet(papers_path)),
        "chunks": chunks,
        "parents": parents,
        "questions": {s: eligible_questions(questions, s) for s in cfg["baselines"]["splits"]},
        "queries": {
            s: pd.DataFrame(read_jsonl(eval_queries_path(cfg, queries_dir, s)))
            for s in cfg["baselines"]["splits"]
        },
        "hand_checked": hand_checked_ids(cfg),
    }


def system_index(cfg: dict, system: str, spec: dict, chunks: pd.DataFrame) -> tuple:
    """(search index, chunk vectors or None) for one system ``spec`` over all chunks."""
    if spec["kind"] == "bm25":
        return bm25_index(chunks["text"].tolist(), cfg["eval"]["bm25_stopwords"]), None
    if spec["kind"] == "milvus":
        index = {
            "client": get_client(cfg),
            "mode": spec["mode"],
            "cfg": cfg,
            "pos_of": {uid: i for i, uid in enumerate(chunks["uid"])},
            "reranker": reranker_from_cfg(cfg) if spec.get("rerank") else None,
        }
        return index, index  # the passage scorer also needs the Milvus handle
    vectors = chunk_vectors(cfg, system, chunks, spec)
    return flat_index(vectors), vectors


def evaluate_system_split(
    system: str, spec: dict, split: str, data: dict, index, vecs, cfg: dict
) -> list:
    """Both retrieval modes for one system on one split: [(mode, subset, per-query df)]."""
    queries = data["queries"][split]
    q_vecs, encode_ms = timed_query_vectors(spec, queries["query"].tolist(), cfg)
    chunk_papers = data["chunks"]["paper_id"].to_numpy()
    paper = paper_search_run(queries, spec, index, chunk_papers, q_vecs, encode_ms, cfg)
    out = [("paper_search", "all", paper)]
    if split == "test" and data["hand_checked"]:
        out.append(
            ("paper_search", "hand_checked", paper[paper["query_id"].isin(data["hand_checked"])])
        )
    passage = passage_mode_run(
        data["questions"][split], data["chunks"], data["parents"], system, spec, vecs, cfg
    )
    out.append(("passage_retrieval", "all", passage))
    return out


def evaluate_systems(cfg: dict, specs: dict, splits: list[str], data: dict) -> tuple:
    """Every system in ``specs`` ({name: spec}) x split x mode. Returns (summary rows,
    per-query DataFrame), each keyed by system / mode / split / subset."""
    rows, per_query = [], []
    for system, spec in specs.items():
        index, vecs = system_index(cfg, system, spec, data["chunks"])
        for split in splits:
            for mode, subset, per_q in evaluate_system_split(
                system, spec, split, data, index, vecs, cfg
            ):
                metrics = paper_metrics(cfg) if mode == "paper_search" else passage_metrics(cfg)
                key = {"system": system, "mode": mode, "split": split, "subset": subset}
                rows.append({**key, **summarize_mode(per_q, metrics, cfg)})
                per_query.append(per_q.assign(**key))
                logger.info(
                    "%s %s %s (%s): %s = %.3f",
                    system,
                    split,
                    mode,
                    subset,
                    metrics[0],
                    rows[-1][metrics[0]],
                )
    return rows, pd.concat(per_query, ignore_index=True)


def save_results(cfg: dict, rows: list[dict], per_query: pd.DataFrame) -> tuple:
    """Upsert summary rows into eval.results_file and per-query rows into eval.per_query_file.
    Returns (all results, all per-query rows)."""
    results = upsert_results(rows, resolve_path(cfg, cfg["eval"]["results_file"]))
    path = resolve_path(cfg, cfg["eval"]["per_query_file"])
    upsert_per_query(per_query, path)
    return results, pd.read_csv(path, low_memory=False)


def upsert_results(rows: list[dict], path: Path) -> pd.DataFrame:
    """Write ``rows`` into the results CSV, replacing rows with the same key (RESULT_KEY)."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        clash = old.set_index(RESULT_KEY).index.isin(new.set_index(RESULT_KEY).index)
        new = pd.concat([old[~clash], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def run_baselines(
    cfg: dict, splits: list[str] | None = None, systems: list[str] | None = None
) -> Path:
    """Stage entry point: every baseline system x split x retrieval mode, exact search only.

    Writes rows to reports/results.csv and reports/per_query.csv (upsert), reports/baselines.md
    and a config copy. Returns the report path.
    """
    b = cfg["baselines"]
    data = load_eval_data(cfg)
    specs = {name: b["systems"][name] for name in systems or b["systems"]}
    rows, per_query = evaluate_systems(cfg, specs, splits or b["splits"], data)
    results, all_per_query = save_results(cfg, rows, per_query)
    baseline_rows = results[results["system"].isin(list(b["systems"]))]
    report = resolve_path(cfg, b["report_file"])
    report.write_text(render_baselines_report(baseline_rows, all_per_query, data, cfg))
    save_config_copy(cfg, resolve_path(cfg, cfg["paths"]["reports_dir"]) / "baselines_config")
    return report


def upsert_per_query(per_query: pd.DataFrame, path: Path) -> None:
    """Per-query rows (for paired comparisons later), replacing reruns of the same key."""
    if path.exists():
        old = pd.read_csv(path, low_memory=False)
        keys = per_query[RESULT_KEY].drop_duplicates()
        clash = old.set_index(RESULT_KEY).index.isin(keys.set_index(RESULT_KEY).index)
        per_query = pd.concat([old[~clash], per_query], ignore_index=True)
    per_query.to_csv(path, index=False)


# ---------- Phase 4 report ----------


def result_cell(row: pd.Series, metric: str) -> str:
    """'0.612 [0.580–0.644]' for one results row and metric."""
    return f"{row[metric]:.3f} [{row[metric + '_low']:.3f}–{row[metric + '_high']:.3f}]"


def results_table(results: pd.DataFrame, mode: str, split: str, subset: str, cfg: dict):
    """Markdown-ready table for one mode x split x subset: one row per system, config order."""
    metrics = paper_metrics(cfg) if mode == "paper_search" else passage_metrics(cfg)
    sub = results[
        (results["mode"] == mode) & (results["split"] == split) & (results["subset"] == subset)
    ]
    order = {s: i for i, s in enumerate(cfg["baselines"]["systems"])}
    sub = sub.assign(_o=sub["system"].map(order)).sort_values("_o")
    return pd.DataFrame(
        [
            {
                "System": f"`{r['system']}`",
                **{m: result_cell(r, m) for m in metrics},
                "p50 ms": f"{r['latency_p50_ms']:.1f}",
                "p95 ms": f"{r['latency_p95_ms']:.1f}",
            }
            for _, r in sub.iterrows()
        ]
    ), int(sub["n"].iloc[0]) if len(sub) else 0


def system_lines(cfg: dict) -> list[str]:
    """One bullet per system describing how queries and chunks are encoded."""
    lines = []
    for name, spec in cfg["baselines"]["systems"].items():
        if spec["kind"] == "bm25":
            desc = (
                f"bm25s over chunk text, stopwords `{cfg['eval']['bm25_stopwords']}`, no stemming"
            )
        elif spec["kind"] == "specter2":
            desc = (
                f"`{spec['model']}`; queries + `{spec['query_adapter']}`, chunks + "
                f"`{spec['chunk_adapter'] or 'no adapter (base model)'}`; CLS, title[SEP]text"
            )
        else:
            prefix = (
                f", query prefix “{spec['query_prefix'].strip()}”" if spec["query_prefix"] else ""
            )
            desc = f"`{spec['model']}`{prefix}"
        lines.append(f"- `{name}`: {desc}.")
    return lines


def style_table(per_query: pd.DataFrame, split: str, cfg: dict) -> pd.DataFrame:
    """Paper-search recall@k by query style (rows) and system (columns) for one split."""
    metric = paper_metrics(cfg)[0]
    sub = per_query[
        (per_query["mode"] == "paper_search")
        & (per_query["split"] == split)
        & (per_query["subset"] == "all")
    ]
    table = sub.pivot_table(index="style", columns="system", values=metric, aggfunc="mean")
    cols = [c for c in cfg["baselines"]["systems"] if c in table.columns]
    return table[cols].map(lambda v: f"{v:.3f}").rename(columns=lambda c: f"`{c}`")


def paired_table(per_query: pd.DataFrame, split: str, cfg: dict) -> pd.DataFrame:
    """Paired-bootstrap difference (system - reference) on the headline metric of each mode."""
    e, ref = cfg["eval"], cfg["baselines"]["compare_to"]
    heads = {
        "paper_search": (paper_metrics(cfg)[0], "query_id"),
        "passage_retrieval": (passage_metrics(cfg)[len(e["passage_k"]) // 2], "question_id"),
    }
    rows = []
    for mode, (metric, qid) in heads.items():
        sub = per_query[
            (per_query["mode"] == mode)
            & (per_query["split"] == split)
            & (per_query["subset"] == "all")
        ]
        wide = sub.pivot(index=qid, columns="system", values=metric)
        for system in [s for s in cfg["baselines"]["systems"] if s != ref and s in wide]:
            mean, low, high = paired_diff_ci(
                wide[system], wide[ref], e["bootstrap_samples"], e["ci"], cfg["seed"]
            )
            rows.append(
                {
                    "Mode": mode.replace("_", " "),
                    "Metric": metric,
                    "System": f"`{system}` − `{ref}`",
                    "Difference [95% CI]": f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]",
                    "Significant": "yes" if low > 0 or high < 0 else "no",
                }
            )
    return pd.DataFrame(rows)


def baselines_header(data: dict, cfg: dict) -> list[str]:
    """Setup lines of the baselines report: corpus, modes, CIs, systems, hand-check status."""
    k, hc = cfg["eval"]["paper_k"], data["hand_checked"]
    return [
        "# Phase 4 — Baselines (exact search)",
        "",
        f"Corpus: {data['n_papers']:,} papers, {len(data['chunks']):,} chunks "
        f"(`{cfg['chunking']['default']}`). All search is exact: FAISS `IndexFlatIP` on "
        "L2-normalized vectors (= cosine) and bm25s. No approximate index.",
        "",
        "**Modes**",
        f"- *Paper search*: each synthetic research query searches all chunks; the top "
        f"{cfg['baselines']['candidate_chunks']} chunks are aggregated to papers "
        "(paper score = best chunk score). The query's source paper is the one relevant "
        f"paper. Recall@{k}, nDCG@{k}, MRR@{k} with ranx.",
        "- *Passage retrieval*: each eligible QASPER question ranks only its own paper's chunks. "
        "Evidence recall@k = one of the top-k chunks covers an evidence paragraph.",
        "- 95% percentile-bootstrap CIs over queries "
        f"({cfg['eval']['bootstrap_samples']} resamples). Latency per query on this Mac "
        "(query encoding + search, after warm-up), p50/p95 in ms.",
        "",
        "**Systems**",
        *system_lines(cfg),
        "",
        "**Hand-checked subset**: "
        + (f"{len(hc)} queries marked keep." if hc else "not scored yet (keep column empty)."),
    ]


def baselines_split_section(results, per_query, split: str, cfg: dict) -> list[str]:
    """One split of the baselines report: result tables per mode/subset, recall by query
    style, and paired differences against ``baselines.compare_to``."""
    lines = []
    for mode, title in (
        ("paper_search", "Paper search"),
        ("passage_retrieval", "Passage retrieval"),
    ):
        for subset in ("all", "hand_checked"):
            table, n = results_table(results, mode, split, subset, cfg)
            if table.empty:
                continue
            label = "" if subset == "all" else " — hand-checked subset"
            unit = "queries" if mode == "paper_search" else "questions"
            table = md_table(table.set_index("System"), index_name="System")
            lines += ["", f"## {title} — {split}{label} ({n:,} {unit})", "", table]
    paired = paired_table(per_query, split, cfg).set_index("Mode")
    return lines + [
        "",
        f"### Paper search recall@{cfg['eval']['paper_k']} by query style — {split}",
        "",
        md_table(style_table(per_query, split, cfg), index_name="Style"),
        "",
        f"### Paired differences vs `{cfg['baselines']['compare_to']}` — {split}",
        "",
        "Paired bootstrap over the same queries; significant = the CI excludes 0.",
        "",
        md_table(paired, index_name="Mode"),
    ]


def render_baselines_report(
    results: pd.DataFrame, per_query: pd.DataFrame, data: dict, cfg: dict
) -> str:
    """Markdown report: setup, then per split (validation first) the result tables, recall by
    query style and paired differences against ``baselines.compare_to``."""
    lines = baselines_header(data, cfg)
    for split in cfg["baselines"]["splits"]:
        lines += baselines_split_section(results, per_query, split, cfg)
    return "\n".join(lines) + "\n"


# ---------- Phase 6: the Milvus index ----------


def milvus_sanity_check(cfg: dict, data: dict) -> dict:
    """VALIDATION: Milvus dense-only top-k ids vs the FAISS exact baseline, same fine-tuned
    vectors. A mismatch only counts if it is not a score tie at the k-th position."""
    from rpa.index import dense_search, index_encoder

    ix, chunks = cfg["index"], data["chunks"]
    enc = index_encoder(cfg)
    vecs = chunk_vectors(cfg, ix["embedding_system"], chunks, enc)
    faiss_index, client = flat_index(vecs), get_client(cfg)
    queries = data["queries"]["validation"].head(ix["sanity_queries"])
    q_vecs = encode(enc, queries["query"].tolist(), "query", cfg["device"])
    exact = tie_only = 0
    for q_vec in q_vecs:
        rows, scores = dense_search_exact(q_vec, faiss_index, ix["sanity_k"])
        hits = dense_search(client, q_vec, cfg, ix["sanity_k"])
        faiss_ids, milvus_ids = list(chunks["uid"].iloc[rows]), [h["chunk_id"] for h in hits]
        if faiss_ids == milvus_ids:
            exact += 1
        elif (
            set(faiss_ids) ^ set(milvus_ids) == set() or abs(hits[-1]["score"] - scores[-1]) < 1e-5
        ):
            tie_only += 1
    n = len(q_vecs)
    return {
        "queries": n,
        "k": ix["sanity_k"],
        "identical": exact,
        "tie_only": tie_only,
        "mismatched": n - exact - tie_only,
    }


def index_specs(cfg: dict) -> dict:
    """{system name: spec} for the Milvus evaluation rows (dense-only and hybrid)."""
    from rpa.index import index_encoder

    enc, name = index_encoder(cfg), cfg["index"]["embedding_system"]
    labels = {"dense": f"{name}-milvus-dense", "hybrid": f"{name}-hybrid"}
    return {
        labels[m]: {"kind": "milvus", "mode": m, "encoder": enc} for m in cfg["index"]["eval_modes"]
    }


def run_index_eval(cfg: dict) -> dict:
    """Stage entry point (Phase 6): sanity check on VALIDATION, then dense-only and hybrid on
    ``index.eval_splits``; rows go to results.csv. Writes reports/index_eval.md."""
    data = load_eval_data(cfg)
    sanity = milvus_sanity_check(cfg, data)
    rows, per_query = evaluate_systems(cfg, index_specs(cfg), cfg["index"]["eval_splits"], data)
    results, _ = save_results(cfg, rows, per_query)
    path = resolve_path(cfg, cfg["index"]["report_file"])
    path.write_text(render_index_report(sanity, results, cfg))
    return {"sanity": sanity, "report": str(path)}


def ordered_table(results: pd.DataFrame, systems: list[str], mode: str, split: str, cfg: dict):
    """Rows of ``systems`` (in that order) for one mode x split: metrics with CIs, p50/p95."""
    sub = results[
        (results["split"] == split)
        & (results["mode"] == mode)
        & (results["subset"] == "all")
        & results["system"].isin(systems)
    ]
    metrics = paper_metrics(cfg) if mode == "paper_search" else passage_metrics(cfg)
    sub = sub.assign(_o=sub["system"].map({s: i for i, s in enumerate(systems)})).sort_values("_o")
    rows = [
        {
            "System": f"`{r['system']}`",
            **{m: result_cell(r, m) for m in metrics},
            "p50 ms": f"{r['latency_p50_ms']:.1f}",
            "p95 ms": f"{r['latency_p95_ms']:.1f}",
        }
        for _, r in sub.iterrows()
    ]
    return pd.DataFrame(rows).set_index("System") if rows else pd.DataFrame()


def render_index_report(sanity: dict, results: pd.DataFrame, cfg: dict) -> str:
    """Markdown: the sanity check, then MiniLM / fine-tuned (FAISS) / Milvus rows per split."""
    ix = cfg["index"]
    systems = [cfg["baselines"]["compare_to"], ix["embedding_system"], *index_specs(cfg)]
    lines = [
        "# Phase 6 — Milvus index (exact FLAT + BM25, hybrid RRF)",
        "",
        f"Collection `{ix['collection']}` at `{ix['uri']}`: dense {ix['index_type']} / "
        f"{ix['metric']} (exact) + built-in BM25; hybrid = RRF(k = {ix['rrf_k']}).",
        "",
        f"**Sanity check (VALIDATION, {sanity['queries']} queries, top-{sanity['k']})**: "
        f"{sanity['identical']} identical to FAISS exact, {sanity['tie_only']} differ only by "
        f"score ties, {sanity['mismatched']} mismatched.",
    ]
    for split in ix["eval_splits"]:
        for mode in ("paper_search", "passage_retrieval"):
            table = ordered_table(results, systems, mode, split, cfg)
            if not table.empty:
                title = f"## {mode.replace('_', ' ').capitalize()} — {split}"
                lines += ["", title, "", md_table(table, index_name="System")]
    return "\n".join(lines) + "\n"


# ---------- Phase 7: + reranker and the ablation table ----------


def rerank_specs(cfg: dict) -> dict:
    """{name: spec} for the "+ reranker" row: hybrid search, then the cross-encoder."""
    from rpa.index import index_encoder

    spec = {"kind": "milvus", "mode": "hybrid", "encoder": index_encoder(cfg), "rerank": True}
    return {cfg["rerank"]["eval_system"]: spec}


def run_rerank_eval(cfg: dict) -> dict:
    """Stage entry point (Phase 7): the "+ reranker" row on ``index.eval_splits`` (metrics
    before the per-paper cap), then reports/ablation.md."""
    data = load_eval_data(cfg)
    rows, per_query = evaluate_systems(cfg, rerank_specs(cfg), cfg["index"]["eval_splits"], data)
    results, per_query_all = save_results(cfg, rows, per_query)
    path = resolve_path(cfg, cfg["eval"]["ablation"]["report_file"])
    path.write_text(render_ablation_report(results, per_query_all, cfg))
    return {"report": str(path), "rows": len(rows)}


def ablation_row(results: pd.DataFrame, system: str, split: str, label: str, cfg: dict) -> dict:
    """One ablation line: headline metrics with CIs and p95 latency for both modes."""
    mine = results[
        (results["system"] == system) & (results["split"] == split) & (results["subset"] == "all")
    ]
    paper = mine[mine["mode"] == "paper_search"]
    passage = mine[mine["mode"] == "passage_retrieval"]
    row = {"Step": label, "System": f"`{system}`"}
    for frame, metrics, tag in (
        (paper, paper_metrics(cfg)[::2], "paper"),
        (passage, passage_metrics(cfg)[:2], "passage"),
    ):
        for m in metrics:
            row[f"{tag} {m}"] = result_cell(frame.iloc[0], m) if len(frame) else "–"
        row[f"{tag} p95 ms"] = f"{frame.iloc[0]['latency_p95_ms']:.0f}" if len(frame) else "–"
    return row


def step_deltas(per_query: pd.DataFrame, steps: list[dict], split: str, cfg: dict) -> pd.DataFrame:
    """Paired-bootstrap change of each step vs the previous one, on the headline metrics."""
    e = cfg["eval"]
    heads = {
        "paper_search": (paper_metrics(cfg)[0], "query_id"),
        "passage_retrieval": (passage_metrics(cfg)[1], "question_id"),
    }
    rows = []
    for prev, cur in zip(steps, steps[1:], strict=False):
        row = {"Step": f"{prev['label']} → {cur['label']}"}
        for mode, (metric, qid) in heads.items():
            sub = per_query[
                (per_query["mode"] == mode)
                & (per_query["split"] == split)
                & (per_query["subset"] == "all")
            ]
            wide = sub.pivot(index=qid, columns="system", values=metric)
            if {prev["system"], cur["system"]} <= set(wide.columns):
                mean, low, high = paired_diff_ci(
                    wide[cur["system"]],
                    wide[prev["system"]],
                    e["bootstrap_samples"],
                    e["ci"],
                    cfg["seed"],
                )
                row[f"{mode.replace('_', ' ')} {metric}"] = f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def render_ablation_report(results: pd.DataFrame, per_query: pd.DataFrame, cfg: dict) -> str:
    """Markdown: the retrieval ablation (each step adds one thing), reference rows, and the
    paired change of every step. All search is exact."""
    a = cfg["eval"]["ablation"]
    lines = [
        "# Retrieval ablation (exact search)",
        "",
        "Each step adds one component. Paper search: the synthetic research query must find its "
        "source paper among all 1,585 (top 10). Passage retrieval: a QASPER question ranks its "
        "own paper's chunks (evidence recall). Reranker metrics are scored before the per-paper "
        "cap. 95% bootstrap CIs; p95 latency per query on this Mac (encode + search [+ rerank]).",
        f"Reranker: `{cfg['rerank']['model']}` over the top {cfg['rerank']['depth']} hybrid "
        "passages.",
    ]
    for split in a["splits"]:
        main = pd.DataFrame(
            [ablation_row(results, s["system"], split, s["label"], cfg) for s in a["steps"]]
        ).set_index("Step")
        ref = pd.DataFrame(
            [ablation_row(results, s["system"], split, s["label"], cfg) for s in a["reference"]]
        ).set_index("Step")
        lines += [
            "",
            f"## {split.capitalize()}",
            "",
            md_table(main, index_name="Step"),
            "",
            "**Reference systems (not steps)**",
            "",
            md_table(ref, index_name="Step"),
            "",
            "**Change at each step (paired bootstrap)**",
            "",
            md_table(
                step_deltas(per_query, a["steps"], split, cfg).set_index("Step"), index_name="Step"
            ),
        ]
    return "\n".join(lines) + "\n"


# ---------- Phase 8: summary quality (Qwen as judge) ----------

CLAIM_SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "string", "enum": ["yes", "no"]},
        "supporting_labels": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["supported", "supporting_labels"],
}
RELEVANCE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
        "reason": {"type": "string"},
    },
    "required": ["score", "reason"],
}


def judge_claim(sentence: dict, passages: list[dict], cfg: dict) -> dict:
    """Is one kept sentence supported by the passages it cites? Returns {supported (bool),
    supporting_labels (subset of its labels)}; a judge failure gives supported=None."""
    from rpa.llm import generate_json, llm_options, load_prompt
    from rpa.summarize import passage_block

    cited = [p for p in passages if p["chunk_id"] in sentence["labels"]]
    prompt = load_prompt(cfg, cfg["judge"]["claim_prompt"]).substitute(
        claim=strip_citations_text(sentence["text"], cfg), passages=passage_block(cited)
    )
    try:
        out = generate_json(
            prompt, cfg["llm"]["judge_model"], CLAIM_SCHEMA, **llm_options(cfg, "judge")
        )
    except ValueError as err:
        logger.warning("claim judge failed: %s", err)
        return {"supported": None, "supporting_labels": []}
    return {
        "supported": out["supported"] == "yes",
        "supporting_labels": judge_labels(out["supporting_labels"], sentence["labels"], cfg),
    }


def judge_labels(returned: list[str], cited: list[str], cfg: dict) -> list[str]:
    """The judge's supporting labels that the sentence really cites. The judge may wrap a
    label in brackets or add text, so the label is extracted with the citation pattern."""
    found = [m.group(0) for r in returned if (m := re.search(cfg["cite"]["label_pattern"], r))]
    return [lab for lab in dict.fromkeys(found) if lab in cited]


def strip_citations_text(text: str, cfg: dict) -> str:
    """The claim without its citation labels (the judge sees the passages separately)."""
    from rpa.cite import strip_citations

    return strip_citations(text, cfg["cite"]["label_pattern"])


def judge_relevance(query: str, summary: str, cfg: dict) -> int | None:
    """Query relevance 1-5 of the checked summary (None if the judge fails)."""
    from rpa.llm import generate_json, llm_options, load_prompt

    prompt = load_prompt(cfg, cfg["judge"]["relevance_prompt"]).substitute(
        query=query, summary=summary
    )
    try:
        out = generate_json(
            prompt, cfg["llm"]["judge_model"], RELEVANCE_SCHEMA, **llm_options(cfg, "judge")
        )
    except ValueError as err:
        logger.warning("relevance judge failed: %s", err)
        return None
    return int(out["score"])


def judge_summary(result: dict, cfg: dict) -> dict:
    """Faithfulness (share of judged claims supported), citation accuracy (share of
    citations whose passage supports its claim) and relevance for one answer_query result."""
    claims = [
        {**s, **judge_claim(s, result["passages"], cfg)}
        for s in result["sentences"]
        if s["kept"] and s["reason"] == "ok"
    ]
    judged = [c for c in claims if c["supported"] is not None]
    n_cites = sum(len(c["labels"]) for c in judged)
    good_cites = sum(len(c["supporting_labels"]) for c in judged)
    return {
        "claims": [
            {k: c[k] for k in ("text", "labels", "supported", "supporting_labels")} for c in claims
        ],
        "n_claims": len(judged),
        "faithfulness": sum(c["supported"] for c in judged) / len(judged) if judged else None,
        "n_citations": n_cites,
        "citation_accuracy": good_cites / n_cites if n_cites else None,
        "relevance": judge_relevance(result["query"], result["summary"], cfg),
    }


def summary_sample(cfg: dict) -> pd.DataFrame:
    """``judge.n_queries`` TEST queries, stratified by style (fixed seed)."""
    queries = pd.DataFrame(
        read_jsonl(eval_queries_path(cfg, resolve_path(cfg, cfg["paths"]["queries_dir"]), "test"))
    )
    n, styles = cfg["judge"]["n_queries"], sorted(queries["style"].unique())
    per = {s: n // len(styles) + (i < n % len(styles)) for i, s in enumerate(styles)}
    parts = [
        queries[queries["style"] == s].sample(per[s], random_state=cfg["seed"]) for s in styles
    ]
    return pd.concat(parts).sample(frac=1.0, random_state=cfg["seed"]).reset_index(drop=True)


def summary_record(q: dict, result: dict, judged: dict) -> dict:
    """One evaluated response (a JSONL row)."""
    papers = {p["paper_id"] for p in result["passages"]}
    return {
        **{k: q[k] for k in ("query_id", "query", "style", "paper_id")},
        **{
            k: result[k]
            for k in (
                "summary",
                "raw_summary",
                "citations",
                "sources",
                "dropped",
                "dropped_share",
                "flagged",
                "no_answer",
                "timings_ms",
            )
        },
        "n_sentences": len(result["sentences"]),
        "source_paper_retrieved": q["paper_id"] in papers,
        "source_paper_cited": any(s["paper_id"] == q["paper_id"] for s in result["sources"]),
        "n_papers_cited": len({s["paper_id"] for s in result["sources"]}),
        **judged,
    }


def run_summary_eval(cfg: dict) -> dict:
    """Stage entry point (Phase 8): answer + judge ``judge.n_queries`` TEST queries
    (resumable by query_id), then the review CSV and reports/summary_eval.md."""
    from rpa.io_utils import append_jsonl, done_ids
    from rpa.llm import generate, llm_options
    from rpa.pipeline import answer_query

    out = resolve_path(cfg, cfg["judge"]["results_jsonl"])
    sample, done = summary_sample(cfg), done_ids(out, "query_id")
    todo = sample[~sample["query_id"].isin(done)].to_dict("records")
    logger.info("summary eval: %d queries, %d done, %d to run", len(sample), len(done), len(todo))
    if todo:  # load the LLM once, untimed, so the first query's latency is not inflated
        generate(
            "Reply OK.",
            cfg["llm"]["summarizer_model"],
            **{**llm_options(cfg, "summarize"), "num_predict": 2},
        )
    for i, q in enumerate(todo, 1):
        result = answer_query(q["query"], cfg)
        append_jsonl(summary_record(q, result, judge_summary(result, cfg)), out)
        logger.info("summary eval: %d/%d (%s)", i, len(todo), q["query_id"])
    rows = [r for r in read_jsonl(out) if r["query_id"] in set(sample["query_id"])]
    write_review_csv(rows, cfg)
    stats = summary_stats(rows, cfg)
    path = resolve_path(cfg, cfg["judge"]["report_file"])
    path.write_text(render_summary_report(stats, rows, cfg))
    return {"report": str(path), **{k: v for k, v in stats.items() if not isinstance(v, dict)}}


def write_review_csv(rows: list[dict], cfg: dict) -> Path:
    """The first ``judge.review_n`` responses as a CSV: query, summary, numbered sources."""
    review = []
    for r in rows[: cfg["judge"]["review_n"]]:
        sources = "\n".join(
            f"[{s['n']}] {s['title']} — {s['section']} [{s['label']}]: {s['snippet']}"
            for s in r["sources"]
        )
        review.append(
            {
                "query_id": r["query_id"],
                "query": r["query"],
                "summary": r["summary"],
                "sources": sources,
                "dropped_sentences": r["dropped"],
                "judge_faithfulness": r["faithfulness"],
                "judge_relevance": r["relevance"],
                "your_verdict": "",
            }
        )
    path = resolve_path(cfg, cfg["judge"]["review_csv"])
    pd.DataFrame(review).to_csv(path, index=False)
    return path


def ci_triplet(values: list[float], cfg: dict) -> dict:
    """{mean, low, high, n} with the configured bootstrap (None values ignored)."""
    v = [x for x in values if x is not None]
    e = cfg["eval"]
    mean, low, high = bootstrap_ci(v, e["bootstrap_samples"], e["ci"], cfg["seed"])
    return {"mean": mean, "low": low, "high": high, "n": len(v)}


def summary_stats(rows: list[dict], cfg: dict) -> dict:
    """Aggregates over responses: judge metrics with CIs, citation-check shares, latency."""
    claims = [c for r in rows for c in r["claims"] if c["supported"] is not None]
    cites = sum(len(c["labels"]) for c in claims)
    total = [r["timings_ms"]["total"] for r in rows]
    stages = [k for k in rows[0]["timings_ms"] if k != "total"] if rows else []
    return {
        "n_responses": len(rows),
        "faithfulness": ci_triplet([r["faithfulness"] for r in rows], cfg),
        "claims_supported_share": sum(c["supported"] for c in claims) / len(claims)
        if claims
        else None,
        "n_claims": len(claims),
        "citation_accuracy": ci_triplet([r["citation_accuracy"] for r in rows], cfg),
        "citation_accuracy_micro": sum(len(c["supporting_labels"]) for c in claims) / cites
        if cites
        else None,
        "relevance": ci_triplet([r["relevance"] for r in rows], cfg),
        "any_dropped_share": float(np.mean([r["dropped"] > 0 for r in rows])),
        "flagged_share": float(np.mean([r["flagged"] for r in rows])),
        "no_answer_share": float(np.mean([r["no_answer"] for r in rows])),
        "source_paper_retrieved_share": float(np.mean([r["source_paper_retrieved"] for r in rows])),
        "source_paper_cited_share": float(np.mean([r["source_paper_cited"] for r in rows])),
        "papers_cited_mean": float(np.mean([r["n_papers_cited"] for r in rows])),
        "latency_p50_s": float(np.percentile(total, 50)) / 1000,
        "latency_p95_s": float(np.percentile(total, 95)) / 1000,
        "stage_p50_ms": {k: float(np.median([r["timings_ms"][k] for r in rows])) for k in stages},
    }


def ci_text(d: dict, digits: int = 3) -> str:
    """'0.912 [0.870–0.950] (n = 50)'"""
    return f"{d['mean']:.{digits}f} [{d['low']:.{digits}f}–{d['high']:.{digits}f}] (n = {d['n']})"


def summary_metric_rows(stats: dict, cfg: dict) -> list[tuple[str, str]]:
    """(metric, value) pairs for the summary report table."""
    max_drop = cfg["cite"]["max_dropped_share"]
    return [
        (
            "Faithfulness (share of a response's claims its cited passages support)",
            ci_text(stats["faithfulness"]),
        ),
        (
            "Claims supported, pooled",
            f"{stats['claims_supported_share']:.3f} of {stats['n_claims']} claims",
        ),
        (
            "Citation accuracy (share of citations whose passage supports the claim)",
            ci_text(stats["citation_accuracy"]),
        ),
        ("Citation accuracy, pooled", f"{stats['citation_accuracy_micro']:.3f}"),
        ("Query relevance (1–5)", ci_text(stats["relevance"], 2)),
        (
            "Responses with any sentence dropped by the citation check",
            f"{stats['any_dropped_share']:.0%}",
        ),
        (
            f"Responses flagged (> {max_drop:.0%} of sentences dropped)",
            f"{stats['flagged_share']:.0%}",
        ),
        ('"Passages do not answer" responses', f"{stats['no_answer_share']:.0%}"),
        (
            "Source paper among the 8 passages / cited",
            f"{stats['source_paper_retrieved_share']:.0%} / "
            f"{stats['source_paper_cited_share']:.0%}",
        ),
        ("Papers cited per response (mean)", f"{stats['papers_cited_mean']:.1f}"),
        (
            "End-to-end latency p50 / p95",
            f"{stats['latency_p50_s']:.1f} s / {stats['latency_p95_s']:.1f} s",
        ),
    ]


def render_summary_report(stats: dict, rows: list[dict], cfg: dict) -> str:
    """Markdown report of the summary evaluation."""
    r, llm = cfg["rerank"], cfg["llm"]
    metrics = ["faithfulness", "citation_accuracy", "relevance"]
    by_style = pd.DataFrame(rows).groupby("style")[metrics].mean()
    hand_off = (
        f"rerank (`{r['model']}`, top {r['top_k']}, max {r['max_per_paper']} per paper)"
        if r["enabled"]
        else f"top {r['top_k']} passages, max {r['max_per_paper']} per paper (reranker off)"
    )
    lines = [
        "# Phase 8 — Query-focused summaries with citations",
        "",
        f"{stats['n_responses']} TEST research queries (stratified by style), full flow: embed → "
        f"hybrid search → {hand_off} → `{llm['summarizer_model']}` summary (thinking off, "
        f"num_ctx {llm['num_ctx']['summarize']}) → deterministic citation check.",
        f"Judge: `{llm['judge_model']}` at temperature 0. It is the same model as the "
        "summarizer (as planned), so scores may be lenient. 95% bootstrap CIs over responses.",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {name} | {value} |" for name, value in summary_metric_rows(stats, cfg)],
        "",
        "**Median time per stage (ms)**: "
        + ", ".join(f"{k} {v:,.0f}" for k, v in stats["stage_p50_ms"].items()),
        "",
        "**By query style (means)**",
        "",
        md_table(by_style.map(lambda v: f"{v:.3f}"), index_name="Style"),
        "",
        f"Review file: `{cfg['judge']['review_csv']}` ({cfg['judge']['review_n']} responses; "
        "column `your_verdict` is for your notes).",
    ]
    return "\n".join(lines) + "\n"
