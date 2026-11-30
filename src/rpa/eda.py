"""Exploratory data analysis of the normalized QASPER corpus: reports/eda.md plus PNG figures.

Token counts use the MiniLM WordPiece tokenizer without special tokens. "Over 256" means more
than 254 content tokens, i.e. the text no longer fits in 256 once [CLS] and [SEP] are added.
"""

import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rpa.config import resolve_path
from rpa.embed import count_tokens, load_tokenizer
from rpa.io_utils import read_parquet, save_config_copy
from rpa.load_data import corpus_paths

logger = logging.getLogger(__name__)

SPECIAL_TOKENS = 2  # [CLS] + [SEP]
SERIES = "#257de0"
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"


def split_counts(papers: pd.DataFrame, questions: pd.DataFrame) -> pd.DataFrame:
    """Papers and questions per split, plus a total row."""
    df = pd.DataFrame(
        {"papers": papers.groupby("split").size(), "questions": questions.groupby("split").size()}
    ).reindex(["train", "validation", "test"])
    df.loc["total"] = df.sum()
    return df.astype(int)


def text_units(papers: pd.DataFrame) -> pd.DataFrame:
    """One row per paragraph and per section: paper_id, level, unit_id, section_name, text, prefix.

    ``prefix`` is the ``title | section`` header a chunk would carry.
    """
    rows = []
    for p in papers.itertuples():
        for si, sec in enumerate(p.sections):
            name, paras = sec["section_name"], list(sec["paragraphs"])
            prefix = f"{p.title} | {name}"
            for pi, text in enumerate(paras):
                rows.append((p.paper_id, "paragraph", f"s{si}p{pi}", name, text, prefix))
            if paras:
                rows.append((p.paper_id, "section", f"s{si}", name, "\n".join(paras), prefix))
    return pd.DataFrame(
        rows, columns=["paper_id", "level", "unit_id", "section_name", "text", "prefix"]
    )


def add_token_counts(units: pd.DataFrame, tokenizer, budget: int) -> pd.DataFrame:
    """Add n_tokens, n_tokens_prefixed and over-budget flags (budget = content tokens)."""
    out = units.copy()
    out["n_tokens"] = count_tokens(tokenizer, out["text"].tolist())
    prefix_tokens = count_tokens(tokenizer, out["prefix"].tolist()) + 1  # +1 for the separator
    out["n_tokens_prefixed"] = out["n_tokens"] + prefix_tokens
    out["over"] = out["n_tokens"] > budget
    out["over_prefixed"] = out["n_tokens_prefixed"] > budget
    return out


def length_summary(units: pd.DataFrame) -> pd.DataFrame:
    """Percentiles and over-budget shares of token length, per level (paragraph / section)."""

    def summarize(g: pd.DataFrame) -> pd.Series:
        q = g["n_tokens"].quantile([0.5, 0.9, 0.95, 0.99])
        return pd.Series(
            {
                "count": len(g),
                "p50": q[0.5],
                "p90": q[0.9],
                "p95": q[0.95],
                "p99": q[0.99],
                "max": g["n_tokens"].max(),
                "share_over_256": g["over"].mean(),
                "share_over_256_with_prefix": g["over_prefixed"].mean(),
                "share_under_40": (g["n_tokens"] < 40).mean(),
            }
        )

    return units.groupby("level")[units.columns].apply(summarize)


def top_section_names(papers: pd.DataFrame, n: int) -> pd.Series:
    """Top-level section names (before ' ::: ', lowercased) by number of papers that use them."""
    names = Counter(
        name
        for secs in papers["sections"]
        for name in {sec["section_name"].split(":::")[0].strip().lower() for sec in secs}
    )
    return pd.Series(dict(names.most_common(n)), name="papers")


REASON_LABELS = {
    "unanswerable": "unanswerable",
    "table_figure_only": "table/figure-only evidence",
    "heading_only": "heading-only evidence",
    "no_evidence": "no evidence marked",
    "": "eligible (scored)",
}


def question_categories(questions: pd.DataFrame) -> pd.DataFrame:
    """Counts and shares of questions per ``exclusion_reason`` (set by the config rules)."""
    counts = questions["exclusion_reason"].value_counts()
    rows = {label: int(counts.get(reason, 0)) for reason, label in REASON_LABELS.items()}
    df = pd.DataFrame({"questions": rows})
    df["share"] = df["questions"] / len(questions)
    return df


def evidence_truncation(
    questions: pd.DataFrame, units: pd.DataFrame, tokenizer, budget: int
) -> dict:
    """How often truncating a prefixed paragraph at ``budget`` would cut off the answer.

    Looks at text-evidence paragraphs of eligible questions; for each highlighted span inside an
    over-budget evidence paragraph, checks whether the span ends after the cut.
    Output: dict of counts and shares.
    """
    paras = units[units["level"] == "paragraph"].set_index(["paper_id", "unit_id"])
    q = questions[questions["eval_eligible"]]
    ev_keys = {(r.paper_id, pid) for r in q.itertuples() for pid in r.evidence_para_ids}
    ev = paras.loc[sorted(ev_keys)]
    spans_in_long = spans_cut = 0
    for r in q.itertuples():
        for pid in r.evidence_para_ids:
            row = paras.loc[(r.paper_id, pid)]
            if not row["over_prefixed"]:
                continue
            room = budget - (row["n_tokens_prefixed"] - row["n_tokens"])
            for h in r.highlighted_evidence:
                if h in row["text"]:
                    spans_in_long += 1
                    end = len(
                        tokenizer(
                            row["text"][: row["text"].index(h) + len(h)], add_special_tokens=False
                        )["input_ids"]
                    )
                    spans_cut += end > room
    return {
        "evidence_paragraphs": len(ev),
        "evidence_paragraphs_over_budget": int(ev["over_prefixed"].sum()),
        "share_over_budget": float(ev["over_prefixed"].mean()),
        "all_paragraphs_share_over_budget": float(paras["over_prefixed"].mean()),
        "highlighted_spans_in_long_evidence": spans_in_long,
        "highlighted_spans_cut_off": int(spans_cut),
        "share_cut_off": spans_cut / max(spans_in_long, 1),
    }


# ---------- figures ----------


def style_axes(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Apply the shared recessive axis style: light grid, no top/right spines, text inks."""
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)


def save_figure(fig, path: Path) -> Path:
    """Save a figure as PNG (1600 px wide at 200 dpi) and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return path


def plot_split_counts(counts: pd.DataFrame, path: Path) -> Path:
    """Two side-by-side bar panels: papers and questions per split, with value labels."""
    fig = Figure(layout="constrained", figsize=(8, 3.6))
    axes = fig.subplots(1, 2)
    data = counts.drop(index="total")
    for ax, col in zip(axes, ["papers", "questions"], strict=True):
        bars = ax.bar(data.index, data[col], color=SERIES, width=0.55)
        ax.bar_label(bars, labels=[f"{v:,}" for v in data[col]], color=TEXT, fontsize=9, padding=3)
        style_axes(ax, f"{col.capitalize()} per split (total {counts.loc['total', col]:,})")
    return save_figure(fig, path)


def plot_length_hist(units: pd.DataFrame, budget: int, path: Path) -> Path:
    """Histograms (log-x) of paragraph and section length with the 256-token limit marked."""
    fig = Figure(layout="constrained", figsize=(8, 3.8))
    fig.suptitle(
        "Length in MiniLM tokens, incl. title | section prefix",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=12,
    )
    for ax, level in zip(fig.subplots(1, 2), ["paragraph", "section"], strict=True):
        g = units[units["level"] == level]
        bins = np.logspace(1, np.log10(max(g["n_tokens_prefixed"].max(), 100)), 45)
        ax.hist(g["n_tokens_prefixed"], bins=bins, color=SERIES, edgecolor="white", linewidth=0.5)
        ax.set_xscale("log")
        ax.axvline(budget, color=REF, linestyle="--", linewidth=1.2)
        ax.text(
            0.98,
            0.95,
            f"256 limit (dashed)\n{g['over_prefixed'].mean():.1%} over",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=TEXT,
            fontsize=9,
        )
        style_axes(ax, f"{level.capitalize()}s (n={len(g):,})", "tokens (log scale)", "count")
    return save_figure(fig, path)


def plot_sections_per_paper(papers: pd.DataFrame, path: Path) -> Path:
    """Histogram of the number of (sub)sections per paper, median marked."""
    n = papers["sections"].map(len)
    fig = Figure(layout="constrained", figsize=(8, 3.6))
    ax = fig.subplots()
    ax.hist(n, bins=range(0, n.max() + 2), color=SERIES, edgecolor="white", linewidth=0.5)
    ax.axvline(n.median(), color=REF, linestyle="--", linewidth=1.2)
    ax.text(
        0.98,
        0.95,
        f"median {n.median():.0f} (dashed)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=TEXT,
        fontsize=9,
    )
    style_axes(ax, "Sections per paper (subsections counted separately)", "sections", "papers")
    return save_figure(fig, path)


def plot_top_sections(names: pd.Series, path: Path) -> Path:
    """Horizontal bars of the most common top-level section names (papers using each)."""
    fig = Figure(layout="constrained", figsize=(8, 7.5))
    ax = fig.subplots()
    s = names.iloc[::-1]
    bars = ax.barh(s.index, s.values, color=SERIES, height=0.6)
    ax.bar_label(bars, labels=[f"{v:,}" for v in s.values], color=TEXT_2, fontsize=8, padding=3)
    style_axes(ax, f"Top {len(names)} section names (papers using each)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return save_figure(fig, path)


def plot_question_categories(cats: pd.DataFrame, path: Path) -> Path:
    """Horizontal bars of question categories with share labels."""
    fig = Figure(layout="constrained", figsize=(8, 2.8))
    ax = fig.subplots()
    s = cats.iloc[::-1]
    bars = ax.barh(s.index, s["questions"], color=SERIES, height=0.55)
    ax.bar_label(
        bars,
        labels=[f"{n:,} ({sh:.1%})" for n, sh in zip(s["questions"], s["share"], strict=True)],
        color=TEXT,
        fontsize=9,
        padding=3,
    )
    style_axes(ax, "QASPER questions: scored vs. excluded (and why)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, s["questions"].max() * 1.3)
    return save_figure(fig, path)


# ---------- report ----------


def md_table(df: pd.DataFrame, pct_cols: tuple[str, ...] = (), index_name: str = "") -> str:
    """Render a DataFrame as a Markdown table; ``pct_cols`` are shown as percentages."""

    def fmt(col: str, v) -> str:
        if col in pct_cols:
            return f"{v:.1%}"
        if isinstance(v, float | np.floating):
            return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.1f}"
        return f"{v:,}" if isinstance(v, int | np.integer) else str(v)

    header = [index_name or (df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [fmt(c, row[c]) for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report_texts(stats: dict) -> dict[str, str]:
    """The prose paragraphs of the EDA report, filled from ``stats``."""
    t, sp = stats["truncation"], stats["sections_per_paper"]
    intro = (
        f"Source: `{stats['source']}`. Tokens: `{stats['tokenizer']}` WordPiece without "
        "special tokens. **Over 256** means more than 254 content tokens, so the text no "
        "longer fits in 256 once [CLS] and [SEP] are added. *With prefix* adds the "
        "`title | section` header that every chunk will carry."
    )
    sections = (
        "QASPER flattens subsections into their own sections (`Parent ::: Child`). "
        f"Sections per paper: median {sp['p50']:.0f}, p90 {sp['p90']:.0f}, max {sp['max']:.0f}. "
        f"Papers with no body text (abstract only): {', '.join(stats['no_body']) or 'none'}."
    )
    truncation = (
        f"- Text-evidence paragraphs of eligible questions: {t['evidence_paragraphs']:,}. "
        f"{t['evidence_paragraphs_over_budget']:,} ({t['share_over_budget']:.1%}) exceed the "
        f"limit with prefix, vs {t['all_paragraphs_share_over_budget']:.1%} of all paragraphs.\n"
        f"- Highlighted answer spans inside those paragraphs: "
        f"{t['highlighted_spans_in_long_evidence']:,}. "
        f"**{t['highlighted_spans_cut_off']:,} ({t['share_cut_off']:.0%}) end after the cut** "
        "and would be lost by truncation. So chunks are built to fit 256 tokens instead of being "
        "truncated; Phase 2 compared seven chunkers and chose fixed-256."
    )
    questions = (
        f"Rules from config: answerable rule `{stats['answerable_rule']}` (any = at least one "
        "annotator answered; majority; all), heading evidence "
        f"`{stats['heading_evidence']}`. Evidence is the union over the annotators who "
        "answered. Only *eligible* questions are scored; the rest are excluded for the reason "
        "shown."
    )
    evidence = "Evidence strings by type: " + ", ".join(
        f"{k} {v:,}" for k, v in stats["evidence_types"].items()
    )
    return {
        "intro": intro,
        "sections": sections,
        "truncation": truncation,
        "questions": questions,
        "evidence": evidence + ".",
    }


def render_report(stats: dict, figures: dict[str, Path], report_dir: Path) -> str:
    """Assemble reports/eda.md from computed stats and figure paths (relative links)."""
    rel = {k: p.relative_to(report_dir).as_posix() for k, p in figures.items()}
    pct = ("share_over_256", "share_over_256_with_prefix", "share_under_40")
    txt = report_texts(stats)
    parts = [
        "# QASPER exploratory data analysis",
        txt["intro"],
        "## Papers and questions per split",
        md_table(stats["splits"], index_name="split"),
        f"![Papers and questions per split]({rel['splits']})",
        "## Sections per paper",
        txt["sections"],
        f"![Sections per paper]({rel['sections']})",
        "## Section and paragraph length (MiniLM tokens)",
        md_table(stats["lengths"], pct_cols=pct, index_name="level"),
        f"![Length distributions]({rel['lengths']})",
        "### Does truncation at 256 lose answers?",
        txt["truncation"],
        f"## Top {len(stats['top_sections'])} section names",
        f"![Top section names]({rel['top_sections']})",
        md_table(stats["top_sections"].to_frame(), index_name="section name"),
        "## Questions excluded from passage-retrieval scoring",
        txt["questions"],
        md_table(stats["categories"], pct_cols=("share",), index_name="category"),
        f"![Question categories]({rel['categories']})",
        txt["evidence"],
    ]
    return "\n\n".join(parts) + "\n"


def compute_stats(papers: pd.DataFrame, questions: pd.DataFrame, cfg: dict) -> tuple:
    """Compute every EDA number. Output: (stats dict, units DataFrame with token counts)."""
    tok_name = cfg["chunking"]["tokenizer"]
    tokenizer = load_tokenizer(tok_name)
    budget = cfg["eda"]["token_threshold"] - SPECIAL_TOKENS
    units = add_token_counts(text_units(papers), tokenizer, budget)
    n_sections = papers["sections"].map(len)
    stats = {
        "source": f"{cfg['data']['hf_dataset']}@{cfg['data']['hf_revision']}",
        "tokenizer": tok_name,
        "splits": split_counts(papers, questions),
        "sections_per_paper": n_sections.quantile([0.5, 0.9]).set_axis(["p50", "p90"]).to_dict()
        | {"max": n_sections.max()},
        "lengths": length_summary(units),
        "no_body": sorted(set(papers["paper_id"]) - set(units["paper_id"])),
        "truncation": evidence_truncation(questions, units, tokenizer, budget),
        "top_sections": top_section_names(papers, cfg["eda"]["top_section_names"]),
        "categories": question_categories(questions),
        "answerable_rule": cfg["data"]["answerable_rule"],
        "heading_evidence": cfg["data"]["heading_evidence"],
        "evidence_types": questions["evidence_types"].explode().value_counts().to_dict(),
    }
    return stats, units


def run_eda(cfg: dict) -> Path:
    """Stage entry point: read the corpus, compute stats, write figures and reports/eda.md.

    Side effects: writes reports/eda.md, reports/figures/eda_*.png and reports/eda_config.yaml.
    Returns the report path.
    """
    papers_path, questions_path = corpus_paths(cfg)
    papers, questions = read_parquet(papers_path), read_parquet(questions_path)
    stats, units = compute_stats(papers, questions, cfg)
    report_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    fig_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    budget = cfg["eda"]["token_threshold"] - SPECIAL_TOKENS
    figures = {
        "splits": plot_split_counts(stats["splits"], fig_dir / "eda_splits.png"),
        "sections": plot_sections_per_paper(papers, fig_dir / "eda_sections_per_paper.png"),
        "lengths": plot_length_hist(units, budget, fig_dir / "eda_token_lengths.png"),
        "top_sections": plot_top_sections(stats["top_sections"], fig_dir / "eda_top_sections.png"),
        "categories": plot_question_categories(stats["categories"], fig_dir / "eda_questions.png"),
    }
    report = report_dir / "eda.md"
    report.write_text(render_report(stats, figures, report_dir))
    save_config_copy(cfg, report_dir / "eda_config")
    logger.info("Wrote %s and %d figures", report, len(figures))
    return report
