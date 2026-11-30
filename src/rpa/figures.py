"""Figures for the reports and the case-study deck (matplotlib Figure API, PNG, 1600 px wide).

Colors: one blue for a single series; blue + orange for two; gray for references. Text uses
the shared text inks from rpa.eda, never the series color.
"""

import pandas as pd
from matplotlib.figure import Figure

from rpa.config import resolve_path
from rpa.eda import TEXT_2, save_figure, style_axes

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
CURVE_COLORS = {"paper_search": BLUE, "passage_retrieval": ORANGE}


def headline_metrics(cfg: dict) -> dict[str, str]:
    """{mode: headline metric}: paper recall@k and passage evidence recall at the middle k."""
    from rpa.evaluate import paper_metrics, passage_metrics

    return {
        "paper_search": paper_metrics(cfg)[0],
        "passage_retrieval": passage_metrics(cfg)[len(cfg["eval"]["passage_k"]) // 2],
    }


def plot_loss(ax, log: list[dict]) -> None:
    """Training loss per logging step (one series)."""
    steps = [(e["step"], e["loss"]) for e in log if "loss" in e]
    ax.plot(*zip(*steps, strict=True), color=BLUE, linewidth=2)
    style_axes(ax, "Training loss (MNRL)", "step", "loss")


def plot_validation(ax, history: pd.DataFrame, results: pd.DataFrame, cfg: dict) -> None:
    """VALIDATION headline metric per epoch for both modes, with the off-the-shelf model as a
    dashed line in the same color."""
    base = results[
        (results["system"] == cfg["baselines"]["compare_to"])
        & (results["split"] == "validation")
        & (results["subset"] == "all")
    ]
    for mode, m in headline_metrics(cfg).items():
        h = history[history["mode"] == mode].sort_values("epoch")
        ax.plot(
            h["epoch"],
            h[m],
            marker="o",
            markersize=8,
            linewidth=2,
            color=CURVE_COLORS[mode],
            label=f"{mode.replace('_', ' ')} {m}",
        )
        ref = base.loc[base["mode"] == mode, m]
        if len(ref):
            ax.axhline(
                ref.iloc[0], color=CURVE_COLORS[mode], linestyle="--", linewidth=1, alpha=0.6
            )
            ax.annotate(
                "off-the-shelf",
                (h["epoch"].max(), ref.iloc[0]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="right",
                va="bottom",
                color=TEXT_2,
                fontsize=8,
            )
    style_axes(ax, "Validation, per epoch", "epoch", "score")
    ax.set_xticks(sorted(history["epoch"].unique()))
    ax.legend(frameon=False, fontsize=8, loc="center right")


def plot_training_curve(log: list[dict], history: pd.DataFrame, results: pd.DataFrame, cfg: dict):
    """Two panels: training loss; validation metrics per epoch. Saves the PNG, returns its path."""
    fig = Figure(figsize=(8, 3.4), layout="constrained")
    loss_ax, val_ax = fig.subplots(1, 2)
    plot_loss(loss_ax, log)
    plot_validation(val_ax, history, results, cfg)
    return save_figure(fig, resolve_path(cfg, cfg["training"]["figure"]))


# ---------- deck figures (Phase 10) ----------


def figure_path(cfg: dict, name: str):
    """reports/figures/<name>.png"""
    return resolve_path(cfg, cfg["paths"]["figures_dir"]) / f"{name}.png"


def hbar_with_ci(ax, labels: list[str], values, lows, highs, title: str, xlabel: str) -> None:
    """Horizontal bars (one series, top to bottom) with CI whiskers and value labels."""
    y = range(len(labels))[::-1]
    errs = [
        [v - lo for v, lo in zip(values, lows, strict=True)],
        [hi - v for v, hi in zip(values, highs, strict=True)],
    ]
    ax.barh(
        list(y),
        values,
        height=0.55,
        color=BLUE,
        xerr=errs,
        error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 3},
    )
    for yi, v, hi in zip(y, values, highs, strict=True):
        ax.text(hi + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color=TEXT_2)
    ax.set_yticks(list(y), labels)
    style_axes(ax, title, xlabel)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_xlim(0, 0.97)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])


def plot_ablation(results: pd.DataFrame, cfg: dict):
    """Ablation bars with 95% CI whiskers: paper search R@10 and passage R@3 per step (TEST)."""
    steps, metrics = cfg["eval"]["ablation"]["steps"], headline_metrics(cfg)
    sub = results[(results["split"] == "test") & (results["subset"] == "all")]
    fig = Figure(figsize=(8, 3.6), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (mode, m) in zip(axes, metrics.items(), strict=True):
        rows = [sub[(sub["system"] == s["system"]) & (sub["mode"] == mode)].iloc[0] for s in steps]
        title = (
            "Paper search (find the paper)"
            if mode == "paper_search"
            else "Passage retrieval (within the paper)"
        )
        hbar_with_ci(
            ax,
            [s["label"] for s in steps],
            [r[m] for r in rows],
            [r[f"{m}_low"] for r in rows],
            [r[f"{m}_high"] for r in rows],
            title,
            m,
        )
    return save_figure(fig, figure_path(cfg, "ablation"))


def plot_summary_quality(rows: list[dict], cfg: dict):
    """Left: faithfulness and citation accuracy by query style (+ all). Right: relevance
    scores (1–5) as counts."""
    df = pd.DataFrame(rows)
    groups = [*sorted(df["style"].unique()), "all"]
    means = {
        g: (df if g == "all" else df[df["style"] == g])[
            ["faithfulness", "citation_accuracy"]
        ].mean()
        for g in groups
    }
    fig = Figure(figsize=(8, 3.4), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[1.6, 1])
    x = range(len(groups))
    for i, (metric, color) in enumerate((("faithfulness", BLUE), ("citation_accuracy", ORANGE))):
        left.bar(
            [xi + (i - 0.5) * 0.36 for xi in x],
            [means[g][metric] for g in groups],
            width=0.34,
            color=color,
            label=metric.replace("_", " "),
        )
    left.set_xticks(list(x), [g.replace("_", "\n") for g in groups], fontsize=8)
    left.set_ylim(0, 1.18)
    left.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style_axes(left, "Judged support of claims and citations", "", "share")
    left.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    counts = df["relevance"].value_counts().reindex(range(1, 6), fill_value=0)
    right.bar(counts.index, counts.values, width=0.6, color=BLUE)
    right.set_xticks(range(1, 6))
    style_axes(right, "Query relevance (1–5)", "score", "responses")
    return save_figure(fig, figure_path(cfg, "summary_quality"))


def plot_latency(perf: dict, cfg: dict):
    """Median seconds per stage of answer_query (linear), with p50 / p95 written beside each
    bar: the LLM summary is almost all of the time."""
    stages = {k: v for k, v in perf["end_to_end_s"].items() if k not in ("queries", "total")}
    names = list(stages)[::-1]
    fig = Figure(figsize=(8, 2.8), layout="constrained")
    ax = fig.subplots()
    ax.barh(names, [stages[n]["p50"] for n in names], height=0.55, color=BLUE)
    for n in names:
        p50, p95 = stages[n]["p50"], stages[n]["p95"]
        ax.text(
            p50 + 0.3, n, f"{p50:.2f} s (p95 {p95:.2f} s)", va="center", fontsize=8, color=TEXT_2
        )
    total = perf["end_to_end_s"]["total"]
    style_axes(ax, f"Where the time goes: {total['p50']:.1f} s per query (median)", "seconds")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_xlim(0, max(stages[n]["p50"] for n in names) * 1.35)
    return save_figure(fig, figure_path(cfg, "latency_by_stage"))
