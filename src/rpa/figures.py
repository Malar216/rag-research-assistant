"""Figures for the reports (matplotlib Figure API, PNG, 1600 px wide).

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
