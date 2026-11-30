"""Hard-negative mining and MiniLM fine-tuning (Phase 5).

Flow: train_pairs.jsonl -> mine_hard_negatives() -> train_triplets.jsonl -> fine_tune_minilm()
-> one checkpoint per epoch -> select_best_checkpoint() on VALIDATION (both retrieval modes)
-> models/minilm-ft/best -> TEST rows in reports/results.csv.

Everything reads TRAIN papers only: the BM25 index for negatives holds TRAIN chunks only, and
every function that writes or reads triplets checks the split (leakage guard).
"""

import json
import logging
import os
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from rpa.baselines import bm25_index, bm25_search
from rpa.config import config_hash, resolve_path
from rpa.evaluate import covers, evidence_targets
from rpa.generate_queries import load_default_chunks
from rpa.io_utils import (
    append_jsonl,
    done_ids,
    read_jsonl,
    read_parquet,
    save_config_copy,
    write_manifest,
)
from rpa.load_data import corpus_paths

logger = logging.getLogger(__name__)


# ---------- hard negatives ----------


def triplets_path(cfg: dict) -> Path:
    """data/queries/train_triplets.jsonl"""
    return resolve_path(cfg, cfg["paths"]["queries_dir"]) / cfg["queries"]["triplets_file"]


def train_chunks(cfg: dict) -> pd.DataFrame:
    """TRAIN chunks of the default chunker, indexed 0..n-1 (row position = BM25 doc id)."""
    chunks = load_default_chunks(cfg)
    return chunks[chunks["split"] == "train"].reset_index(drop=True)


def bm25_candidates(
    query: str, index, chunks: pd.DataFrame, pos: dict, cfg: dict, evidence: set[str] = frozenset()
) -> list[int]:
    """BM25 top-``bm25_top_n`` rows for ``query``, minus the positive, (optionally) every chunk
    from the positive's paper + section, and any chunk of that paper covering an ``evidence``
    paragraph (a human question's other evidence is a positive, not a negative). Best first."""
    t = cfg["training"]
    rows, _ = bm25_search(query, index, t["bm25_top_n"], cfg["eval"]["bm25_stopwords"])
    keep = []
    for r in rows:
        c = chunks.iloc[r]
        same_paper = c["paper_id"] == pos["paper_id"]
        same_section = same_paper and c["section_raw"] == pos["section_raw"]
        is_evidence = same_paper and covers(c["para_ids"], evidence)
        if (
            c["uid"] != pos["uid"]
            and not is_evidence
            and not (t["exclude_same_section"] and same_section)
        ):
            keep.append(int(r))
    return keep


def drop_false_negatives(query: str, positive: str, negatives: list[str], reranker) -> list[bool]:
    """True for each negative the cross-encoder scores at or below the positive (keep it).

    ``reranker`` is a sentence-transformers CrossEncoder (anything with ``predict(pairs)``).
    """
    scores = np.asarray(reranker.predict([(query, positive)] + [(query, n) for n in negatives]))
    return [bool(s <= scores[0]) for s in scores[1:]]


def mine_pair(
    pair: dict, index, chunks: pd.DataFrame, by_uid: dict, cfg: dict, reranker, evidence: dict
) -> dict:
    """Hard negatives for one training pair. Returns the triplet record (may hold < max).
    ``evidence`` maps human pair ids to their question's evidence paragraph ids."""
    pos = chunks.iloc[by_uid[pair["chunk_uid"]]]
    protected = evidence.get(pair["pair_id"], frozenset())
    rows = bm25_candidates(pair["query"], index, chunks, pos, cfg, protected)
    if reranker is not None and rows:
        texts = chunks.iloc[rows]["text"].tolist()
        rows = [
            r
            for r, ok in zip(
                rows, drop_false_negatives(pair["query"], pos["text"], texts, reranker), strict=True
            )
            if ok
        ]
    rows = rows[: cfg["training"]["max_hard_negatives"]]
    negs = chunks.iloc[rows]
    return {
        "pair_id": pair["pair_id"],
        "query": pair["query"],
        "style": pair["style"],
        "source": pair["source"],
        "paper_id": pair["paper_id"],
        "split": pos["split"],
        "positive_uid": pair["chunk_uid"],
        "negative_uids": negs["uid"].tolist(),
        "negative_paper_ids": negs["paper_id"].tolist(),
        "n_candidates": len(rows),
    }


def human_evidence(cfg: dict) -> dict[str, set[str]]:
    """{human pair_id: evidence paragraph ids} for TRAIN QASPER questions."""
    questions = read_parquet(corpus_paths(cfg)[1])
    train = questions[questions["split"] == "train"]
    heading = cfg["data"]["heading_evidence"]
    return {
        f"human:{q['question_id']}": evidence_targets(q, heading) for q in train.to_dict("records")
    }


def load_reranker(cfg: dict):
    """The cross-encoder for the false-negative filter, or None when the filter is off."""
    if not cfg["training"]["false_negative_filter"]:
        return None
    from sentence_transformers import CrossEncoder

    return CrossEncoder(cfg["rerank"]["model"], device=cfg["device"])


def mine_hard_negatives(cfg: dict) -> dict:
    """Stage entry point: mine negatives for every training pair (resumable by pair_id).

    Appends to data/queries/train_triplets.jsonl, writes its manifest, returns the counts.
    Raises if a pair or a negative is not from a TRAIN paper.
    """
    out = triplets_path(cfg)
    pairs = read_jsonl(
        resolve_path(cfg, cfg["paths"]["queries_dir"]) / cfg["queries"]["train_pairs_file"]
    )
    chunks = train_chunks(cfg)
    by_uid = {uid: i for i, uid in enumerate(chunks["uid"])}
    missing = [p["pair_id"] for p in pairs if p["chunk_uid"] not in by_uid]
    if missing:
        raise ValueError(f"{len(missing)} training pairs point outside TRAIN chunks: {missing[:3]}")
    evidence = human_evidence(cfg)
    done = done_ids(out, "pair_id")
    todo = [p for p in pairs if p["pair_id"] not in done]
    logger.info("hard negatives: %d pairs, %d done, %d to mine", len(pairs), len(done), len(todo))
    index, reranker = (
        bm25_index(chunks["text"].tolist(), cfg["eval"]["bm25_stopwords"]),
        load_reranker(cfg),
    )
    start, batch = time.perf_counter(), []
    for i, pair in enumerate(todo, 1):
        batch.append(mine_pair(pair, index, chunks, by_uid, cfg, reranker, evidence))
        if len(batch) == cfg["training"]["mine_log_every"] or i == len(todo):
            for row in batch:
                append_jsonl(row, out)
            batch = []
            logger.info(
                "hard negatives: %d/%d (%.0f pairs/min)",
                i,
                len(todo),
                i / (time.perf_counter() - start) * 60,
            )
    return write_triplet_manifest(cfg, out)


def write_triplet_manifest(cfg: dict, out: Path) -> dict:
    """Counts of the triplet file (+ how many rows have the full number of negatives)."""
    rows = read_jsonl(out)
    n_neg = np.array([len(r["negative_uids"]) for r in rows])
    counts = {
        "rows": len(rows),
        "full_negatives": int((n_neg == cfg["training"]["max_hard_negatives"]).sum()),
        **{
            f"rows_with_{k}_negatives": int((n_neg == k).sum()) for k in range(int(n_neg.max()) + 1)
        },
        "same_paper_negatives": int(
            sum(p == r["paper_id"] for r in rows for p in r["negative_paper_ids"])
        ),
    }
    inputs = [cfg["queries"]["train_pairs_file"], cfg["chunking"]["default"]]
    extra = {"false_negative_filter": cfg["training"]["false_negative_filter"]}
    write_manifest(out, inputs, cfg, counts, extra=extra)
    return counts


# ---------- training data ----------


def triplet_table(triplets: list[dict], chunks: pd.DataFrame, n_neg: int) -> pd.DataFrame:
    """Rows with exactly ``n_neg`` negatives as columns anchor, positive, negative_1..n,
    plus paper_id (used only for batching). Raises on any non-TRAIN paper."""
    text = dict(zip(chunks["uid"], chunks["text"], strict=True))
    split = dict(zip(chunks["paper_id"], chunks["split"], strict=False))
    rows = []
    for t in triplets:
        if {split.get(p) for p in [t["paper_id"], *t["negative_paper_ids"]]} != {"train"}:
            raise ValueError(f"non-TRAIN paper in triplet {t['pair_id']}")
        if len(t["negative_uids"]) < n_neg:
            continue
        negs = {f"negative_{i + 1}": text[u] for i, u in enumerate(t["negative_uids"][:n_neg])}
        rows.append(
            {
                "anchor": t["query"],
                "positive": text[t["positive_uid"]],
                **negs,
                "paper_id": t["paper_id"],
            }
        )
    return pd.DataFrame(rows)


def paper_unique_batches(dataset, paper_ids: list[str], **kwargs):
    """A NoDuplicatesBatchSampler over the training columns plus each row's paper_id.

    The sampler rejects a row whose values already occur in the batch; with the paper id as
    one of those values, a second pair from the same paper waits for a later batch.
    """
    from sentence_transformers.base.sampler import NoDuplicatesBatchSampler

    return NoDuplicatesBatchSampler(dataset.add_column("paper_id", paper_ids), **kwargs)


def paper_unique_sampler(paper_ids: list[str]):
    """batch_sampler for the trainer: no two rows of one paper, and no repeated text, per
    batch. A functools.partial of a module-level function, so checkpoints can pickle it."""
    return partial(paper_unique_batches, paper_ids=paper_ids)


# ---------- fine-tuning ----------


def new_run_id(cfg: dict) -> str:
    """<yyyymmdd-hhmm>-<hash of the training config>"""
    return f"{datetime.now():%Y%m%d-%H%M}-{config_hash(cfg['training'])[:6]}"


def make_loss(model, cfg: dict):
    """MultipleNegativesRankingLoss, or its cached variant when configured (less memory)."""
    from sentence_transformers import losses

    t = cfg["training"]
    if t["loss"] == "CachedMultipleNegativesRankingLoss":
        return losses.CachedMultipleNegativesRankingLoss(
            model, mini_batch_size=t["mini_batch_size"]
        )
    if t["loss"] == "MultipleNegativesRankingLoss":
        return losses.MultipleNegativesRankingLoss(model)
    raise ValueError(f"unknown loss {t['loss']!r}")


def training_args(cfg: dict, out_dir: Path, paper_ids: list[str], max_steps: int | None):
    """SentenceTransformerTrainingArguments from config: one checkpoint per epoch, fixed seed."""
    from sentence_transformers import SentenceTransformerTrainingArguments
    from sentence_transformers.base.sampler import BatchSamplers

    t = cfg["training"]
    sampler = (
        paper_unique_sampler(paper_ids)
        if t["no_duplicate_papers_in_batch"]
        else BatchSamplers.NO_DUPLICATES
    )
    return SentenceTransformerTrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=t["epochs"],
        max_steps=max_steps or -1,
        per_device_train_batch_size=t["batch_size"],
        learning_rate=t["learning_rate"],
        warmup_steps=t["warmup_ratio"],  # a float < 1 is a ratio in transformers 5
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        batch_sampler=sampler,
        logging_steps=t["logging_steps"],
        save_strategy="no" if max_steps else "epoch",
        report_to="none",
        dataloader_pin_memory=False,
    )


def fine_tune_minilm(triplets: list[dict], cfg: dict, run_dir: Path, max_steps: int | None = None):
    """Fine-tune MiniLM on (query, positive, hard negatives) with MNRL. One checkpoint per
    epoch in ``run_dir``; resumes from the last checkpoint. ``max_steps`` = short benchmark run.

    Returns the trainer's log history (loss per logging step).
    """
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer

    from rpa.embed import pick_device

    t = cfg["training"]
    table = triplet_table(triplets, train_chunks(cfg), t["max_hard_negatives"])
    model = SentenceTransformer(
        t["base_model"],
        device=pick_device(cfg["device"]),
        model_kwargs={"attn_implementation": t["attn_implementation"]},
    )
    model.max_seq_length = t["max_seq_length"]
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args(cfg, run_dir, table["paper_id"].tolist(), max_steps),
        train_dataset=Dataset.from_pandas(table.drop(columns="paper_id"), preserve_index=False),
        loss=make_loss(model, cfg),
    )
    resume = not max_steps and any(run_dir.glob("checkpoint-*"))
    logger.info("training on %d rows (%s), resume=%s", len(table), run_dir.name, resume)
    trainer.train(resume_from_checkpoint=resume or None)
    return trainer.state.log_history


# ---------- checkpoint selection and evaluation ----------


def checkpoint_epochs(run_dir: Path) -> list[tuple[float, Path]]:
    """[(epoch, checkpoint dir)] sorted by epoch, read from each checkpoint's trainer_state."""
    out = []
    for ckpt in run_dir.glob("checkpoint-*"):
        state = json.loads((ckpt / "trainer_state.json").read_text())
        out.append((round(state["epoch"], 2), ckpt))
    return sorted(out)


def ft_spec(cfg: dict, model_path: Path) -> dict:
    """Baseline-style system spec for a fine-tuned checkpoint (same settings as MiniLM)."""
    from rpa.embed import encoder_spec

    return encoder_spec(cfg, model_path)


def validation_history(cfg: dict, run_dir: Path, data: dict) -> pd.DataFrame:
    """Evaluate every epoch checkpoint on VALIDATION in both modes. One row per epoch x mode."""
    from rpa.evaluate import evaluate_systems

    rows = []
    for epoch, ckpt in checkpoint_epochs(run_dir):
        specs = {f"minilm-ft-e{epoch:g}": ft_spec(cfg, ckpt)}
        summary, _ = evaluate_systems(cfg, specs, ["validation"], data)
        rows += [
            {**r, "run_id": run_dir.name, "epoch": epoch, "checkpoint": ckpt.name}
            for r in summary
            if r["subset"] == "all"
        ]
    return pd.DataFrame(rows)


def select_best_checkpoint(cfg: dict, history: pd.DataFrame, run_dir: Path) -> Path:
    """Best epoch on the configured VALIDATION metric (ties: earlier epoch). Points the
    ``best_link`` symlink at it and returns the checkpoint dir."""
    t = cfg["training"]
    sel = history[history["mode"] == t["select_mode"]].sort_values("epoch")
    best = sel.loc[sel[t["select_metric"]].idxmax()]
    ckpt = run_dir / best["checkpoint"]
    link = resolve_path(cfg, t["best_link"])
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.relpath(ckpt.resolve(), link.parent.resolve()))  # survives a move
    (run_dir / "best.json").write_text(
        json.dumps(
            {
                "epoch": float(best["epoch"]),
                "checkpoint": ckpt.name,
                t["select_metric"]: float(best[t["select_metric"]]),
            },
            indent=2,
        )
    )
    logger.info(
        "best checkpoint: %s (epoch %g, %s %.3f)",
        ckpt.name,
        best["epoch"],
        t["select_metric"],
        best[t["select_metric"]],
    )
    return ckpt


def trained_with_current_config(cfg: dict) -> bool:
    """True if ``training.best_link`` points to a checkpoint whose run used today's
    ``training`` settings (compared through the run's saved config)."""
    import yaml

    link = resolve_path(cfg, cfg["training"]["best_link"])
    saved = link.resolve().parent / "config" / "config.yaml"
    if not (link.exists() and saved.exists()):
        return False
    return config_hash(yaml.safe_load(saved.read_text())["training"]) == config_hash(
        cfg["training"]
    )


def run_training(
    cfg: dict,
    run_id: str | None = None,
    benchmark_steps: int | None = None,
    force: bool = False,
) -> dict:
    """Stage entry point: fine-tune, pick the best epoch on VALIDATION, evaluate it on both
    splits (system ``minilm-ft`` in results.csv), plot the curve. Resumable with ``run_id``.

    ``benchmark_steps``: only train that many steps in a scratch run and report seconds/step.
    Skips (returns {"skipped": True}) when the best checkpoint already matches the training
    config, unless ``force`` or a ``run_id`` is given.
    """
    from rpa.evaluate import evaluate_systems, load_eval_data, save_results

    if not (run_id or benchmark_steps or force) and trained_with_current_config(cfg):
        best = resolve_path(cfg, cfg["training"]["best_link"]).resolve()
        logger.info("train: %s already trained with these settings; skipping", best)
        return {"skipped": True, "best": str(best)}
    triplets = read_jsonl(triplets_path(cfg))
    root = resolve_path(cfg, cfg["training"]["output_dir"])
    if benchmark_steps:
        return benchmark(cfg, triplets, root / "_benchmark", benchmark_steps)
    run_dir = root / (run_id or new_run_id(cfg))
    save_config_copy(cfg, run_dir / "config")
    log = fine_tune_minilm(triplets, cfg, run_dir)
    (run_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    data = load_eval_data(cfg)
    history = validation_history(cfg, run_dir, data)
    history.to_csv(run_dir / "validation_history.csv", index=False)
    resolve_path(cfg, cfg["training"]["history_file"]).parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(resolve_path(cfg, cfg["training"]["history_file"]), index=False)
    best = select_best_checkpoint(cfg, history, run_dir)
    rows, per_query = evaluate_systems(
        cfg, {"minilm-ft": ft_spec(cfg, best)}, cfg["baselines"]["splits"], data
    )
    results, _ = save_results(cfg, [{**r, "run_id": run_dir.name} for r in rows], per_query)
    from rpa.figures import plot_training_curve

    figure = plot_training_curve(log, history, results, cfg)
    return {
        "run_id": run_dir.name,
        "best": best.name,
        "figure": str(figure),
        "rows": [{k: r[k] for k in ("system", "mode", "split", "n")} for r in rows],
    }


def benchmark(cfg: dict, triplets: list[dict], out_dir: Path, steps: int) -> dict:
    """Train ``steps`` steps (no checkpoint) and project the full run from seconds per step."""
    t = cfg["training"]
    log = fine_tune_minilm(triplets, cfg, out_dir, max_steps=steps)
    per_step = log[-1]["train_runtime"] / steps  # trainer's own timing (excludes model loading)
    rows = len(triplet_table(triplets, train_chunks(cfg), t["max_hard_negatives"]))
    steps_per_epoch = int(np.ceil(rows / t["batch_size"]))
    return {
        "seconds_per_step": round(per_step, 2),
        "rows": rows,
        "steps_per_epoch": steps_per_epoch,
        "pairs_per_s": round(t["batch_size"] / per_step, 1),
        "projected_minutes": round(per_step * steps_per_epoch * t["epochs"] / 60, 1),
    }
