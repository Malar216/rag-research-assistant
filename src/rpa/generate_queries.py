"""Training questions and test research queries.

Two steps, so the slow part runs once and the cheap part can be redone:
1. Generation (Ministral 3 8B via llm.py), resumable: one JSONL line per chunk / paper in
   ``raw_*.jsonl``; finished ids are skipped on rerun.
2. Build: filters, QASPER human pairs, final ``train_pairs.jsonl`` / ``test_queries.jsonl``,
   the hand-check CSV and manifests with counts.

Leakage rule: training questions come from TRAIN papers only; test queries from TEST papers.
"""

import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rpa.chunk import variant_dir
from rpa.config import resolve_path
from rpa.io_utils import (
    append_jsonl,
    done_ids,
    read_jsonl,
    read_parquet,
    write_jsonl,
    write_manifest,
)
from rpa.llm import generate_json, llm_options, load_prompt, string_schema
from rpa.load_data import corpus_paths

logger = logging.getLogger(__name__)

TRAIN_STYLES = ("keyword_query", "natural_question")
TEST_STYLES = ("keyword_query", "natural_question", "concept_paraphrase")


# ---------- inputs ----------


def load_default_chunks(cfg: dict) -> pd.DataFrame:
    """Chunks of the configured default chunker (``chunking.default``)."""
    return read_parquet(variant_dir(cfg, cfg["chunking"]["default"]) / "chunks.parquet")


def sample_train_chunks(chunks: pd.DataFrame, cfg: dict, n: int | None = None) -> pd.DataFrame:
    """Stratified sample of TRAIN chunks with at least ``min_chunk_tokens`` tokens.

    Every chunk gets a seeded random key; chunks are ordered by their key's percentile within
    their stratum (``queries.stratify_by``). The first ``n`` are therefore proportional to the
    strata, and samples are nested: the first 3,000 of a 6,000 sample are the 3,000 sample,
    so a resumable run can be topped up later without wasting finished items.
    """
    q = cfg["queries"]
    n = n or q["train_chunk_sample"]
    pool = chunks[(chunks["split"] == "train") & (chunks["n_tokens"] >= q["min_chunk_tokens"])]
    rng = np.random.default_rng(cfg["seed"])
    pool = pool.assign(_key=rng.random(len(pool)))
    pool = pool.assign(_pct=pool.groupby(q["stratify_by"])["_key"].rank(pct=True))
    ordered = pool.sort_values(["_pct", "_key"]).drop(columns=["_key", "_pct"])
    return ordered.head(n).reset_index(drop=True)


def passage_body(chunk: dict) -> str:
    """Chunk text without its first line (the title prefix)."""
    return chunk["text"].split("\n", 1)[-1]


def title_words(title: str, stopwords: list[str]) -> list[str]:
    """Content words of a title (lowercase, 3+ characters, not stopwords), in order."""
    found = re.findall(r"[a-z0-9]+", title.lower())
    return list(dict.fromkeys(w for w in found if len(w) > 2 and w not in set(stopwords)))


def raw_path(cfg: dict, out_dir: Path, kind: str) -> Path:
    """Raw generation file for ``kind`` (train | test | validation), named after its prompt
    version. Validation queries use the test prompt, so the file is raw_validation_<test stem>."""
    prompt = cfg["queries"]["train_prompt" if kind == "train" else "test_prompt"]
    return out_dir / f"raw_{kind}_{Path(prompt).stem}.jsonl"


def eval_queries_path(cfg: dict, out_dir: Path, split: str) -> Path:
    """Final evaluation-query file for ``split`` (test_queries.jsonl / val_queries.jsonl)."""
    return out_dir / cfg["queries"]["eval_query_files"][split]


def section_names(paper: dict) -> str:
    """Distinct top-level section names of a paper, in order, comma-separated."""
    names = dict.fromkeys(s["section_name"].split(":::")[0].strip() for s in paper["sections"])
    return ", ".join(n for n in names if n)


# ---------- generation (one LLM call per item) ----------


def make_train_questions(chunk: dict, cfg: dict, template) -> dict:
    """Two standalone questions (keyword + natural) for one TRAIN chunk. Returns a raw record."""
    if chunk["split"] != "train":
        raise ValueError(f"training questions only from TRAIN chunks, got {chunk['split']}")
    prompt = template.substitute(
        title=chunk["title"], section=chunk["section_raw"], passage=passage_body(chunk)
    )
    model = cfg["llm"]["synthetic_model"]
    out = generate_json(
        prompt, model, string_schema(*TRAIN_STYLES), **llm_options(cfg, "synthetic")
    )
    return {
        "uid": chunk["uid"],
        "paper_id": chunk["paper_id"],
        "split": chunk["split"],
        "section": chunk["section"],
        "model": model,
        "prompt": cfg["queries"]["train_prompt"],
        **{k: out[k].strip() for k in TRAIN_STYLES},
        **out["_llm"],
    }


def make_test_queries(paper: dict, cfg: dict, template) -> dict:
    """Three standalone research queries for one TEST (or VALIDATION, for model selection)
    paper. Returns a raw record. Never runs on TRAIN papers."""
    if paper["split"] == "train" or paper["split"] not in cfg["queries"]["eval_query_files"]:
        raise ValueError(f"eval queries only from TEST/VALIDATION papers, got {paper['split']}")
    prompt = template.substitute(
        title=paper["title"],
        abstract=paper["abstract"][: cfg["queries"]["test_abstract_max_chars"]],
        sections=section_names(paper),
        title_words=", ".join(title_words(paper["title"], cfg["queries"]["title_stopwords"])),
    )
    model = cfg["llm"]["synthetic_model"]
    out = generate_json(prompt, model, string_schema(*TEST_STYLES), **llm_options(cfg, "synthetic"))
    return {
        "paper_id": paper["paper_id"],
        "split": paper["split"],
        "model": model,
        "prompt": cfg["queries"]["test_prompt"],
        **{k: out[k].strip() for k in TEST_STYLES},
        **out["_llm"],
    }


def run_generation(items: list[dict], make_fn, out_path: Path, key: str, label: str) -> dict:
    """Call ``make_fn(item)`` for every item not yet in ``out_path`` (resumable checkpointing).

    Appends one JSONL line per finished item. Logs progress, items/min and ETA every 25 items.
    Returns run stats: done before, generated now, seconds, items per minute, mean tok/s.
    """
    finished = done_ids(out_path, key)
    todo = [it for it in items if str(it[key]) not in finished]
    logger.info(
        "%s: %d items, %d already done, %d to generate",
        label,
        len(items),
        len(items) - len(todo),
        len(todo),
    )
    start, speeds = time.time(), []
    for i, item in enumerate(todo, 1):
        record = make_fn(item)
        append_jsonl(record, out_path)
        speeds.append(record["tokens_per_s"])
        if i % 25 == 0 or i == len(todo):
            rate = i / (time.time() - start) * 60
            logger.info(
                "%s: %d/%d (%.1f items/min, %.1f tok/s, ETA %.0f min)",
                label,
                i,
                len(todo),
                rate,
                sum(speeds) / len(speeds),
                (len(todo) - i) / rate,
            )
    seconds = time.time() - start
    return {
        "label": label,
        "done_before": len(items) - len(todo),
        "generated": len(todo),
        "seconds": round(seconds, 1),
        "items_per_min": round(len(todo) / seconds * 60, 2) if todo else None,
        "mean_tokens_per_s": round(sum(speeds) / len(speeds), 1) if speeds else None,
    }


# ---------- filters ----------


def words(text: str) -> list[str]:
    """Lowercase word tokens (letters/digits)."""
    return re.findall(r"\w+", text.lower())


def shares_ngram(query: str, source: str, n: int) -> bool:
    """True if ``query`` and ``source`` share a run of ``n`` or more consecutive words."""
    q = words(query)
    if len(q) < n:
        return False
    src = " " + " ".join(words(source)) + " "
    return any(f" {' '.join(q[i : i + n])} " in src for i in range(len(q) - n + 1))


def drop_reason(item: dict, cfg: dict, seen: set[str]) -> str:
    """Why a generated query is dropped ("" if kept). Order: too_short, not_standalone,
    copied (shares a long n-gram with its source), title_overlap (concept paraphrase reusing
    more than ``max_title_word_share`` of the title's content words), duplicate."""
    q = cfg["queries"]
    text = item["query"]
    if len(words(text)) < q["min_query_words"]:
        return "too_short"
    if any(re.search(p, text.lower()) for p in q["banned_patterns"]):
        return "not_standalone"
    if shares_ngram(text, item["source_text"], q["max_shared_ngram"]):
        return "copied"
    if item.get("style") == "concept_paraphrase" and item.get("title_words"):
        reused = set(item["title_words"]) & set(words(text))
        if len(reused) / len(item["title_words"]) > q["max_title_word_share"]:
            return "title_overlap"
    if " ".join(words(text)) in seen:
        return "duplicate"
    return ""


def filter_queries(items: list[dict], cfg: dict) -> tuple[list[dict], dict]:
    """Apply the filters in order. Returns (kept items, {reason: count dropped}).

    Logs how many each filter drops.
    """
    kept, counts, seen = (
        [],
        {"too_short": 0, "not_standalone": 0, "copied": 0, "title_overlap": 0, "duplicate": 0},
        set(),
    )
    for item in items:
        reason = drop_reason(item, cfg, seen)
        if reason:
            counts[reason] += 1
            continue
        seen.add(" ".join(words(item["query"])))
        kept.append(item)
    logger.info("filters: %d in, %d kept, dropped %s", len(items), len(kept), counts)
    return kept, counts


# ---------- building the final files ----------


def explode_train(raw: list[dict], chunks: pd.DataFrame) -> list[dict]:
    """One candidate per (chunk, style), with the chunk passage as the filter source."""
    text = chunks.set_index("uid")["text"]
    return [
        {
            "pair_id": f"syn:{r['uid']}:{style}",
            "query": r[style],
            "style": style,
            "chunk_uid": r["uid"],
            "paper_id": r["paper_id"],
            "split": r["split"],
            "section": r["section"],
            "source": "synthetic",
            "model": r["model"],
            "prompt": r["prompt"],
            "source_text": passage_body({"text": text[r["uid"]]}),
        }
        for r in raw
        for style in TRAIN_STYLES
    ]


def explode_test(raw: list[dict], papers: pd.DataFrame, stopwords: list[str]) -> list[dict]:
    """One candidate per (paper, style); filter source = title + abstract (the prompt input)."""
    meta = papers.set_index("paper_id")
    source = {pid: f"{m.title}\n{m.abstract}" for pid, m in meta.iterrows()}
    return [
        {
            "query_id": f"{r['paper_id']}:{style}",
            "query": r[style],
            "style": style,
            "paper_id": r["paper_id"],
            "split": r["split"],
            "title": meta.loc[r["paper_id"], "title"],
            "model": r["model"],
            "prompt": r["prompt"],
            "source_text": source[r["paper_id"]],
            "title_words": title_words(meta.loc[r["paper_id"], "title"], stopwords),
        }
        for r in raw
        for style in TEST_STYLES
    ]


def best_evidence_chunk(question: dict, paper_chunks: pd.DataFrame) -> str | None:
    """The chunk uid that best covers a question's evidence: most evidence paragraphs covered,
    then containing a highlighted answer span, then earliest. None if no chunk covers any."""
    targets = set(question["evidence_para_ids"])
    spans = [re.sub(r"\s+", " ", s).lower() for s in question["highlighted_evidence"] if s.strip()]
    best, best_key = None, (0, 0)
    for c in paper_chunks.itertuples():
        covered = len(targets & set(c.para_ids))
        text = re.sub(r"\s+", " ", c.text).lower()
        key = (covered, int(any(s in text for s in spans)))
        if covered and key > best_key:
            best, best_key = c.uid, key
    return best


def human_pairs(questions: pd.DataFrame, chunks: pd.DataFrame) -> list[dict]:
    """(QASPER TRAIN question, evidence chunk) pairs for eligible questions with text evidence."""
    train_q = questions[(questions["split"] == "train") & questions["eval_eligible"]]
    by_paper = dict(tuple(chunks[chunks["split"] == "train"].groupby("paper_id")))
    section_of = dict(zip(chunks["uid"], chunks["section"], strict=True))
    pairs = []
    for q in train_q.to_dict("records"):
        uid = best_evidence_chunk(q, by_paper[q["paper_id"]]) if q["paper_id"] in by_paper else None
        if uid:
            pairs.append(
                {
                    "pair_id": f"human:{q['question_id']}",
                    "query": q["question"],
                    "style": "qasper_question",
                    "chunk_uid": uid,
                    "paper_id": q["paper_id"],
                    "split": "train",
                    "section": section_of[uid],
                    "source": "human",
                }
            )
    return pairs


def write_hand_check(test_queries: list[dict], papers: pd.DataFrame, path: Path, cfg: dict) -> bool:
    """CSV of random test queries for a human check (query_id, query, paper_title, abstract,
    keep). Never overwrites an existing file (it may already hold your answers)."""
    if path.exists():
        logger.info("Hand-check file %s exists; not overwritten", path)
        return False
    meta = papers.set_index("paper_id")
    df = pd.DataFrame(test_queries)
    df = df.sample(n=min(cfg["queries"]["hand_check_n"], len(df)), random_state=cfg["seed"])
    out = pd.DataFrame(
        {
            "query_id": df["query_id"],
            "query": df["query"],
            "paper_title": df["title"],
            "abstract": [meta.loc[p, "abstract"] for p in df["paper_id"]],
            "keep": "",
        }
    )
    out.to_csv(path, index=False)
    return True


def build_train_pairs(cfg: dict, out_dir: Path, papers: pd.DataFrame) -> dict:
    """Filter the raw synthetic questions, add the human pairs, write train_pairs.jsonl and its
    manifest. Raises if any pair comes from a non-TRAIN paper (leakage guard). Returns counts."""
    questions = read_parquet(corpus_paths(cfg)[1])
    chunks = load_default_chunks(cfg)
    raw = read_jsonl(raw_path(cfg, out_dir, "train"))
    syn, syn_drops = filter_queries(explode_train(raw, chunks), cfg)
    human = human_pairs(questions, chunks)
    pairs = [{k: v for k, v in p.items() if k != "source_text"} for p in syn + human]
    split_of = papers.set_index("paper_id")["split"]
    leaked = {p["paper_id"] for p in pairs if split_of[p["paper_id"]] != "train"}
    if leaked:
        raise ValueError(f"non-TRAIN papers in training pairs: {sorted(leaked)[:5]}")
    counts = {
        "rows": len(pairs),
        "synthetic": len(syn),
        "human": len(human),
        **{f"dropped_{k}": v for k, v in syn_drops.items()},
    }
    path = out_dir / cfg["queries"]["train_pairs_file"]
    write_jsonl(pairs, path)
    write_manifest(
        path,
        [str(raw_path(cfg, out_dir, "train"))],
        cfg,
        counts,
        extra={"chunker": cfg["chunking"]["default"]},
    )
    return counts


def build_query_files(cfg: dict, out_dir: Path) -> dict:
    """Stage step 2: training pairs, evaluation queries per split, and the hand-check CSV
    (never overwritten). Returns the counts written to the manifests."""
    q = cfg["queries"]
    papers = read_parquet(corpus_paths(cfg)[0])
    counts = {"train_pairs": build_train_pairs(cfg, out_dir, papers)}
    eval_sets = {s: build_eval_queries(cfg, out_dir, s, papers) for s in q["eval_query_files"]}
    counts.update({split: c for split, (_, c) in eval_sets.items()})
    counts["hand_check_written"] = write_hand_check(
        eval_sets["test"][0], papers, out_dir / q["hand_check_file"], cfg
    )
    return counts


def build_eval_queries(
    cfg: dict, out_dir: Path, split: str, papers: pd.DataFrame
) -> tuple[list[dict], dict]:
    """Filter one split's raw research queries and write its file + manifest.

    Returns (queries, counts). A split with no raw file yet gives an empty file.
    """
    raw = read_jsonl(raw_path(cfg, out_dir, split))
    rows, drops = filter_queries(explode_test(raw, papers, cfg["queries"]["title_stopwords"]), cfg)
    rows = [{k: v for k, v in r.items() if k not in ("source_text", "title_words")} for r in rows]
    if {r["split"] for r in rows} - {split}:
        raise ValueError(f"{split} query file would contain other splits")
    counts = {
        "rows": len(rows),
        "papers": len({r["paper_id"] for r in rows}),
        **{f"dropped_{k}": v for k, v in drops.items()},
    }
    path = eval_queries_path(cfg, out_dir, split)
    write_jsonl(rows, path)
    write_manifest(
        path,
        [str(raw_path(cfg, out_dir, split))],
        cfg,
        counts,
        extra={"chunker": cfg["chunking"]["default"]},
    )
    return rows, counts


def generation_runs(cfg: dict, out_dir: Path, papers: pd.DataFrame, dry_run: bool) -> list:
    """Generate (resumable) train questions for the sampled TRAIN chunks, then research queries
    for every evaluation split's papers. Returns one throughput record per run."""
    q = cfg["queries"]
    train_chunks = sample_train_chunks(load_default_chunks(cfg), cfg)
    if dry_run:
        train_chunks = train_chunks.head(q["dry_run_train_items"])
    train_t, test_t = load_prompt(cfg, q["train_prompt"]), load_prompt(cfg, q["test_prompt"])
    runs = [
        run_generation(
            train_chunks.to_dict("records"),
            lambda c: make_train_questions(c, cfg, train_t),
            raw_path(cfg, out_dir, "train"),
            "uid",
            "train questions",
        )
    ]
    for split in q["eval_query_files"]:
        split_papers = papers[papers["split"] == split].sample(frac=1.0, random_state=cfg["seed"])
        if dry_run:
            split_papers = split_papers.head(q["dry_run_test_items"])
        runs.append(
            run_generation(
                split_papers.to_dict("records"),
                lambda p: make_test_queries(p, cfg, test_t),
                raw_path(cfg, out_dir, split),
                "paper_id",
                f"{split} queries",
            )
        )
    return runs


def run_queries(cfg: dict, dry_run: bool = True) -> dict:
    """Stage entry point: generate (resumable) then build. ``dry_run`` uses a small subset
    (``dry_run_train_items`` chunks + ``dry_run_test_items`` papers) in ``dry_run_dir`` and
    projects the full-run time from the measured throughput."""
    q = cfg["queries"]
    out_dir = resolve_path(cfg, q["dry_run_dir"] if dry_run else cfg["paths"]["queries_dir"])
    papers = read_parquet(corpus_paths(cfg)[0])
    runs = generation_runs(cfg, out_dir, papers, dry_run)
    summary = {
        "dry_run": dry_run,
        "out_dir": str(out_dir),
        "runs": runs,
        "counts": build_query_files(cfg, out_dir),
    }
    if dry_run:
        n_test = int((papers["split"] == "test").sum())
        summary["projection_hours"] = project_full_run(runs, cfg, n_test)
    return summary


def project_full_run(runs: list[dict], cfg: dict, n_test_papers: int) -> float | None:
    """Hours for the full run, from the dry run's measured seconds per item."""
    train, test = runs[0], runs[1]
    if not (train["generated"] and test["generated"]):
        return None
    per_train = train["seconds"] / train["generated"]
    per_test = test["seconds"] / test["generated"]
    return round(
        (cfg["queries"]["train_chunk_sample"] * per_train + n_test_papers * per_test) / 3600, 2
    )
