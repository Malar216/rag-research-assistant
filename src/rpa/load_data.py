"""Load QASPER from Hugging Face and normalize it into papers and questions tables.

QASPER fields used (verified 2026-11-28, Parquet branch commit in config):
- paper: id, title, abstract, full_text{section_name[], paragraphs[][]},
  figures_and_tables{caption[], file[]}
- question: qas{question[], question_id[], answers[]{answer[]{unanswerable,
  extractive_spans[], yes_no, free_form_answer, evidence[], highlighted_evidence[]},
  annotation_id[]}}

Paragraph ids are ``s{section_index}p{paragraph_index}`` over the cleaned (non-empty) paragraphs,
so a paper's sections list and its paragraph ids always line up.
"""

import json
import logging
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd
from datasets import DatasetDict, load_dataset

from rpa.config import resolve_path
from rpa.io_utils import write_manifest, write_parquet

logger = logging.getLogger(__name__)

FLOAT_PREFIX = "FLOAT SELECTED"


def load_qasper(cfg: dict) -> DatasetDict:
    """Load QASPER (all splits) at the pinned revision. Side effect: caches files in data/raw/.

    If the local cache is damaged (a cached file was deleted), downloads it again once.
    """
    data = cfg["data"]
    cache_dir = str(resolve_path(cfg, Path(cfg["paths"]["raw_dir"]) / "hf_cache"))
    args = {"path": data["hf_dataset"], "revision": data["hf_revision"], "cache_dir": cache_dir}
    try:
        return load_dataset(**args)
    except FileNotFoundError as err:
        logger.warning("QASPER cache is incomplete (%s); downloading again", err)
        return load_dataset(**args, download_mode="force_redownload")


def normalize_ws(text: str) -> str:
    """Collapse runs of whitespace to one space and strip the ends."""
    return re.sub(r"\s+", " ", text or "").strip()


def clean_sections(full_text: Mapping) -> list[dict]:
    """Turn QASPER ``full_text`` into an ordered list of {section_name, paragraphs[]}.

    Empty paragraphs are dropped; sections with no paragraphs are kept (headings can be evidence).
    """
    sections = []
    for name, paragraphs in zip(full_text["section_name"], full_text["paragraphs"], strict=True):
        kept = [p.strip() for p in paragraphs if p and p.strip()]
        sections.append({"section_name": (name or "").strip(), "paragraphs": kept})
    return sections


def normalize_papers(ds: Mapping[str, Iterable[Mapping]]) -> pd.DataFrame:
    """One row per paper: paper_id, title, abstract, split, sections, captions.

    Input: a mapping split -> iterable of raw QASPER records (a DatasetDict works).
    ``captions`` (figure/table captions) are kept as an extra column: Phase 2 turns them
    into chunks.
    """
    rows = []
    for split, records in ds.items():
        for r in records:
            rows.append(
                {
                    "paper_id": r["id"],
                    "title": r["title"].strip(),
                    "abstract": r["abstract"].strip(),
                    "split": split,
                    "sections": clean_sections(r["full_text"]),
                    "captions": [c.strip() for c in r["figures_and_tables"]["caption"] if c],
                }
            )
    return pd.DataFrame(rows)


def paragraph_lookup(sections: list[dict]) -> tuple[dict[str, str], dict[str, str]]:
    """Map normalized paragraph text -> paragraph id, and normalized heading -> section id."""
    paras, headings = {}, {}
    for si, sec in enumerate(sections):
        headings.setdefault(normalize_ws(sec["section_name"]), f"s{si}")
        for pi, text in enumerate(sec["paragraphs"]):
            paras.setdefault(normalize_ws(text), f"s{si}p{pi}")
    return paras, headings


def classify_evidence(evidence: str, paras: dict[str, str], headings: dict[str, str]) -> tuple:
    """Return (evidence_type, id) for one evidence string.

    Types: text (matches a paragraph after whitespace normalization), table, figure,
    heading (matches a section name), other (no match). id is a paragraph or section id or None.
    """
    norm = normalize_ws(evidence)
    if norm.startswith(FLOAT_PREFIX):
        kind = "figure" if re.search(r"\bfig(ure)?\b", norm[len(FLOAT_PREFIX) :], re.I) else "table"
        return kind, None
    if norm in paras:
        return "text", paras[norm]
    if norm in headings:
        return "heading", headings[norm]
    return "other", None


def answer_text(answer: Mapping) -> tuple[str, str]:
    """Return (answer_type, text) for one annotator answer."""
    if answer["unanswerable"]:
        return "none", ""
    if answer["extractive_spans"]:
        return "extractive", "; ".join(answer["extractive_spans"])
    if answer["yes_no"] is not None:
        return "yes_no", "Yes" if answer["yes_no"] else "No"
    return "abstractive", answer["free_form_answer"] or ""


def dedupe(items: Iterable) -> list:
    """Return items with duplicates removed, keeping first-seen order."""
    return list(dict.fromkeys(items))


ANSWERABLE_RULES = ("any", "majority", "all")
HEADING_EVIDENCE_MODES = ("exclude", "section")


def normalize_question(qid: str, question: str, annotations: Mapping, sections: list[dict]) -> dict:
    """Merge one question's annotator answers into a single row (no eligibility decision yet).

    Evidence is the union over the annotators who answered. Each evidence string gets a type
    and, for text/heading evidence, a paragraph or section id.
    """
    paras, headings = paragraph_lookup(sections)
    answered = [a for a in annotations["answer"] if not a["unanswerable"]]
    evidence = dedupe(e for a in answered for e in a["evidence"] if e and e.strip())
    typed = [classify_evidence(e, paras, headings) for e in evidence]
    types = [t for t, _ in typed]
    answers = [
        {"annotation_id": aid, "answer_type": kind, "text": text}
        for aid, (kind, text) in zip(
            annotations["annotation_id"], map(answer_text, annotations["answer"]), strict=True
        )
    ]
    return {
        "question_id": qid,
        "question": question.strip(),
        "n_annotators": len(annotations["answer"]),
        "n_answered": len(answered),
        "answers": answers,
        "evidence": evidence,
        "evidence_types": types,
        "evidence_ids": [i or "" for _, i in typed],
        "evidence_para_ids": dedupe(i for t, i in typed if t == "text"),
        "evidence_section_ids": dedupe(i for t, i in typed if t == "heading"),
        "highlighted_evidence": dedupe(
            h for a in answered for h in a["highlighted_evidence"] if h and h.strip()
        ),
        "has_text_evidence": "text" in types,
        "table_figure_only": bool(types) and set(types) <= {"table", "figure"},
    }


def is_answerable(n_answered: int, n_annotators: int, rule: str) -> bool:
    """Apply the answerable rule (config ``data.answerable_rule``).

    any: at least one annotator answered · majority: more than half answered · all: every
    annotator answered.
    """
    if rule == "any":
        return n_answered > 0
    if rule == "majority":
        return n_answered > n_annotators / 2
    if rule == "all":
        return n_answered == n_annotators > 0
    raise ValueError(f"answerable_rule must be one of {ANSWERABLE_RULES}, got {rule!r}")


def exclusion_reason(row: Mapping, answerable: bool, heading_evidence: str) -> str:
    """Why a question is left out of passage-retrieval scoring ("" if it is scored).

    Reasons: unanswerable, table_figure_only, heading_only (heading evidence, no text
    paragraph; scored instead when ``heading_evidence == "section"``), no_evidence.
    """
    if heading_evidence not in HEADING_EVIDENCE_MODES:
        raise ValueError(f"heading_evidence must be one of {HEADING_EVIDENCE_MODES}")
    if not answerable:
        return "unanswerable"
    if row["has_text_evidence"]:
        return ""
    if row["table_figure_only"]:
        return "table_figure_only"
    if len(row["evidence_section_ids"]) > 0:
        return "" if heading_evidence == "section" else "heading_only"
    return "no_evidence"


def apply_eligibility(questions: pd.DataFrame, rule: str, heading_evidence: str) -> pd.DataFrame:
    """Add ``answerable``, ``exclusion_reason`` and ``eval_eligible`` columns (config rules)."""
    out = questions.copy()
    out["answerable"] = [
        is_answerable(a, n, rule)
        for a, n in zip(out["n_answered"], out["n_annotators"], strict=True)
    ]
    out["exclusion_reason"] = [
        exclusion_reason(row, ans, heading_evidence)
        for row, ans in zip(out.to_dict("records"), out["answerable"], strict=True)
    ]
    out["eval_eligible"] = out["exclusion_reason"] == ""
    return out


def normalize_questions(
    ds: Mapping[str, Iterable[Mapping]], rule: str = "any", heading_evidence: str = "exclude"
) -> pd.DataFrame:
    """One row per QASPER question with paper_id, split and eligibility columns.

    ``rule`` and ``heading_evidence`` come from config (``data.answerable_rule``,
    ``data.heading_evidence``); see ``apply_eligibility``.
    """
    rows = []
    for split, records in ds.items():
        for r in records:
            sections = clean_sections(r["full_text"])
            qas = r["qas"]
            for qid, question, annotations in zip(
                qas["question_id"], qas["question"], qas["answers"], strict=True
            ):
                row = normalize_question(qid, question, annotations, sections)
                rows.append({"paper_id": r["id"], "split": split, **row})
    return apply_eligibility(pd.DataFrame(rows), rule, heading_evidence)


def corpus_settings(cfg: dict) -> dict:
    """The config values that determine the corpus files (a change triggers a rebuild)."""
    d = cfg["data"]
    keys = ("hf_dataset", "hf_revision", "answerable_rule", "heading_evidence")
    return {k: d[k] for k in keys}


def corpus_paths(cfg: dict) -> tuple[Path, Path]:
    """Return the (papers, questions) Parquet paths from config."""
    out = resolve_path(cfg, cfg["paths"]["processed_dir"])
    return out / cfg["data"]["papers_file"], out / cfg["data"]["questions_file"]


def save_corpus(papers: pd.DataFrame, questions: pd.DataFrame, cfg: dict) -> tuple[Path, Path]:
    """Write papers and questions Parquet files plus one manifest each. Returns their paths."""
    papers_path, questions_path = corpus_paths(cfg)
    source = [f"hf://{cfg['data']['hf_dataset']}@{cfg['data']['hf_revision']}"]
    for df, path in [(papers, papers_path), (questions, questions_path)]:
        write_parquet(df, path)
        counts = {
            "rows": len(df),
            **{f"split_{k}": int(v) for k, v in df["split"].value_counts().items()},
        }
        if "exclusion_reason" in df:
            reasons = df["exclusion_reason"].replace("", "eligible").value_counts()
            counts |= {f"questions_{k}": int(v) for k, v in reasons.items()}
        write_manifest(path, source, cfg, counts, extra={"settings": corpus_settings(cfg)})
    return papers_path, questions_path


def corpus_is_current(cfg: dict) -> bool:
    """True if both corpus files exist and their manifests match the current settings."""
    for path in corpus_paths(cfg):
        manifest = path.with_name(path.name + ".manifest.json")
        if not (path.exists() and manifest.exists()):
            return False
        if json.loads(manifest.read_text()).get("settings") != corpus_settings(cfg):
            return False
    return True


def build_corpus(cfg: dict, force: bool = False) -> tuple[Path, Path]:
    """Stage entry point: load QASPER, normalize, save.

    Skips when the outputs exist with the same settings (revision, answerable rule, heading
    evidence mode); rebuilds if a file is missing or a setting changed.
    """
    if corpus_is_current(cfg) and not force:
        logger.info("Corpus is up to date; skipping (force to rebuild)")
        return corpus_paths(cfg)
    ds = load_qasper(cfg)
    rule, heading = cfg["data"]["answerable_rule"], cfg["data"]["heading_evidence"]
    papers, questions = normalize_papers(ds), normalize_questions(ds, rule, heading)
    logger.info("Normalized %d papers and %d questions", len(papers), len(questions))
    return save_corpus(papers, questions, cfg)
