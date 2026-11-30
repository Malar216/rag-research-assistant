"""Tests for load_data: normalization on toy records, and the real corpus counts/splits."""

import pandas as pd
import pytest

from rpa.config import load_config
from rpa.load_data import (
    corpus_is_current,
    corpus_paths,
    is_answerable,
    normalize_papers,
    normalize_questions,
    save_corpus,
)


def toy_answer(unanswerable=False, spans=(), yes_no=None, free="", evidence=(), highlighted=()):
    return {
        "unanswerable": unanswerable,
        "extractive_spans": list(spans),
        "yes_no": yes_no,
        "free_form_answer": free,
        "evidence": list(evidence),
        "highlighted_evidence": list(highlighted),
    }


def toy_dataset() -> dict:
    """Two papers in two splits; questions cover every evidence type and answer type."""
    para = "We train  a BiLSTM\n on SQuAD."  # odd whitespace on purpose
    paper = {
        "id": "p1",
        "title": " Toy Paper ",
        "abstract": "An abstract.",
        "full_text": {
            "section_name": ["Introduction", "Method ::: Encoder", "Empty"],
            "paragraphs": [["Intro text.", ""], [para], []],
        },
        "figures_and_tables": {"caption": ["Table 1: scores", ""], "file": ["t1.png", "x"]},
        "qas": {
            "question_id": ["q1", "q2", "q3", "q4"],
            "question": ["What model? ", "Is it good?", "What score?", "Why?"],
            "answers": [
                {
                    "annotation_id": ["a", "b"],
                    "worker_id": ["w", "w"],
                    "answer": [
                        toy_answer(
                            spans=["BiLSTM"],
                            evidence=["We train a BiLSTM on SQuAD."],
                            highlighted=["a BiLSTM"],
                        ),
                        toy_answer(unanswerable=True),
                    ],
                },
                {
                    "annotation_id": ["c"],
                    "worker_id": ["w"],
                    "answer": [toy_answer(yes_no=True, evidence=["Method ::: Encoder"])],
                },
                {
                    "annotation_id": ["d"],
                    "worker_id": ["w"],
                    "answer": [
                        toy_answer(
                            free="90",
                            evidence=[
                                "FLOAT SELECTED: Table 1: scores",
                                "FLOAT SELECTED: Figure 2: x",
                            ],
                        )
                    ],
                },
                {
                    "annotation_id": ["e"],
                    "worker_id": ["w"],
                    "answer": [toy_answer(unanswerable=True)],
                },
            ],
        },
    }
    other = {**paper, "id": "p2", "qas": {"question_id": [], "question": [], "answers": []}}
    return {"train": [paper], "test": [other]}


def test_normalize_papers_cleans_sections():
    papers = normalize_papers(toy_dataset())
    assert list(papers["split"]) == ["train", "test"]
    p = papers.iloc[0]
    assert p["title"] == "Toy Paper"
    assert [s["section_name"] for s in p["sections"]] == [
        "Introduction",
        "Method ::: Encoder",
        "Empty",
    ]
    assert p["sections"][0]["paragraphs"] == ["Intro text."]  # empty paragraph dropped
    assert p["sections"][2]["paragraphs"] == []  # empty section kept (headings can be evidence)
    assert p["captions"] == ["Table 1: scores"]


def test_normalize_questions_types_and_flags():
    q = normalize_questions(toy_dataset()).set_index("question_id")
    assert q.loc["q1", "evidence_types"] == ["text"]  # matched after whitespace normalization
    assert q.loc["q1", "evidence_para_ids"] == ["s1p0"]
    assert q.loc["q1", "answerable"] and q.loc["q1", "eval_eligible"]
    assert [a["answer_type"] for a in q.loc["q1", "answers"]] == ["extractive", "none"]
    assert q.loc["q2", "evidence_types"] == ["heading"] and q.loc["q2", "evidence_ids"] == ["s1"]
    assert q.loc["q2", "answers"][0]["text"] == "Yes" and not q.loc["q2", "eval_eligible"]
    assert q.loc["q3", "evidence_types"] == ["table", "figure"] and q.loc["q3", "table_figure_only"]
    assert not q.loc["q4", "answerable"] and not q.loc["q4", "eval_eligible"]
    assert set(q["paper_id"]) == {"p1"} and set(q["split"]) == {"train"}


# ---------- real corpus (needs `rpa load-data`) ----------

CFG = load_config(env={})
PAPERS_PATH, QUESTIONS_PATH = corpus_paths(CFG)
needs_corpus = pytest.mark.skipif(
    not PAPERS_PATH.exists(), reason="corpus not built; run `rpa load-data`"
)


@pytest.fixture(scope="module")
def corpus() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(PAPERS_PATH), pd.read_parquet(QUESTIONS_PATH)


@needs_corpus
def test_counts_match_published_qasper(corpus):
    papers, questions = corpus
    expected = CFG["data"]["expected_papers"]
    assert len(papers) == expected["total"] == 1585
    assert papers["split"].value_counts().to_dict() == {
        k: v for k, v in expected.items() if k != "total"
    }
    assert len(questions) == CFG["data"]["expected_questions_total"] == 5049
    assert papers["paper_id"].is_unique and questions["question_id"].is_unique


@needs_corpus
def test_no_paper_in_two_splits(corpus):
    papers, questions = corpus
    assert papers.groupby("paper_id")["split"].nunique().max() == 1
    split_of = papers.set_index("paper_id")["split"]
    assert (questions["paper_id"].map(split_of) == questions["split"]).all()


@needs_corpus
def test_text_evidence_ids_point_to_real_paragraphs(corpus):
    papers, questions = corpus
    secs = papers.set_index("paper_id")["sections"]
    for r in questions[questions["eval_eligible"]].itertuples():
        for pid in r.evidence_para_ids:
            si, pi = map(int, pid[1:].split("p"))
            assert pi < len(secs[r.paper_id][si]["paragraphs"])


# ---------- config-driven eligibility rules ----------


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        ("any", [True, True, False]),
        ("majority", [True, False, False]),
        ("all", [True, False, False]),
    ],
)
def test_answerable_rules(rule, expected):
    # (answered, annotators): 2/2, 1/2 (tie), 0/1
    cases = [(2, 2), (1, 2), (0, 1)]
    assert [is_answerable(a, n, rule) for a, n in cases] == expected


def test_unknown_rule_is_rejected():
    with pytest.raises(ValueError):
        is_answerable(1, 1, "most")


def test_heading_evidence_mode_controls_eligibility():
    excluded = normalize_questions(toy_dataset(), heading_evidence="exclude").set_index(
        "question_id"
    )
    scored = normalize_questions(toy_dataset(), heading_evidence="section").set_index("question_id")
    assert excluded.loc["q2", "exclusion_reason"] == "heading_only"
    assert not excluded.loc["q2", "eval_eligible"]
    assert scored.loc["q2", "eval_eligible"] and scored.loc["q2", "evidence_section_ids"] == ["s1"]
    assert excluded.loc["q3", "exclusion_reason"] == "table_figure_only"
    assert excluded.loc["q4", "exclusion_reason"] == "unanswerable"


def test_majority_rule_drops_split_vote():
    q = normalize_questions(toy_dataset(), rule="majority").set_index("question_id")
    assert q.loc["q1", "n_answered"] == 1 and q.loc["q1", "n_annotators"] == 2
    assert q.loc["q1", "exclusion_reason"] == "unanswerable"  # 1 of 2 is not a majority


def test_rebuild_needed_when_file_missing_or_setting_changes(tmp_path):
    cfg = load_config(env={"RPA__PATHS__PROCESSED_DIR": str(tmp_path)})
    papers = normalize_papers(toy_dataset())
    questions = normalize_questions(toy_dataset())
    save_corpus(papers, questions, cfg)
    assert corpus_is_current(cfg)
    changed = load_config(
        env={"RPA__PATHS__PROCESSED_DIR": str(tmp_path), "RPA__DATA__ANSWERABLE_RULE": "majority"}
    )
    assert not corpus_is_current(changed)
    corpus_paths(cfg)[0].unlink()  # a deleted file triggers a rebuild
    assert not corpus_is_current(cfg)
