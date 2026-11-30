"""Tests for eda helpers, using a whitespace 'tokenizer' so expected numbers are easy to check."""

import pandas as pd

from rpa.eda import (
    add_token_counts,
    evidence_truncation,
    md_table,
    question_categories,
    text_units,
    top_section_names,
)


def ws_tokenizer(texts, add_special_tokens=False):
    """Stand-in tokenizer: one token per whitespace-separated word."""
    if isinstance(texts, str):
        return {"input_ids": texts.split()}
    return {"input_ids": [t.split() for t in texts]}


def toy_papers() -> pd.DataFrame:
    long_para = " ".join(f"w{i}" for i in range(20)) + " ANSWER here"
    return pd.DataFrame(
        [
            {
                "paper_id": "p1",
                "title": "T",
                "sections": [
                    {"section_name": "Intro", "paragraphs": ["a b c", long_para]},
                    {"section_name": "Intro ::: Sub", "paragraphs": ["d e"]},
                ],
            },
            {
                "paper_id": "p2",
                "title": "T",
                "sections": [
                    {"section_name": "intro", "paragraphs": []},
                    {"section_name": "Results", "paragraphs": ["x"]},
                ],
            },
        ]
    )


def test_text_units_and_counts():
    units = add_token_counts(text_units(toy_papers()), ws_tokenizer, budget=10)
    paras = units[units["level"] == "paragraph"]
    assert len(paras) == 4 and len(units[units["level"] == "section"]) == 3  # empty section skipped
    first = paras.iloc[0]
    assert first["n_tokens"] == 3
    assert first["n_tokens_prefixed"] == 3 + len(["T", "|", "Intro"]) + 1
    assert paras["over"].tolist() == [False, True, False, False]


def test_top_section_names_counts_papers_not_sections():
    names = top_section_names(toy_papers(), n=5)
    assert names["intro"] == 2  # p1 has two 'Intro' sections but counts once


def test_evidence_truncation_detects_cut_answer():
    units = add_token_counts(text_units(toy_papers()), ws_tokenizer, budget=10)
    questions = pd.DataFrame(
        [
            {
                "paper_id": "p1",
                "eval_eligible": True,
                "evidence_para_ids": ["s0p1"],
                "highlighted_evidence": ["ANSWER here"],
            },
            {
                "paper_id": "p1",
                "eval_eligible": True,
                "evidence_para_ids": ["s0p0"],
                "highlighted_evidence": ["a b"],
            },
        ]
    )
    t = evidence_truncation(questions, units, ws_tokenizer, budget=10)
    assert t["evidence_paragraphs"] == 2 and t["evidence_paragraphs_over_budget"] == 1
    assert t["highlighted_spans_in_long_evidence"] == 1 and t["highlighted_spans_cut_off"] == 1


def test_question_categories_partition_all_questions():
    q = pd.DataFrame(
        {"exclusion_reason": ["unanswerable", "table_figure_only", "heading_only", ""]}
    )
    cats = question_categories(q)
    assert cats["questions"].sum() == 4 and cats.loc["eligible (scored)", "questions"] == 1
    assert cats.loc["no evidence marked", "questions"] == 0 and cats["share"].sum() == 1.0


def test_md_table_formats_percent_and_ints():
    df = pd.DataFrame({"n": [1200], "share": [0.256]}, index=["a"])
    out = md_table(df, pct_cols=("share",), index_name="k")
    assert "| k | n | share |" in out and "| a | 1,200 | 25.6% |" in out
