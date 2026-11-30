"""Citation check: valid, missing and unretrieved ids, multi-label brackets, no-answer."""

from rpa.cite import check_citations, parse_citations, split_sentences
from rpa.summarize import build_prompt

PASSAGES = [
    {
        "chunk_id": "1604.02201:c0007",
        "paper_id": "1604.02201",
        "title": "Transfer NMT",
        "section": "Results",
        "chunk_text": "Transfer NMT\nTransfer learning raises BLEU.",
    },
    {
        "chunk_id": "1907.03060:c0002",
        "paper_id": "1907.03060",
        "title": "Multistage",
        "section": "Introduction",
        "chunk_text": "Multistage\nParents should be resource-rich.",
    },
]


def test_parse_single_multi_and_non_labels(cfg):
    pat = cfg["cite"]["label_pattern"]
    text = "A [1604.02201:c0007]. B [1604.02201:c0007; 1907.03060:c0002] [3] [et al.]"
    assert parse_citations(text, pat) == ["1604.02201:c0007", "1907.03060:c0002"]


def test_valid_summary_is_kept_with_numbered_sources(cfg):
    summary = (
        "Transfer learning raises BLEU for low-resource pairs [1604.02201:c0007]. "
        "Both papers stress resource-rich parents [1604.02201:c0007][1907.03060:c0002]."
    )
    out = check_citations(summary, PASSAGES, cfg)
    assert out["dropped"] == 0 and not out["flagged"] and not out["no_answer"]
    assert out["citations"] == ["1604.02201:c0007", "1907.03060:c0002"]
    assert [s["n"] for s in out["sources"]] == [1, 2]
    assert out["sources"][0]["title"] == "Transfer NMT" and out["sources"][0]["snippet"]


def test_missing_and_unretrieved_ids_are_dropped(cfg):
    summary = (
        "Transfer learning raises BLEU [1604.02201:c0007]. "
        "This sentence has no citation. "
        "This one cites a passage that was not retrieved [1999.99999:c0001]. "
        "This one mixes a good and a bad id [1604.02201:c0007][1907.03060:c0099]."
    )
    out = check_citations(summary, PASSAGES, cfg)
    reasons = [s["reason"] for s in out["sentences"]]
    assert reasons == ["ok", "no_citation", "unretrieved_id", "unretrieved_id"]
    assert out["summary"] == "Transfer learning raises BLEU [1604.02201:c0007]."
    assert out["dropped"] == 3 and out["flagged"]  # 3/4 > 0.3
    assert out["citations"] == ["1604.02201:c0007"]


def test_citation_after_full_stop_and_abbreviation_join_their_sentence(cfg):
    pat = cfg["cite"]["label_pattern"]
    text = "Smith et al. report gains. [1604.02201:c0007] Another claim [1907.03060:c0002]."
    assert split_sentences(text, pat) == [
        "Smith et al. report gains. [1604.02201:c0007]",
        "Another claim [1907.03060:c0002].",
    ]


def test_no_answer_sentence_is_allowed_without_citation(cfg):
    out = check_citations(cfg["cite"]["no_answer_text"], PASSAGES, cfg)
    assert (
        out["dropped"] == 0 and out["no_answer"] and out["summary"] == cfg["cite"]["no_answer_text"]
    )
    empty = check_citations("Nothing cited here.", PASSAGES, cfg)
    assert empty["summary"] == cfg["cite"]["no_answer_text"] and empty["flagged"]


def test_prompt_labels_every_passage_and_states_the_rules(cfg):
    prompt = build_prompt("Does transfer help low-resource NMT?", PASSAGES, cfg)
    assert "[1604.02201:c0007] Transfer NMT | Results" in prompt
    assert "Does transfer help low-resource NMT?" in prompt
    assert cfg["cite"]["no_answer_text"] in prompt and "$" not in prompt


def test_judge_labels_are_normalized_and_limited_to_cited(cfg):
    from rpa.evaluate import judge_labels

    cited = ["1910.09982:c0000", "1910.09982:c0003"]
    returned = ["[1910.09982:c0000]", " 1910.09982:c0003 ", "[1999.00001:c0001]", "passage 1"]
    assert judge_labels(returned, cited, cfg) == cited
