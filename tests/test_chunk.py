"""Chunker tests: boundaries, prefixes, paragraph coverage, parent-child, fixed windows.

Tokens are whitespace words (conftest.word_tokenizer); budgets subtract 2 special tokens and
the prefix. Toy budgets stay above chunk.MIN_BODY_TOKENS (16) so the floor never kicks in.
"""

from rpa.chunk import (
    add_ids,
    chunk_by_paragraph,
    chunk_by_section,
    chunk_fixed,
    chunk_paper,
    normalize_section_name,
    paper_blocks,
    split_unit,
)


def words(n: int, tag: str) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def toy_paper() -> dict:
    long_para = ". ".join(words(6, f"L{i}_") for i in range(6)) + "."  # 6 sentences x 6 words
    return {
        "paper_id": "p1",
        "split": "validation",
        "title": "T",
        "abstract": "An abstract here.",
        "captions": ["Table 1: scores"],
        "sections": [
            {
                "section_name": "Introduction",
                "paragraphs": [words(5, "a"), words(3, "b"), words(10, "c")],
            },
            {"section_name": "Method ::: Encoder", "paragraphs": [long_para]},
            {"section_name": "Coreference Resolution", "paragraphs": [words(4, "k")]},
            {"section_name": "References", "paragraphs": ["[1] Someone. 2019."]},
            {"section_name": "Acknowledgement", "paragraphs": ["We thank."]},
            {"section_name": "Appendix A", "paragraphs": [words(4, "z")]},
        ],
    }


def kept_para_ids(paper, cfg):
    return {u["para_id"] for b in paper_blocks(paper, cfg) for u in b["units"]}


def test_blocks_drop_refs_and_acks_but_keep_coreference_and_appendix(cfg):
    blocks = paper_blocks(toy_paper(), cfg)
    raws = [b["section_raw"] for b in blocks]
    assert raws[0] == "Abstract" and raws[-1] == "Figures and tables"
    assert "References" not in raws and "Acknowledgement" not in raws
    assert "Coreference Resolution" in raws and "Appendix A" in raws
    assert [b["section"] for b in blocks][1:3] == ["Introduction", "Method"]


def test_section_name_normalization(cfg):
    c = cfg["chunking"]
    norm = lambda n: normalize_section_name(n, c["section_name_map"], c["other_section_name"])  # noqa: E731
    assert norm("Related Works ::: Pretraining") == "Related Work"
    assert norm("Conclusion and Future Work") == "Conclusion"
    assert norm("Experimental Setup") == "Experiments"
    assert norm("Ethics Statement") == "Other"


def test_prefixes(cfg, tok):
    for chunk in chunk_by_section(toy_paper(), cfg, tok, max_tokens=21):
        assert chunk["text"].startswith(f"T | {chunk['section_raw']}\n")
    for chunk in chunk_fixed(toy_paper(), cfg, tok, max_tokens=21, overlap=4):
        assert chunk["text"].startswith("T\n") and " | " not in chunk["text"].split("\n")[0]


def test_section_chunks_respect_budget_and_section_boundaries(cfg, tok):
    chunks = chunk_by_section(toy_paper(), cfg, tok, max_tokens=21)
    for c in chunks:
        assert c["n_tokens"] <= 19
        assert len({p.split("p")[0] for p in c["para_ids"]}) == 1  # never crosses a section
    intro = [c for c in chunks if c["section"] == "Introduction"]
    # prefix "T | Introduction" = 3 tokens -> body 16: [a(5)+b(3)] then [c(10)]
    assert [c["para_ids"] for c in intro] == [["s0p0", "s0p1"], ["s0p2"]]


def test_paragraph_chunks_merge_short_paragraphs(cfg, tok):
    cfg["chunking"]["min_paragraph_tokens"] = 6
    intro = [
        c
        for c in chunk_by_paragraph(toy_paper(), cfg, tok, max_tokens=40)
        if c["section"] == "Introduction"
    ]
    # a(5) is short -> merged with b(3) = 8 >= 6 -> stop; c(10) alone
    assert [c["para_ids"] for c in intro] == [["s0p0", "s0p1"], ["s0p2"]]


def test_long_paragraph_split_at_sentences_with_overlap(cfg, tok):
    unit = {"para_id": "s1p0", "text": toy_paper()["sections"][1]["paragraphs"][0], "n": 36}
    pieces = split_unit(unit, budget=14, tokenizer=tok, sentence_overlap=1)
    assert all(p["n"] <= 14 and p["para_id"] == "s1p0" for p in pieces)
    assert all(p["text"].endswith(".") for p in pieces)
    first_last = pieces[0]["text"].split(". ")[-1]
    assert pieces[1]["text"].startswith(first_last.rstrip("."))  # one sentence repeated


def test_over_long_sentence_is_cut_into_windows(tok):
    unit = {"para_id": "s0p0", "text": words(30, "w"), "n": 30}
    pieces = split_unit(unit, budget=8, tokenizer=tok, sentence_overlap=1)
    assert [p["n"] for p in pieces] == [8, 8, 8, 6]


def test_every_kept_paragraph_is_covered(cfg, tok):
    paper = toy_paper()
    for spec in cfg["chunking"]["variants"].values():
        small = (
            {**spec, "max_tokens": 20}
            if spec["method"] != "parent_child"
            else {
                **spec,
                "child": {**spec["child"], "max_tokens": 12},
                "parent": {**spec["parent"], "max_tokens": 24},
            }
        )
        children, parents = chunk_paper(paper, cfg, tok, small)
        covered = {p for c in children for p in c["para_ids"]}
        assert covered == kept_para_ids(paper, cfg), spec


def test_fixed_windows_overlap_and_cover_across_paragraphs(cfg, tok):
    chunks = chunk_fixed(toy_paper(), cfg, tok, max_tokens=20, overlap=3)  # body: 20-2-1 = 17
    bodies = [c["text"].split("\n", 1)[1].split() for c in chunks]
    assert all(len(b) <= 17 for b in bodies)
    assert all(a[-3:] == b[:3] for a, b in zip(bodies, bodies[1:], strict=False))  # overlap 3
    assert any(len(c["para_ids"]) > 1 for c in chunks)  # windows span paragraphs


def test_parent_child_hierarchy_and_ids(cfg, tok):
    cfg["chunking"]["min_paragraph_tokens"] = 4
    spec = {
        "method": "parent_child",
        "child": {"method": "paragraph", "max_tokens": 24},
        "parent": {"method": "section", "max_tokens": 60},
    }
    children, parents = add_ids(toy_paper(), *chunk_paper(toy_paper(), cfg, tok, spec), "pc-v1")
    by_id = {p["parent_id"]: p for p in parents}
    assert len(children) > len(parents)
    for c in children:
        parent = by_id[c["parent_id"]]
        assert set(c["para_ids"]) <= set(parent["para_ids"])
        assert c["n_tokens"] <= 22 and parent["n_tokens"] <= 58
        assert c["uid"] == f"p1:{c['chunk_id']}" and c["chunk_id"].startswith("c")
    assert all(p["parent_id"].startswith("p") and p["chunker_version"] == "pc-v1" for p in parents)


def test_non_parent_child_chunks_are_their_own_parents(cfg, tok):
    spec = {"method": "section", "max_tokens": 20}
    children, parents = add_ids(toy_paper(), *chunk_paper(toy_paper(), cfg, tok, spec), "s-v1")
    assert [c["parent_id"] for c in children] == [c["chunk_id"] for c in children]
    assert [p["parent_id"] for p in parents] == [c["chunk_id"] for c in children]


def test_default_chunker_is_a_defined_variant(cfg):
    assert cfg["chunking"]["default"] in cfg["chunking"]["variants"]
