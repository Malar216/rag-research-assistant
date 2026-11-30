"""generate_queries tests: filters, sampling, split guards, evidence chunk choice, resuming."""

import pandas as pd
import pytest

from rpa import generate_queries as gq


def item(query, source="the source passage about neural machine translation models"):
    return {"query": query, "source_text": source}


def test_shares_ngram():
    src = "we fine-tune a large pretrained language model on the squad dataset"
    assert gq.shares_ngram("how to fine tune a large pretrained language model", src, 6)
    assert not gq.shares_ngram("adapting pretrained language models to question answering", src, 6)


def test_filters_in_order_with_counts(cfg):
    src = "we fine-tune a large pretrained language model on the squad dataset"
    items = [
        item("bert"),  # too_short
        item("What does this paper propose for parsing?"),  # not_standalone
        item("How do they evaluate translation quality?"),  # not_standalone
        item("fine-tune a large pretrained language model on squad", src),  # copied
        item("neural machine translation evaluation metrics"),  # kept
        item("Neural machine translation, evaluation metrics!"),  # duplicate
    ]
    kept, counts = gq.filter_queries(items, cfg)
    assert [k["query"] for k in kept] == ["neural machine translation evaluation metrics"]
    assert counts == {
        "too_short": 1,
        "not_standalone": 2,
        "copied": 1,
        "title_overlap": 0,
        "duplicate": 1,
    }


def test_their_is_allowed_but_they_is_not(cfg):
    kept, counts = gq.filter_queries(
        [
            item("How do borrowing and code-switching differ in their definitions?"),
            item("How do they evaluate translation quality?"),
        ],
        cfg,
    )
    assert len(kept) == 1 and counts["not_standalone"] == 1


def test_title_overlap_filter_only_for_concept_paraphrase(cfg):
    words = gq.title_words(
        "A Survey of Neural Keyphrase Generation", cfg["queries"]["title_stopwords"]
    )
    assert words == ["survey", "neural", "keyphrase", "generation"]
    para = {"query": "survey of neural keyphrase models", "source_text": "", "title_words": words}
    kept, counts = gq.filter_queries([{**para, "style": "concept_paraphrase"}], cfg)
    assert not kept and counts["title_overlap"] == 1  # 3 of 4 title words > 0.5
    kept, _ = gq.filter_queries([{**para, "style": "keyword_query"}], cfg)
    assert kept  # other styles may use title words


def test_raw_path_follows_prompt_version(cfg, tmp_path):
    assert gq.raw_path(cfg, tmp_path, "test").name == "raw_test_test_queries_v2.jsonl"
    assert gq.raw_path(cfg, tmp_path, "validation").name == "raw_validation_test_queries_v2.jsonl"
    assert "train" not in cfg["queries"]["eval_query_files"]


def test_sample_train_chunks_is_train_only_and_stratified(cfg):
    rows = [
        {
            "uid": f"p{i}:c0",
            "split": "train" if i < 80 else "test",
            "section": "A" if i % 4 else "B",
            "n_tokens": 30 if i % 10 == 0 else 200,
        }
        for i in range(100)
    ]
    s = gq.sample_train_chunks(pd.DataFrame(rows), cfg, n=36)
    assert (
        set(s["split"]) == {"train"} and s["n_tokens"].min() >= cfg["queries"]["min_chunk_tokens"]
    )
    assert len(s) == 36
    assert s["section"].value_counts(normalize=True)["A"] == pytest.approx(0.75, abs=0.05)


def test_samples_are_nested(cfg):
    rows = [
        {"uid": f"p{i}:c0", "split": "train", "section": "ABC"[i % 3], "n_tokens": 100}
        for i in range(300)
    ]
    small = gq.sample_train_chunks(pd.DataFrame(rows), cfg, n=50)
    big = gq.sample_train_chunks(pd.DataFrame(rows), cfg, n=120)
    assert list(big["uid"][:50]) == list(small["uid"])


def test_generators_refuse_wrong_split(cfg, monkeypatch):
    monkeypatch.setattr(gq, "generate_json", lambda *a, **k: pytest.fail("LLM must not be called"))
    with pytest.raises(ValueError):
        gq.make_train_questions({"split": "test"}, cfg, None)
    with pytest.raises(ValueError):
        gq.make_test_queries({"split": "train"}, cfg, None)


def test_make_train_questions_record(cfg, monkeypatch):
    from string import Template

    seen = {}

    def fake_json(prompt, model, schema, **opts):
        seen["prompt"], seen["num_ctx"] = prompt, opts["num_ctx"]
        return {
            "keyword_query": " kw ",
            "natural_question": "nq?",
            "_llm": {"prompt_tokens": 1, "output_tokens": 2, "tokens_per_s": 3.0},
        }

    monkeypatch.setattr(gq, "generate_json", fake_json)
    chunk = {
        "uid": "p1:c0",
        "paper_id": "p1",
        "split": "train",
        "section": "Method",
        "section_raw": "Method",
        "title": "T",
        "text": "T\nbody text",
    }
    rec = gq.make_train_questions(chunk, cfg, Template("$title|$section|$passage"))
    assert (
        seen["prompt"] == "T|Method|body text"
        and seen["num_ctx"] == cfg["llm"]["num_ctx"]["synthetic"]
    )
    assert rec["keyword_query"] == "kw" and rec["uid"] == "p1:c0" and rec["tokens_per_s"] == 3.0


def test_best_evidence_chunk_prefers_coverage_then_answer_span():
    chunks = pd.DataFrame(
        [
            {"uid": "p:c0", "para_ids": ["s0p0"], "text": "intro text"},
            {"uid": "p:c1", "para_ids": ["s1p0", "s1p1"], "text": "we use a bilstm encoder"},
            {"uid": "p:c2", "para_ids": ["s1p1", "s1p2"], "text": "the encoder is a bilstm"},
        ]
    )
    q = {"evidence_para_ids": ["s1p1"], "highlighted_evidence": ["is a BiLSTM"]}
    assert gq.best_evidence_chunk(q, chunks) == "p:c2"  # both cover s1p1; c2 has the span
    q = {"evidence_para_ids": ["s1p0", "s1p1"], "highlighted_evidence": []}
    assert gq.best_evidence_chunk(q, chunks) == "p:c1"  # covers both paragraphs
    assert (
        gq.best_evidence_chunk({"evidence_para_ids": ["s9p9"], "highlighted_evidence": []}, chunks)
        is None
    )


def test_run_generation_resumes(tmp_path):
    path, calls = tmp_path / "raw.jsonl", []

    def make(it):
        calls.append(it["id"])
        return {"id": it["id"], "tokens_per_s": 10.0}

    items = [{"id": i} for i in range(5)]
    gq.run_generation(items[:3], make, path, "id", "t")
    stats = gq.run_generation(items, make, path, "id", "t")
    assert calls == [0, 1, 2, 3, 4] and stats["done_before"] == 3 and stats["generated"] == 2


def test_hand_check_never_overwrites(cfg, tmp_path):
    papers = pd.DataFrame([{"paper_id": "p1", "abstract": "abs"}])
    tq = [{"query_id": "p1:keyword_query", "query": "q", "title": "T", "paper_id": "p1"}]
    path = tmp_path / "hand.csv"
    assert gq.write_hand_check(tq, papers, path, cfg)
    path.write_text("my answers")
    assert not gq.write_hand_check(tq, papers, path, cfg) and path.read_text() == "my answers"
