# Code snippets for the deck

Cut from the source at build time (docstrings removed); see `src/rpa/`.

## 1. Chunker: fixed 256-token windows, word-snapped, with overlap

*src/rpa/chunk.py: `chunk_fixed`*, 24 lines

```python
def chunk_fixed(paper: dict, cfg: dict, tokenizer, max_tokens: int, overlap: int) -> list[dict]:
    blocks = paper_blocks(paper, cfg)
    units = [(b, u) for b in blocks for u in b["units"]]
    body = "\n".join(u["text"] for _, u in units)
    starts, pos = [], 0
    for _, u in units:
        starts.append(pos)
        pos += len(u["text"]) + 1
    prefix = f"{paper['title']}\n"
    n_prefix = int(count_tokens(tokenizer, [prefix])[0])
    chunks = []
    for a, b in token_windows(body, body_budget(max_tokens, n_prefix), overlap, tokenizer):
        covered = [i for i, s in enumerate(starts) if s < b and s + len(units[i][1]["text"]) > a]
        first = units[covered[0]][0]
        chunks.append(
            {
                "section": first["section"],
                "section_raw": first["section_raw"],
                "text": prefix + body[a:b],
                "n_tokens": 0,
                "para_ids": [units[i][1]["para_id"] for i in covered],
            }
        )
    return [{**c, "parent_index": i} for i, c in enumerate(chunks)]
```

## 2. Training: MiniLM with (cached) MNRL and paper-unique batches

*src/rpa/train.py: `fine_tune_minilm`*, 24 lines

```python
def fine_tune_minilm(triplets: list[dict], cfg: dict, run_dir: Path, max_steps: int | None = None):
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
```

## 3. Milvus schema (FLAT + BM25 function) and hybrid search (RRF)

*src/rpa/index.py: `collection_schema`, `hybrid_search`*, 61 lines

```python
def collection_schema(cfg: dict):
    ix, n = cfg["index"], cfg["index"]["max_chars"]
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=n["chunk_id"])
    for name in ("paper_id", "split", "section", "title", "chunker_version"):
        schema.add_field(name, DataType.VARCHAR, max_length=n[name])
    schema.add_field("position", DataType.INT64)
    schema.add_field(
        "chunk_text",
        DataType.VARCHAR,
        max_length=n["chunk_text"],
        enable_analyzer=True,
        analyzer_params={"type": ix["bm25_analyzer"]},
    )
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=ix["dim"])
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(
        Function(
            name="bm25",
            function_type=FunctionType.BM25,
            input_field_names=["chunk_text"],
            output_field_names=["sparse"],
        )
    )
    return schema


def hybrid_search(
    client: MilvusClient,
    query: str,
    query_vec: np.ndarray,
    cfg: dict,
    top_k: int | None = None,
    filter: str = "",
) -> list[dict]:
    ix = cfg["index"]
    n = ix["candidates_per_leg"] if top_k is None else max(top_k, ix["candidates_per_leg"])
    reqs = [
        AnnSearchRequest(
            data=[query_vec.astype(np.float32).tolist()],
            anns_field="dense",
            param={"metric_type": ix["metric"]},
            limit=n,
            expr=filter or None,
        ),
        AnnSearchRequest(
            data=[query],
            anns_field="sparse",
            param={"metric_type": "BM25"},
            limit=n,
            expr=filter or None,
        ),
    ]
    hits = client.hybrid_search(
        ix["collection"],
        reqs=reqs,
        ranker=RRFRanker(ix["rrf_k"]),
        limit=top_k or ix["top_k"],
        output_fields=OUTPUT_FIELDS,
    )[0]
    return [hit_record(h, h["distance"]) for h in hits]
```

## 4. Reranker with the per-paper cap

*src/rpa/rerank.py: `cap_per_paper`, `rerank`*, 25 lines

```python
def cap_per_paper(ranked: list[dict], top_k: int, max_per_paper: int) -> list[dict]:
    out, per_paper = [], {}
    for p in ranked:
        if per_paper.get(p["paper_id"], 0) < max_per_paper:
            out.append(p)
            per_paper[p["paper_id"]] = per_paper.get(p["paper_id"], 0) + 1
            if len(out) == top_k:
                break
    return out


def rerank(
    model,
    query: str,
    passages: list[dict],
    top_k: int | None = None,
    max_per_paper: int | None = None,
    batch_size: int = 32,
) -> list[dict]:
    scores = score_passages(model, query, passages, batch_size)
    order = np.argsort(-scores, kind="stable")
    ranked = [{**passages[i], "rerank_score": float(scores[i])} for i in order]
    if top_k is None:
        return ranked
    return cap_per_paper(ranked, top_k, max_per_paper or top_k)
```

## 5. Summary prompt

*prompts/summarize_v1.txt*, 13 lines

```text
You are a research assistant for NLP. Answer the research query using ONLY the passages below. Each passage starts with its citation label in square brackets.

Query: $query

Passages:
$passages

Write the answer:
- $min_sentences to $max_sentences sentences of plain prose that answer the query. No headings, no bullet points, no preamble.
- Synthesize across papers: say where they agree or differ, and name the papers' methods or findings.
- End every sentence with one or more citation labels copied exactly from the passages, for example [1604.02201:c0007] or [1604.02201:c0007][1907.03060:c0002]. Every sentence needs at least one label.
- Use only facts stated in the passages. No outside knowledge. Never invent a label.
- If the passages do not contain an answer to the query, reply with exactly this sentence and nothing else: $no_answer
```

## 6. Citation check

*src/rpa/cite.py: `judge_sentence`, `check_citations`*, 39 lines

```python
def judge_sentence(sentence: str, retrieved: set[str], cfg: dict) -> dict:
    labels = parse_citations(sentence, cfg["cite"]["label_pattern"])
    if is_no_answer(sentence, cfg):
        reason = "no_answer"
    elif not labels:
        reason = "no_citation"
    elif any(label not in retrieved for label in labels):
        reason = "unretrieved_id"
    else:
        reason = "ok"
    return {
        "text": sentence,
        "labels": labels,
        "kept": reason in ("ok", "no_answer"),
        "reason": reason,
    }


def check_citations(summary: str, passages: list[dict], cfg: dict) -> dict:
    retrieved = {p["chunk_id"] for p in passages}
    sentences = [
        judge_sentence(s, retrieved, cfg)
        for s in split_sentences(summary, cfg["cite"]["label_pattern"])
    ]
    kept = [s for s in sentences if s["kept"]]
    dropped = [s for s in sentences if not s["kept"]]
    share = len(dropped) / len(sentences) if sentences else 1.0
    citations = list(dict.fromkeys(label for s in kept for label in s["labels"]))
    text = " ".join(s["text"] for s in kept) or cfg["cite"]["no_answer_text"]
    return {
        "summary": text,
        "sentences": sentences,
        "citations": citations,
        "sources": source_list(citations, passages, cfg),
        "dropped": len(dropped),
        "dropped_share": share,
        "flagged": share > cfg["cite"]["max_dropped_share"],
        "no_answer": not citations,
    }
```

## 7. The whole flow

*src/rpa/pipeline.py: `answer_query`*, 11 lines

```python
def answer_query(query: str, cfg: dict) -> dict:
    t: dict = {}
    query_vec = timed(t, "embed", embed_query, query, cfg)
    candidates = timed(t, "hybrid_search", hybrid_search, get_client(cfg), query, query_vec, cfg)
    passages = timed(
        t, "select_passages", select_passages, query, candidates, cfg, cfg["rerank"]["enabled"]
    )
    raw = timed(t, "summarize", summarize, query, passages, cfg)
    checked = timed(t, "check_citations", check_citations, raw, passages, cfg)
    t["total"] = sum(t.values())
    return {"query": query, **checked, "raw_summary": raw, "passages": passages, "timings_ms": t}
```
