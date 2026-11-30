"""Query-focused summary with citations (Phase 8): one LLM call over the reranked passages."""

from rpa.llm import generate, llm_options, load_prompt


def passage_block(passages: list[dict]) -> str:
    """Passages for the prompt: "[label] Title | Section" then the passage body."""
    blocks = []
    for p in passages:
        body = p["chunk_text"].split("\n", 1)[-1].strip()
        blocks.append(f"[{p['chunk_id']}] {p['title']} | {p['section']}\n{body}")
    return "\n\n".join(blocks)


def build_prompt(query: str, passages: list[dict], cfg: dict) -> str:
    """Fill the versioned summary prompt (``summarize.prompt_file``) with the query, the
    labelled passages, the sentence range and the exact no-answer sentence."""
    s = cfg["summarize"]
    return load_prompt(cfg, s["prompt_file"]).substitute(
        query=query,
        passages=passage_block(passages),
        min_sentences=s["min_sentences"],
        max_sentences=s["max_sentences"],
        no_answer=cfg["cite"]["no_answer_text"],
    )


def summarize(query: str, passages: list[dict], cfg: dict) -> str:
    """The summarizer's raw answer (citations still unchecked). Thinking off, num_ctx set."""
    prompt = build_prompt(query, passages, cfg)
    return generate(prompt, cfg["llm"]["summarizer_model"], **llm_options(cfg, "summarize"))
