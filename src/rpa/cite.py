"""Deterministic citation check (no LLM).

Every sentence of a summary must cite at least one retrieved passage as [paper_id:chunk_id].
Sentences with no label, or with any label that was not retrieved, are dropped. The response
is flagged when more than ``cite.max_dropped_share`` of its sentences were dropped. The one
sentence allowed without a label is the configured "passages do not answer" sentence.
"""

import re

BRACKET = re.compile(r"\[([^\[\]]+)\]")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
LEADING_BRACKETS = re.compile(r"^(?:\s*\[[^\[\]]+\])+\s*")


def parse_citations(text: str, label_pattern: str) -> list[str]:
    """Citation labels in ``text``, in order, without duplicates. A bracket may hold several
    labels separated by ';' or ','. Brackets that hold no label (e.g. "[1]") are ignored."""
    label = re.compile(rf"^{label_pattern}$")
    found = []
    for group in BRACKET.findall(text):
        for part in re.split(r"[;,]", group):
            part = part.strip()
            if label.match(part) and part not in found:
                found.append(part)
    return found


def strip_citations(text: str, label_pattern: str) -> str:
    """``text`` without its citation brackets (for display and for matching sentences)."""
    label = re.compile(label_pattern)
    out = BRACKET.sub(lambda m: "" if label.search(m.group(1)) else m.group(0), text)
    return re.sub(r"\s+([.,;!?])", r"\1", re.sub(r"\s{2,}", " ", out)).strip()


def split_sentences(text: str, label_pattern: str) -> list[str]:
    """Split a summary into sentences. Citations written after a full stop belong to the
    sentence before them, and a fragment starting in lower case (after an abbreviation such
    as "et al.") joins the sentence before it."""
    sentences: list[str] = []
    for piece in SENTENCE_END.split(text.strip()):
        lead = LEADING_BRACKETS.match(piece)
        if sentences and lead and parse_citations(lead.group(0), label_pattern):
            sentences[-1] = f"{sentences[-1]} {lead.group(0).strip()}"
            piece = piece[lead.end() :]
        bare = strip_citations(piece, label_pattern).strip(" .")
        if sentences and bare and bare[0].islower():
            sentences[-1] = f"{sentences[-1]} {piece.strip()}"
        elif bare:
            sentences.append(piece.strip())
    return sentences


def letters_only(text: str) -> str:
    """Lower-case letters and spaces only (for comparing sentences loosely)."""
    return re.sub(r"[^a-z ]", "", text.lower()).strip()


def is_no_answer(sentence: str, cfg: dict) -> bool:
    """True if the sentence is the configured "passages do not answer" sentence."""
    bare = strip_citations(sentence, cfg["cite"]["label_pattern"])
    return letters_only(bare) == letters_only(cfg["cite"]["no_answer_text"])


def judge_sentence(sentence: str, retrieved: set[str], cfg: dict) -> dict:
    """{text, labels, kept, reason} for one sentence. reason: ok | no_answer | no_citation |
    unretrieved_id."""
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


def source_list(labels: list[str], passages: list[dict], cfg: dict) -> list[dict]:
    """Numbered sources for the cited labels: title, section and a snippet of each passage."""
    by_id, width = {p["chunk_id"]: p for p in passages}, cfg["cite"]["snippet_chars"]
    sources = []
    for n, label in enumerate(labels, 1):
        p = by_id[label]
        body = p["chunk_text"].split("\n", 1)[-1].replace("\n", " ")
        sources.append(
            {
                "n": n,
                "label": label,
                "paper_id": p["paper_id"],
                "title": p["title"],
                "section": p["section"],
                "snippet": body[:width] + ("…" if len(body) > width else ""),
            }
        )
    return sources


def check_citations(summary: str, passages: list[dict], cfg: dict) -> dict:
    """Keep only sentences that cite retrieved passages; build the source list.

    Returns {summary, sentences, citations, sources, dropped, dropped_share, flagged,
    no_answer}. If every sentence is dropped, the summary becomes the no-answer sentence.
    """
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
