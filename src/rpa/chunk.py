"""Structure-based chunking of normalized QASPER papers.

A paper becomes ordered *blocks* (abstract, body sections, captions); each block holds
*units* (paragraphs) with their QASPER paragraph id. Chunkers group units into chunks:

- section:   pack consecutive paragraphs of one section up to the token budget.
- paragraph: one paragraph per chunk; short ones merged with the next, long ones split.
- fixed:     sliding token windows over the whole paper text, ignoring structure.
- parent_child: section-packed *parents*; each parent split into small *children*.
  Children are retrieved; the parent is what is returned.

Every chunker returns (children, parents). For non parent-child methods each chunk is its own
parent, so retrieval and evaluation use one code path. Budgets: ``max_tokens`` is the model
input length; chunk text (``title | section`` prefix + body) gets ``max_tokens - 2`` tokens.
Long paragraphs are split at sentence boundaries, and a sentence longer than the budget
is split into token windows.
"""

import json
import logging
import re
import time
from pathlib import Path

import pandas as pd

from rpa.config import resolve_path
from rpa.embed import count_tokens, load_tokenizer
from rpa.io_utils import read_parquet, write_manifest, write_parquet
from rpa.load_data import corpus_paths

logger = logging.getLogger(__name__)

SPECIAL_TOKENS = 2  # [CLS] + [SEP]
CHUNK_FILES = ("chunks.parquet", "parents.parquet")
MIN_BODY_TOKENS = 16
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


# ---------- paper -> blocks of units ----------


def top_level(name: str) -> str:
    """Return the top-level part of a QASPER section name ('A ::: B' -> 'a'), lowercased."""
    return name.split(":::")[0].strip().lower()


def is_dropped_section(name: str, patterns: list[str]) -> bool:
    """True if the top-level section name matches a drop pattern (references, acks)."""
    return any(re.search(p, top_level(name)) for p in patterns)


def normalize_section_name(name: str, name_map: dict[str, list[str]], other: str) -> str:
    """Map a raw section name to a normalized one (first matching pattern wins)."""
    top = top_level(name)
    for normalized, patterns in name_map.items():
        if any(re.search(p, top) for p in patterns):
            return normalized
    return other


def make_block(section: str, section_raw: str, units: list[dict]) -> dict:
    """A block is one section's worth of units that a chunk never crosses."""
    return {"section": section, "section_raw": section_raw, "units": units}


def paper_blocks(paper: dict, cfg: dict) -> list[dict]:
    """Turn a paper into ordered blocks: abstract, kept body sections, captions.

    Units are {para_id, text}; ids follow load_data (``s{i}p{j}``), plus ``abs`` and ``cap{i}``.
    Sections with no paragraphs or matching ``drop_section_patterns`` are skipped.
    """
    c = cfg["chunking"]
    blocks = []
    if c["include_abstract"] and paper["abstract"].strip():
        blocks.append(
            make_block("Abstract", "Abstract", [{"para_id": "abs", "text": paper["abstract"]}])
        )
    for si, sec in enumerate(paper["sections"]):
        name, paras = sec["section_name"], list(sec["paragraphs"])
        if not paras or is_dropped_section(name, c["drop_section_patterns"]):
            continue
        units = [{"para_id": f"s{si}p{pi}", "text": t} for pi, t in enumerate(paras)]
        normalized = normalize_section_name(name, c["section_name_map"], c["other_section_name"])
        blocks.append(make_block(normalized, name, units))
    if c["include_captions"]:
        caps = [{"para_id": f"cap{i}", "text": t} for i, t in enumerate(paper["captions"]) if t]
        blocks.extend(make_block("Captions", "Figures and tables", [u]) for u in caps)
    return blocks


def add_unit_tokens(blocks: list[dict], tokenizer) -> list[dict]:
    """Add the token count ``n`` to every unit (one batched tokenizer call per paper)."""
    units = [u for b in blocks for u in b["units"]]
    for u, n in zip(units, count_tokens(tokenizer, [u["text"] for u in units]), strict=True):
        u["n"] = int(n)
    return blocks


def section_label(block: dict, form: str) -> str:
    """The section name shown in the chunk prefix: raw QASPER name or normalized name."""
    return block["section_raw"] if form == "raw" else block["section"]


# ---------- splitting long units ----------


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at ., ! or ? followed by whitespace and a capital/digit."""
    return [s for s in SENTENCE_END.split(text.strip()) if s]


def is_word_start(offsets: list, i: int) -> bool:
    """True if token ``i`` starts a new word (there is a gap before it), or is the first/last."""
    return i <= 0 or i >= len(offsets) or offsets[i][0] > offsets[i - 1][1]


def snap(offsets: list, start: int, end: int) -> tuple[int, int]:
    """Shrink a token window so it neither starts nor ends inside a word.

    Cutting mid-word re-tokenizes differently and can exceed the budget. Falls back to the
    unsnapped window when a single "word" is longer than the window.
    """
    s, e = start, end
    while s < e and not is_word_start(offsets, s):
        s += 1
    while e > s and not is_word_start(offsets, e):
        e -= 1
    return (s, e) if e > s else (start, end)


def token_windows(text: str, size: int, overlap: int, tokenizer) -> list[tuple[int, int]]:
    """Character spans of consecutive windows of at most ``size`` tokens, ``overlap`` tokens
    shared between neighbours, with edges snapped to word boundaries."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    if not offsets:
        return []
    spans, stride, start = [], max(size - overlap, 1), 0
    while True:
        end = min(start + size, len(offsets))
        s, e = snap(offsets, start, end)
        spans.append((offsets[s][0], offsets[e - 1][1]))
        if end == len(offsets):
            return spans
        start += stride


def split_unit(unit: dict, budget: int, tokenizer, sentence_overlap: int) -> list[dict]:
    """Split a unit longer than ``budget`` into pieces of at most ``budget`` tokens.

    Sentences are packed greedily, repeating ``sentence_overlap`` sentences between pieces
    when they fit; a single over-long sentence is cut into token windows. Pieces keep the
    unit's para_id. A unit that fits is returned unchanged.
    """
    if unit["n"] <= budget:
        return [unit]
    sentences = []
    for sent in split_sentences(unit["text"]):
        n = int(count_tokens(tokenizer, [sent])[0])
        if n <= budget:
            sentences.append((sent, n))
        else:
            spans = token_windows(sent, budget, 0, tokenizer)
            sentences.extend((sent[a:b], None) for a, b in spans)
    sentences = [
        (s, n if n is not None else int(count_tokens(tokenizer, [s])[0])) for s, n in sentences
    ]
    return [
        {
            "para_id": unit["para_id"],
            "text": " ".join(s for s, _ in group),
            "n": sum(n for _, n in group),
        }
        for group in pack_sentences(sentences, budget, sentence_overlap)
    ]


def pack_sentences(sentences: list[tuple[str, int]], budget: int, overlap: int) -> list[list]:
    """Greedily pack (sentence, n_tokens) pairs into groups of at most ``budget`` tokens."""
    groups, current = [], []
    for sent in sentences:
        if current and sum(n for _, n in current) + sent[1] > budget:
            groups.append(current)
            carry = current[-overlap:] if overlap else []
            current = carry if sum(n for _, n in carry) + sent[1] <= budget else []
        current.append(sent)
    if current:
        groups.append(current)
    return groups


# ---------- grouping units into chunks ----------


def pack_units(units: list[dict], budget: int, stop_at: int) -> list[list[dict]]:
    """Group consecutive units: start a new group when the next unit would exceed ``budget``
    or the current group already has ``stop_at`` tokens.

    ``stop_at = budget`` packs greedily (section method); ``stop_at = min_paragraph_tokens``
    only merges short units (paragraph method). A short final group joins the previous one
    when it fits.
    """
    groups: list[list[dict]] = []
    for unit in units:
        size = sum(u["n"] for u in groups[-1]) if groups else 0
        if groups and size < stop_at and size + unit["n"] <= budget:
            groups[-1].append(unit)
        else:
            groups.append([unit])
    if len(groups) > 1:
        last, prev = groups[-1], groups[-2]
        if (
            sum(u["n"] for u in last) < stop_at <= budget
            and sum(u["n"] for u in prev + last) <= budget
        ):
            groups[-2:] = [prev + last]
    return groups


def group_block(
    units: list[dict], method: str, budget: int, cfg: dict, tokenizer
) -> list[list[dict]]:
    """Split long units, then group them with the section or paragraph rule."""
    c = cfg["chunking"]
    pieces = [p for u in units for p in split_unit(u, budget, tokenizer, c["sentence_overlap"])]
    stop_at = budget if method == "section" else c["min_paragraph_tokens"]
    return pack_units(pieces, budget, stop_at)


def body_budget(max_tokens: int, prefix_tokens: int) -> int:
    """Tokens left for the body after the special tokens and the prefix."""
    return max(max_tokens - SPECIAL_TOKENS - prefix_tokens, MIN_BODY_TOKENS)


# ---------- chunk records ----------


def make_chunk(block: dict, units: list[dict], prefix: str, prefix_tokens: int) -> dict:
    """One chunk from a group of units: prefixed text, estimated tokens, covered para ids."""
    return {
        "section": block["section"],
        "section_raw": block["section_raw"],
        "text": prefix + "\n".join(u["text"] for u in units),
        "n_tokens": prefix_tokens + sum(u["n"] for u in units),
        "para_ids": list(dict.fromkeys(u["para_id"] for u in units)),
    }


def block_prefixes(paper: dict, blocks: list[dict], cfg: dict, tokenizer) -> list[tuple]:
    """(prefix text, prefix tokens) per block: ``title | section`` then a newline."""
    form = cfg["chunking"]["prefix_section_form"]
    prefixes = [f"{paper['title']} | {section_label(b, form)}\n" for b in blocks]
    return list(zip(prefixes, count_tokens(tokenizer, prefixes).tolist(), strict=True))


def structured_chunks(
    paper: dict, cfg: dict, tokenizer, method: str, max_tokens: int, child: dict | None = None
) -> tuple[list[dict], list[dict]]:
    """Section or paragraph chunks of one paper; with ``child``, parent-child chunks.

    Returns (children, parents); each child has ``parent_index`` into parents. Without a child
    spec, each chunk is both child and parent.
    """
    blocks = add_unit_tokens(paper_blocks(paper, cfg), tokenizer)
    children, parents = [], []
    for block, (prefix, n_prefix) in zip(
        blocks, block_prefixes(paper, blocks, cfg, tokenizer), strict=True
    ):
        budget = body_budget(max_tokens, n_prefix)
        for group in group_block(block["units"], method, budget, cfg, tokenizer):
            parent = make_chunk(block, group, prefix, n_prefix)
            parents.append(parent)
            if child is None:
                children.append({**parent, "parent_index": len(parents) - 1})
                continue
            child_budget = body_budget(child["max_tokens"], n_prefix)
            for sub in group_block(group, child["method"], child_budget, cfg, tokenizer):
                children.append(
                    {**make_chunk(block, sub, prefix, n_prefix), "parent_index": len(parents) - 1}
                )
    return children, parents


def chunk_by_section(paper: dict, cfg: dict, tokenizer, max_tokens: int) -> list[dict]:
    """Method A: one section per chunk, long sections split on paragraph (then sentence) bounds."""
    return structured_chunks(paper, cfg, tokenizer, "section", max_tokens)[0]


def chunk_by_paragraph(paper: dict, cfg: dict, tokenizer, max_tokens: int) -> list[dict]:
    """Method B: one paragraph per chunk; short ones merged with the next, long ones split."""
    return structured_chunks(paper, cfg, tokenizer, "paragraph", max_tokens)[0]


def chunk_fixed(paper: dict, cfg: dict, tokenizer, max_tokens: int, overlap: int) -> list[dict]:
    """Method C: token windows over the whole paper text (title prefix only, no structure).

    Coverage: every unit whose characters overlap the window. ``section`` is the section of the
    window's first unit.
    """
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


def chunk_paper(paper: dict, cfg: dict, tokenizer, spec: dict) -> tuple[list[dict], list[dict]]:
    """Chunk one paper with a variant spec from config. Returns (children, parents)."""
    method = spec["method"]
    if method in ("section", "paragraph"):
        return structured_chunks(paper, cfg, tokenizer, method, spec["max_tokens"])
    if method == "fixed":
        chunks = chunk_fixed(paper, cfg, tokenizer, spec["max_tokens"], spec["overlap"])
        return chunks, [dict(c) for c in chunks]
    if method == "parent_child":
        parent = spec["parent"]
        return structured_chunks(
            paper, cfg, tokenizer, parent["method"], parent["max_tokens"], spec["child"]
        )
    raise ValueError(f"unknown chunking method {method!r}")


def add_ids(paper: dict, children: list[dict], parents: list[dict], version: str) -> tuple:
    """Give chunks ids and paper metadata. Children: c0000…; parents: p0000… (or c… if same).

    ``uid`` = ``paper_id:chunk_id`` is the global key and the citation label.
    """
    same = all(c["parent_index"] == i for i, c in enumerate(children)) and len(children) == len(
        parents
    )
    meta = {
        "paper_id": paper["paper_id"],
        "split": paper["split"],
        "title": paper["title"],
        "chunker_version": version,
    }
    parent_ids = [f"{'c' if same else 'p'}{i:04d}" for i in range(len(parents))]
    out_parents = [
        {**meta, "parent_id": pid, "uid": f"{paper['paper_id']}:{pid}", "position": i, **p}
        for i, (pid, p) in enumerate(zip(parent_ids, parents, strict=True))
    ]
    out_children = []
    for i, c in enumerate(children):
        rec = {k: v for k, v in c.items() if k != "parent_index"}
        cid = f"c{i:04d}"
        out_children.append(
            {
                **meta,
                "chunk_id": cid,
                "uid": f"{paper['paper_id']}:{cid}",
                "parent_id": parent_ids[c["parent_index"]],
                "position": i,
                **rec,
            }
        )
    return out_children, out_parents


# ---------- corpus ----------


def chunk_corpus(papers: pd.DataFrame, variant: str, cfg: dict, tokenizer) -> tuple:
    """Chunk every paper with one variant. Returns (chunks DataFrame, parents DataFrame).

    ``n_tokens`` is recounted on the final text; chunks over budget are logged.
    """
    spec = cfg["chunking"]["variants"][variant]
    version = f"{variant}-{cfg['chunking']['version']}"
    all_children, all_parents = [], []
    for paper in papers.to_dict("records"):
        children, parents = add_ids(paper, *chunk_paper(paper, cfg, tokenizer, spec), version)
        all_children += children
        all_parents += parents
    chunks, parents = pd.DataFrame(all_children), pd.DataFrame(all_parents)
    for df in (chunks, parents):
        df["n_tokens"] = count_tokens(tokenizer, df["text"].tolist())
    limit = (spec["child"] if spec["method"] == "parent_child" else spec)[
        "max_tokens"
    ] - SPECIAL_TOKENS
    over = int((chunks["n_tokens"] > limit).sum())
    if over:
        logger.warning("%s: %d chunks over the %d-token limit", variant, over, limit)
    return chunks, parents


def chunk_settings(cfg: dict, variant: str) -> dict:
    """Config values that determine a variant's chunks (a change triggers re-chunking)."""
    c = cfg["chunking"]
    shared = {k: v for k, v in c.items() if k not in ("default", "variants")}
    return {"variant": variant, "spec": c["variants"][variant], **shared}


def variant_dir(cfg: dict, variant: str) -> Path:
    """data/chunks/<variant>/ (resolved against the project root)."""
    return resolve_path(cfg, cfg["paths"]["chunks_dir"]) / variant


def is_chunked(cfg: dict, variant: str) -> bool:
    """True if the variant's chunk files exist and were made with the current settings."""
    manifest = variant_dir(cfg, variant) / "chunks.parquet.manifest.json"
    files_exist = all((variant_dir(cfg, variant) / f).exists() for f in CHUNK_FILES)
    if not (files_exist and manifest.exists()):
        return False
    return json.loads(manifest.read_text()).get("settings") == chunk_settings(cfg, variant)


def chunk_stats(chunks: pd.DataFrame, parents: pd.DataFrame) -> dict:
    """Counts and token-length percentiles for one variant's chunks and parents."""

    def pct(s: pd.Series) -> dict:
        q = s.quantile([0.05, 0.5, 0.95])
        return {"p5": int(q[0.05]), "p50": int(q[0.5]), "p95": int(q[0.95]), "max": int(s.max())}

    papers = chunks["paper_id"].nunique()
    return {
        "chunks": len(chunks),
        "parents": len(parents),
        "papers": papers,
        "chunks_per_paper": len(chunks) / papers,
        "parents_per_paper": len(parents) / papers,
        "chunk_tokens": pct(chunks["n_tokens"]),
        "parent_tokens": pct(parents["n_tokens"]),
    }


def run_chunking(cfg: dict, variants: list[str] | None = None, force: bool = False) -> dict:
    """Stage entry point: chunk the corpus with each variant (all by default).

    Writes data/chunks/<variant>/chunks.parquet and parents.parquet with manifests; skips
    variants that are already chunked with the same settings. Returns {variant: stats}.
    """
    papers = read_parquet(corpus_paths(cfg)[0])
    tokenizer = load_tokenizer(cfg["chunking"]["tokenizer"])
    results = {}
    for variant in variants or list(cfg["chunking"]["variants"]):
        out = variant_dir(cfg, variant)
        if is_chunked(cfg, variant) and not force:
            logger.info("%s: already chunked; skipping", variant)
            chunks, parents = (read_parquet(out / f) for f in CHUNK_FILES)
        else:
            start = time.time()
            chunks, parents = chunk_corpus(papers, variant, cfg, tokenizer)
            for df, name in ((chunks, "chunks.parquet"), (parents, "parents.parquet")):
                write_parquet(df, out / name)
                write_manifest(
                    out / name,
                    [str(corpus_paths(cfg)[0])],
                    cfg,
                    {"rows": len(df)},
                    extra={"settings": chunk_settings(cfg, variant)},
                )
            logger.info("%s: %d chunks in %.1fs", variant, len(chunks), time.time() - start)
        results[variant] = chunk_stats(chunks, parents)
    return results
