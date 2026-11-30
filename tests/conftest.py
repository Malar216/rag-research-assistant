"""Shared test helpers: a word-level stand-in tokenizer (one token per whitespace word)."""

import re

import pytest

from rpa.config import load_config


def word_tokenizer(texts, add_special_tokens=False, return_offsets_mapping=False):
    """Mimics the parts of a HF fast tokenizer the code uses; one token per non-space run."""

    def encode(text):
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        out = {"input_ids": list(range(len(spans)))}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out

    if isinstance(texts, str):
        return encode(texts)
    encoded = [encode(t) for t in texts]
    return {key: [e[key] for e in encoded] for key in encoded[0]} if encoded else {"input_ids": []}


@pytest.fixture
def tok():
    return word_tokenizer


@pytest.fixture
def cfg():
    return load_config(env={})
