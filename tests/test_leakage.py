"""Leakage guard: no TEST or VALIDATION paper in any training file.

Checks every training file that exists (train pairs, triplets; full run and dry run).
Skips files that have not been built yet.
"""

import pandas as pd
import pytest

from rpa.config import load_config, resolve_path
from rpa.io_utils import read_jsonl
from rpa.load_data import corpus_paths

CFG = load_config(env={})
Q = CFG["queries"]
DIRS = [resolve_path(CFG, CFG["paths"]["queries_dir"]), resolve_path(CFG, Q["dry_run_dir"])]
TRAINING_FILES = [d / Q[k] for d in DIRS for k in ("train_pairs_file", "triplets_file")] + [
    p for d in DIRS for p in sorted(d.glob("raw_train_*.jsonl"))
]


@pytest.mark.parametrize("path", TRAINING_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_training_file_has_only_train_papers(path):
    if not path.exists():
        pytest.skip(f"{path.name} not built yet")
    papers = pd.read_parquet(corpus_paths(CFG)[0])
    split = papers.set_index("paper_id")["split"]
    rows = read_jsonl(path)
    paper_ids = set()
    for r in rows:
        for key in ("paper_id", "negative_paper_ids"):
            value = r.get(key)
            paper_ids |= set(value) if isinstance(value, list) else ({value} if value else set())
    bad = {p for p in paper_ids if split.get(p) != "train"}
    assert rows and not bad, f"{len(bad)} non-TRAIN papers in {path}: {sorted(bad)[:5]}"
