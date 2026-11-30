"""File helpers shared by every offline stage: Parquet, JSONL, manifests, resume keys."""

import json
import logging
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from rpa.config import config_hash

logger = logging.getLogger(__name__)


def ensure_parent(path: str | Path) -> Path:
    """Create the parent directory of ``path`` if missing; return ``path`` as a Path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Write ``df`` to ``path`` as Parquet (no index). Returns the path."""
    p = ensure_parent(path)
    df.to_parquet(p, index=False)
    logger.info("Wrote %d rows to %s", len(df), p)
    return p


def read_parquet(path: str | Path) -> pd.DataFrame:
    """Read a Parquet file into a DataFrame."""
    return pd.read_parquet(path)


def write_jsonl(rows: Iterable[dict], path: str | Path) -> int:
    """Overwrite ``path`` with one JSON object per line. Returns the row count."""
    p = ensure_parent(path)
    n = 0
    with p.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    logger.info("Wrote %d rows to %s", n, p)
    return n


def append_jsonl(row: dict, path: str | Path) -> None:
    """Append one JSON object to ``path`` and flush (checkpoint for resumable runs)."""
    p = ensure_parent(path)
    with p.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file into a list of dicts; a missing file gives []. Skips a torn last line."""
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with p.open() as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping unreadable line %d in %s", i + 1, p)
    return rows


def done_ids(path: str | Path, key: str) -> set[str]:
    """Return the set of ``row[key]`` values already written to a JSONL file (for resuming)."""
    return {str(r[key]) for r in read_jsonl(path) if key in r}


def write_manifest(
    output_path: str | Path,
    inputs: list[str],
    cfg: dict,
    counts: dict[str, int],
    extra: dict | None = None,
) -> Path:
    """Write ``<output_path>.manifest.json`` describing one stage output.

    Records the inputs, the config hash, row counts, a UTC timestamp and any ``extra``
    fields. Returns the manifest path.
    """
    out = Path(output_path)
    manifest_path = ensure_parent(out.with_name(out.name + ".manifest.json"))
    manifest = {
        "output": str(out),
        "inputs": [str(i) for i in inputs],
        "config_hash": config_hash(cfg),
        "counts": counts,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **(extra or {}),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def save_config_copy(cfg: dict, directory: str | Path) -> Path:
    """Save the config as ``config.yaml`` inside ``directory`` (next to a model or report)."""
    p = ensure_parent(Path(directory) / "config.yaml")
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p
