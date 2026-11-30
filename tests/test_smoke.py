"""Smoke tests: config loads, package imports, CLI help lists every command."""

import importlib

from typer.testing import CliRunner

from rpa.cli import app
from rpa.config import load_config

EXPECTED_COMMANDS = [
    "load-data",
    "eda",
    "chunk",
    "compare-chunkers",
    "generate-queries",
    "baselines",
    "mine-negatives",
    "train",
    "ingest",
    "build-all",
    "search",
    "query",
    "eval",
]


def test_config_loads_with_required_sections():
    cfg = load_config(env={})
    for section in ["paths", "data", "chunking", "embedding", "llm", "index", "rerank", "eval"]:
        assert section in cfg
    assert cfg["index"]["rrf_k"] == 60
    assert cfg["rerank"]["top_k"] == 8 and cfg["rerank"]["max_per_paper"] == 3


def test_index_is_exact_flat_only():
    idx = load_config(env={})["index"]
    assert idx["index_type"] == "FLAT" and idx["metric"] == "COSINE"
    banned = {"hnsw_m", "hnsw_ef", "hnsw_ef_construction", "ef", "ef_grid", "nlist", "nprobe"}
    assert not banned & set(idx)


def test_env_override_is_typed():
    cfg = load_config(env={"RPA__RERANK__TOP_K": "10", "RPA__INDEX__URI": "http://h:19530"})
    assert cfg["rerank"]["top_k"] == 10
    assert cfg["index"]["uri"] == "http://h:19530"


def test_package_imports():
    for name in ["rpa", "rpa.config", "rpa.io_utils", "rpa.cli"]:
        importlib.import_module(name)


def test_cli_help_lists_every_command():
    result = CliRunner().invoke(app, ["--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    for cmd in EXPECTED_COMMANDS:
        assert cmd in result.output


def test_io_roundtrip(tmp_path):
    from rpa.io_utils import append_jsonl, done_ids, write_manifest

    path = tmp_path / "out.jsonl"
    append_jsonl({"id": "a"}, path)
    append_jsonl({"id": "b"}, path)
    assert done_ids(path, "id") == {"a", "b"}
    manifest = write_manifest(path, ["in.parquet"], {"x": 1}, {"rows": 2})
    assert manifest.exists()


def test_torch_and_faiss_share_one_openmp_runtime():
    """OpenMP fix: faiss (via milvus-lite) + torch in one process must not abort or hang."""
    import subprocess
    import sys

    code = (
        "import faiss, torch, numpy as np\n"
        "x = np.random.default_rng(0).standard_normal((2000, 64)).astype('float32')\n"
        "i = faiss.IndexFlatIP(64); i.add(x); i.search(x[:10], 3)\n"
        "t = torch.from_numpy(x); (t @ t.T).sum()\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0 and "ok" in result.stdout, (
        "OpenMP clash: run scripts/fix_openmp.sh\n" + result.stderr[-500:]
    )
