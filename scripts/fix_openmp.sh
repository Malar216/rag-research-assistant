#!/usr/bin/env bash
# Make faiss-cpu (pulled in by milvus-lite 3.x) share torch's OpenMP runtime.
# Without this, loading torch and faiss in one process aborts with
# "OMP: Error #15" or segfaults (macOS arm64).
# Idempotent: rerun after every `uv pip install` / `uv pip sync`.
set -euo pipefail
VENV="${1:-.venv}"
SP=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
TORCH_OMP="$SP/torch/lib/libomp.dylib"
FAISS_OMP="$SP/faiss/.dylibs/libomp.dylib"
[ -f "$TORCH_OMP" ] || { echo "torch libomp not found at $TORCH_OMP" >&2; exit 1; }
if [ -L "$FAISS_OMP" ]; then echo "already linked: $FAISS_OMP -> $(readlink "$FAISS_OMP")"; exit 0; fi
[ -f "$FAISS_OMP" ] && mv "$FAISS_OMP" "$FAISS_OMP.orig"
ln -s ../../torch/lib/libomp.dylib "$FAISS_OMP"
echo "linked $FAISS_OMP -> torch libomp"
