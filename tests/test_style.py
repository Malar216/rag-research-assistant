"""Code style: no classes, functions of about 40 lines at most, no module state."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_style.py"


def test_source_passes_the_style_audit():
    spec = importlib.util.spec_from_file_location("audit_style", SCRIPT)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    assert audit.findings(40) == []
