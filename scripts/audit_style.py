"""Code-style audit: classes, long functions, module-level state in src/rpa.

Usage: .venv/bin/python scripts/audit_style.py [max_lines]
Function length excludes the docstring. Prints one line per finding; exit code 1 if any
class, long function or mutable state exists.
Constants (UPPER_CASE names bound to literals, compiled regexes, frozen schemas) are allowed;
so are functools.lru_cache loaders.
"""

import ast
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "rpa"


def findings(max_lines: int) -> list[str]:
    out = []
    for path in sorted(SRC.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = {getattr(b, "id", getattr(b, "attr", "")) for b in node.bases}
                if "TypedDict" not in bases:
                    out.append(f"{path.name}:{node.lineno} class {node.name}")
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                n = node.end_lineno - node.lineno + 1
                doc = node.body[0] if node.body else None
                if isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant):
                    n -= doc.end_lineno - doc.lineno + 1  # docstrings do not count
                if n > max_lines:
                    out.append(f"{path.name}:{node.lineno} function {node.name} ({n} lines)")
        for node in tree.body:
            if isinstance(node, ast.Assign | ast.AnnAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [t.id for t in targets if isinstance(t, ast.Name)]
                mutable = isinstance(node.value, ast.List | ast.Dict | ast.Set)
                alias = isinstance(node.value, ast.Subscript)  # type alias, e.g. Annotated[...]
                allowed = ("logger", "app", "__version__")
                lower = [] if alias else [n for n in names if not n.isupper() and n not in allowed]
                if lower or (mutable and not all(n.isupper() for n in names)):
                    out.append(f"{path.name}:{node.lineno} module state {names}")
    return out


if __name__ == "__main__":
    found = findings(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
    print("\n".join(found) or "clean")
    sys.exit(1 if found else 0)
