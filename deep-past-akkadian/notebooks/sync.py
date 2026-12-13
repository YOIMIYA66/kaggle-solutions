"""Embed src/akkadian_mbr.py and src/inference.py into the standalone v6.4 notebook."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent
target = folder / "dual-byt5-replay-v6.4.ipynb"


def snapshot(name: str) -> list[str]:
    code = (folder.parent / "src" / f"{name}.py").read_text(encoding="utf-8")
    lines = code.splitlines(keepends=True)
    for node in reversed(ast.parse(code).body):
        if isinstance(node, ast.ImportFrom) and node.module == "akkadian_mbr":
            lines[node.lineno - 1 : node.end_lineno] = [
                "# Uses akkadian_mbr from the preceding cell.\n"
            ]
    return lines


if __name__ == "__main__":
    nb = json.loads(target.read_text(encoding="utf-8"))
    cells = {c["id"]: c for c in nb["cells"]}
    for name in ("akkadian_mbr", "inference"):
        src = snapshot(name)
        if "--check" in sys.argv and src != cells[name]["source"]:
            sys.exit(
                "Notebook is stale. Run: python deep-past-akkadian/notebooks/sync.py"
            )
        cells[name]["source"] = src
    if "--check" not in sys.argv:
        target.write_text(
            json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
