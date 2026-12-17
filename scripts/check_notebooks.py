#!/usr/bin/env python3
"""Structural and static-syntax check for notebooks/ (does not execute code)."""

import ast
import glob
import json
import os
import sys
import warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    files = sorted(glob.glob(os.path.join(REPO, "notebooks", "**", "*.ipynb"), recursive=True))
    errors = []
    code_cells = 0
    md_cells = 0
    syntax_bad = 0
    expected = 0
    with open(os.path.join(REPO, "notebooks", "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)
    expected = idx["totals"]["notebooks"]
    for path in files:
        rel = os.path.relpath(path, os.path.join(REPO, "notebooks"))
        try:
            nb = json.load(open(path, encoding="utf-8"))
        except Exception as exc:
            errors.append("%s: invalid JSON: %s" % (rel, exc))
            continue
        if nb.get("nbformat") != 4:
            errors.append("%s: nbformat is not 4" % rel)
        seen = set()
        for cell in nb.get("cells", []):
            cid = cell.get("id")
            if not cid or cid in seen:
                errors.append("%s: missing or duplicate cell id %r" % (rel, cid))
            seen.add(cid)
            if cell.get("cell_type") == "code":
                code_cells += 1
                if "outputs" not in cell or "execution_count" not in cell:
                    errors.append("%s: code cell lacks outputs/execution_count" % rel)
                src = "".join(cell.get("source", []))
                lines = [l for l in src.splitlines() if not l.lstrip().startswith(("%", "!"))]
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        ast.parse("\n".join(lines))
                except SyntaxError:
                    syntax_bad += 1
            elif cell.get("cell_type") == "markdown":
                md_cells += 1
            else:
                errors.append("%s: unknown cell type %r" % (rel, cell.get("cell_type")))
        meta = nb.get("metadata", {}).get("d2l_extended", {})
        if meta.get("verification") != "not_executed":
            errors.append("%s: missing verification=not_executed metadata" % rel)
    if len(files) != expected:
        errors.append("found %d notebooks, index.json expects %d" % (len(files), expected))
    print(json.dumps({
        "notebooks": len(files),
        "code_cells": code_cells,
        "markdown_cells": md_cells,
        "code_cells_not_standalone_syntax": syntax_bad,
        "structural_errors": len(errors),
        "examples": errors[:10],
    }, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
