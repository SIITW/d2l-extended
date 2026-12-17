#!/usr/bin/env python3
"""Build per-chapter Jupyter notebooks from the Python code blocks in docs/.

One notebook is produced for each of the 87 chapters under
notebooks/<part-dir>/<chapter-dir>.ipynb. A notebook contains:

* a header cell with provenance, licence and the verification status;
* for every unit of the chapter, its headings as Markdown cells and every
  fenced python code block as a code cell.

The code cells are copied verbatim from the GitHub reading edition. They are
*not executed* by this script: running them needs PyTorch and the book's d2l
package plus the datasets and hardware named in each section. Syntax validity
of every code cell is checked with ast.parse and reported in notebooks/README.md.

Usage (from the repository root)::

    python3 scripts/build_notebooks.py
"""

from __future__ import annotations

import ast
import json
import os
import posixpath
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "docs")
OUT = os.path.join(REPO, "notebooks")

PART_RE = re.compile(r"^##\s+(第\s*\d+\s*篇.*)$")
CHAPTER_RE = re.compile(r"^###\s+(第\s*\d+\s*章.*)$")
ITEM_RE = re.compile(r"^\s*-\s+\[([^\]]+)\]\(([^)#\s]+)(?:#[^)]*)?\)\s*$")
PY_FENCE_RE = re.compile(r"^`{3}python\s*$")
FENCE_RE = re.compile(r"^`{3}")


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def parse_contents():
    parts = []
    cur_part = None
    cur_ch = None
    with open(os.path.join(DOCS, "contents.md"), encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            m = PART_RE.match(line)
            if m:
                cur_part = {"title": m.group(1).strip(), "chapters": []}
                parts.append(cur_part)
                continue
            m = CHAPTER_RE.match(line)
            if m and cur_part is not None:
                cur_ch = {"title": m.group(1).strip(), "items": []}
                cur_part["chapters"].append(cur_ch)
                continue
            m = ITEM_RE.match(line)
            if m and cur_ch is not None:
                cur_ch["items"].append((m.group(1).strip(), m.group(2).strip()))
    return parts


def syntax_ok(src: str):
    lines = []
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith(("%", "!")):
            continue
        lines.append(line)
    try:
        ast.parse("\n".join(lines))
        return True, ""
    except SyntaxError as exc:
        return False, "%s (line %s)" % (exc.msg, exc.lineno)


def extract_item(item_title: str, item_path: str):
    rel_from_nb = "../../docs/" + item_path
    cells = [md_cell("## %s\n\n[正文源文件](%s)\n" % (item_title, rel_from_nb))]
    with open(os.path.join(DOCS, item_path), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if PY_FENCE_RE.match(line):
            j = i + 1
            while j < n and not FENCE_RE.match(lines[j]):
                j += 1
            body = "\n".join(lines[i + 1:j]).strip("\n")
            if body.strip():
                cells.append(code_cell(body + "\n"))
            i = j + 1
            continue
        if FENCE_RE.match(line):
            j = i + 1
            while j < n and not FENCE_RE.match(lines[j]):
                j += 1
            i = j + 1
            continue
        m = re.match(r"^(#{2,6})\s+(.+?)\s*$", line)
        if m:
            level = min(6, len(m.group(1)) + 1)
            title = m.group(2).strip()
            if title and not title.startswith("<a id="):
                cells.append(md_cell("#" * level + " " + title + "\n"))
            i += 1
            continue
        i += 1
    return cells


def build_notebook(part_title: str, chapter: dict, chapter_dir: str):
    nb_cells = []
    header = (
        "# %s — 配套 Notebook\n\n"
        "> 自动生成：本 Notebook 由 `scripts/build_notebooks.py` 从 `docs/%s/` 的 Markdown 正文\n"
        "> 提取标题与 Python 代码块整理而成；请勿手工编辑，改动正文请重生成。\n\n"
        "> **运行状态：未执行（not executed）**。代码摘自教材正文，运行时需要 PyTorch 与本书配套的\n"
        "> `d2l` 包，以及相应节所需的数据集、内存或 GPU；本仓库只做结构整理与静态语法检查，\n"
        "> 不附带运行输出，也不保证每段代码可脱离上下文单独运行。\n\n"
        "> 所属篇：%s　·　对应正文章首页：`../../docs/%s/README.md`\n"
        "> 教材许可：CC BY-SA 4.0（非官方中文增订版）\n"
    ) % (chapter["title"], chapter_dir, part_title, chapter_dir)
    nb_cells.append(md_cell(header.replace("`", chr(96))))

    code_count = 0
    md_count = 1
    bad = []
    for item_title, item_path in chapter["items"]:
        cells = extract_item(item_title, item_path)
        for cell in cells:
            if cell["cell_type"] == "markdown":
                md_count += 1
            else:
                code_count += 1
                ok, msg = syntax_ok("".join(cell["source"]))
                if not ok:
                    bad.append(msg)
        nb_cells.extend(cells)

    for idx, cell in enumerate(nb_cells):
        cell["id"] = "cell-%03d" % idx
    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "d2l_extended": {
                "chapter": chapter["title"],
                "part": part_title,
                "source_dir": "docs/" + chapter_dir,
                "verification": "not_executed",
                "status": "structure-only; code cells copied from the textbook; syntax checked with ast.parse",
                "license": "CC BY-SA 4.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb, code_count, md_count, bad


def main() -> int:
    parts = parse_contents()
    index = {"generated_by": "scripts/build_notebooks.py", "verification": "not_executed", "parts": []}
    total_nb = total_code = total_md = total_bad = 0
    rows = []
    for part in parts:
        chapters_out = []
        for ch in part["chapters"]:
            target = ch["items"][0][1]
            chapter_dir = posixpath.dirname(target)
            nb, code_count, md_count, bad = build_notebook(part["title"], ch, chapter_dir)
            out_rel = chapter_dir + ".ipynb"
            out_path = os.path.join(OUT, out_rel)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(nb, fh, ensure_ascii=False, indent=1)
                fh.write("\n")
            total_nb += 1
            total_code += code_count
            total_md += md_count
            total_bad += len(bad)
            m = re.search(r"第\s*(\d+)\s*章", ch["title"])
            ch_no = int(m.group(1)) if m else 0
            chapters_out.append(
                {
                    "chapter": ch_no,
                    "title": ch["title"],
                    "notebook": out_rel,
                    "code_cells": code_count,
                    "markdown_cells": md_count,
                    "syntax_errors": len(bad),
                }
            )
            rows.append((part["title"], ch["title"], out_rel, code_count, md_count, len(bad)))
        index["parts"].append({"title": part["title"], "chapters": chapters_out})
    index["totals"] = {
        "parts": len(parts),
        "notebooks": total_nb,
        "code_cells": total_code,
        "markdown_cells": total_md,
        "syntax_errors": total_bad,
    }
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=1)
        fh.write("\n")

    lines = [
        "# notebooks/ — 配套 Jupyter Notebook",
        "",
        "本目录提供全书 **21 篇 · 87 章** 的逐章 Notebook：每章一个 `.ipynb`，由",
        "`scripts/build_notebooks.py` 从 `docs/` 下的 Markdown 正文自动提取标题与 Python 代码块生成。",
        "",
        "- **覆盖范围**：全部 87 章（每章一个 Notebook），共 **%d** 个 Notebook、**%d** 个代码单元。"
        % (total_nb, total_code),
        "- **内容**：每个 Notebook 顶部给出处、许可与运行状态；随后按正文单元给出小节标题与 python 代码块。",
        "- **运行状态：未执行（not executed）**。代码取自教材正文，需要 PyTorch 与本书配套的 `d2l` 包，",
        "  以及相应章节的数据集/GPU；本仓库不附带运行输出。代码块中形如 `d2l.*` 的接口与数据集下载",
        "  需按正文相应节的说明准备环境。",
        "- **静态检查**：生成时对每个代码单元调用 `ast.parse` 做语法检查，共 **%d** 个单元存在语法告警/错误"
        % total_bad,
        "  （例如省略号片段、伪代码或片段上下文）；这些单元保持教材原样，不擅自改写。",
        "- **生成方式**（在仓库根目录执行）：",
        "",
        "  ~~~bash",
        "  python3 scripts/build_notebooks.py",
        "  python3 scripts/check_notebooks.py   # 结构/字段/语法复核，不执行代码",
        "  ~~~",
        "",
        "  Notebook 是生成产物：**不要手工编辑**；若要修改代码，请改正文来源（本书的唯一正文来源是",
        "  不随仓库分发的 LaTeX 工程，经转换脚本生成 `docs/`）。",
        "",
        "- **机器可读索引**：[index.json](index.json)。",
        "",
        "## 章节索引",
        "",
        "| 篇 | 章 | Notebook | 代码单元 | Markdown 单元 | 语法告警 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for part_title, ch_title, rel, cc, mc, bad in rows:
        lines.append("| %s | %s | [%s](%s) | %d | %d | %d |" % (part_title, ch_title, rel, rel, cc, mc, bad))
    lines.append("")
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines).replace("`", chr(96)))
    print(json.dumps(index["totals"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
