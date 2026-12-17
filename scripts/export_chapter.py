#!/usr/bin/env python3
"""Export one chapter (or all chapters) of D2L Extended as a standalone ZIP.

The archive keeps the repository-relative layout (docs/... plus assets/...),
so image and asset links inside the Markdown keep working after extraction.
Links to *other* chapters stay unchanged; they only resolve when the full
repository is present.

Usage (from the repository root):
  python3 scripts/export_chapter.py --chapter 11
  python3 scripts/export_chapter.py --chapter 11 --chapter 35
  python3 scripts/export_chapter.py --all
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "docs")

PART_RE = re.compile(r"^##\s+(第\s*\d+\s*篇.*)$")
CHAPTER_RE = re.compile(r"^###\s+(第\s*\d+\s*章.*)$")
ITEM_RE = re.compile(r"^\s*-\s+\[([^\]]+)\]\(([^)#\s]+)(?:#[^)]*)?\)\s*$")

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_SRC_RE = re.compile(r"(?:src|href)=\"([^\"]+)\"")
SRC_ATTR_RE = re.compile(r"<(?:img|source|video|audio)[^>]*?\ssrc=\"([^\"]+)\"")

README_TMPL = """《动手学深度学习：拓展与前沿》第 {num} 章单章包
标题：{title}
来源：https://github.com/SIITW/d2l-extended （在线阅读：https://siitw.github.io/d2l-extended/）

本压缩包内容：
  docs/    本章的 Markdown（章首页、各节、数学专题、习题、本章参考文献等）
  assets/  本章 Markdown 引用的图片与 SVG 等资源

路径约定：ZIP 保持仓库根相对路径，docs/ 下的 Markdown 通过 ../../../assets/...
引用图片；解压后请保持 docs/ 与 assets/ 的相对位置不变。
注意：指向其他章节的链接原样保留；如果只解压了单章，这些跨章链接无法打开。
需要全量离线阅读时请整仓克隆：
  git clone --depth 1 https://github.com/SIITW/d2l-extended.git

生成时间：{stamp}
许可：CC BY-SA 4.0（详见仓库 LICENSE 与 NOTICE.md）
本文件由 scripts/export_chapter.py 自动生成；正文为机器抽取的 Markdown，
未经逐章人工校对，发现错误请按站点「社区勘误」页提交 Issue。
"""


def parse_chapters():
    chapters = {}
    cur = None
    part = None
    with open(os.path.join(DOCS, "contents.md"), encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            m = PART_RE.match(line)
            if m:
                part = m.group(1).strip()
                continue
            m = CHAPTER_RE.match(line)
            if m:
                title = m.group(1).strip()
                mm = re.search(r"第\s*(\d+)\s*章", title)
                num = int(mm.group(1))
                cur = {"num": num, "title": title, "part": part, "items": []}
                chapters[num] = cur
                continue
            m = ITEM_RE.match(line)
            if m and cur is not None:
                cur["items"].append(m.group(2).strip())
    out = {}
    for num, ch in chapters.items():
        files = []
        if ch["items"]:
            cdir = os.path.dirname(ch["items"][0])
            readme = cdir + "/README.md"
            if os.path.isfile(os.path.join(DOCS, readme)):
                files.append(readme)
        for item in ch["items"]:
            if item not in files:
                files.append(item)
        # also include README.md if chapter has no items parsed
        if not files:
            for dp, dn, fn in os.walk(DOCS):
                if os.path.basename(dp) == "chapter%02d" % num:
                    rel = os.path.relpath(os.path.join(dp, "README.md"), DOCS).replace(os.sep, "/")
                    if os.path.isfile(os.path.join(DOCS, rel)):
                        files.append(rel)
        out[num] = {"num": num, "title": ch["title"], "part": ch["part"], "files": files}
    return out


def referenced_assets(md_rel):
    """Return repository-relative asset paths referenced by a docs markdown file."""
    full = os.path.join(DOCS, md_rel)
    if not os.path.isfile(full):
        return [], []
    text = open(full, encoding="utf-8").read()
    base = os.path.dirname(md_rel)
    found, missing = set(), []
    targets = []
    for m in LINK_RE.finditer(text):
        targets.append(m.group(1))
    for m in SRC_ATTR_RE.finditer(text):
        targets.append(m.group(1))
    for t in targets:
        if not t or t.startswith(("http://", "https://", "mailto:", "data:", "#", "/")):
            continue
        path = t.split("#", 1)[0]
        if not path:
            continue
        resolved = os.path.normpath(os.path.join(base, path)).replace(os.sep, "/")
        if resolved.startswith("../"):
            # points outside docs/ (e.g. ../../assets/... from docs/...); keep as repo path
            repo_rel = resolved
            # docs/foo.md -> base is docs; ../../../assets from docs/a/b resolves to ../assets
        else:
            repo_rel = "docs/" + resolved
        # resolve against repository root: paths from docs/... normally start with ../
        # compute actual repo-relative path from the docs file location:
        abs_path = os.path.normpath(os.path.join(REPO, "docs", resolved))
        if not abs_path.startswith(REPO + os.sep):
            continue
        repo_path = os.path.relpath(abs_path, REPO).replace(os.sep, "/")
        if not repo_path.startswith("assets/"):
            continue
        if os.path.isfile(abs_path):
            found.add(repo_path)
        else:
            missing.append((md_rel, t))
    return sorted(found), missing


def build_zip(num, chapters, out_dir):
    ch = chapters[num]
    if not ch["files"]:
        raise SystemExit("chapter %d has no files in docs/contents.md" % num)
    out_name = "d2l-extended-chapter%02d.zip" % num
    out_path = os.path.join(out_dir, out_name)
    assets = set()
    missing = []
    docs_written = 0
    for rel in ch["files"]:
        full = os.path.join(DOCS, rel)
        if not os.path.isfile(full):
            missing.append((rel, rel))
            continue
        docs_written += 1
        a, miss = referenced_assets(rel)
        assets.update(a)
        missing.extend(miss)

    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    readme = README_TMPL.format(num=num, title=ch["title"], stamp=stamp)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("README.txt", readme)
        for rel in ch["files"]:
            full = os.path.join(DOCS, rel)
            if os.path.isfile(full):
                zf.write(full, arcname="docs/" + rel)
        for rel in sorted(assets):
            full = os.path.join(REPO, rel)
            if os.path.isfile(full):
                zf.write(full, arcname=rel)
    return {
        "chapter": num, "title": ch["title"], "zip": out_path,
        "md_files": docs_written, "assets": len(assets), "missing": missing,
        "bytes": os.path.getsize(out_path),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export D2L Extended chapters as ZIP archives")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--chapter", type=int, action="append", help="章号 1–87（可重复指定）")
    g.add_argument("--all", action="store_true", help="导出全部 87 章")
    ap.add_argument("--out", default=None, help="输出目录（默认 dist/chapters）")
    args = ap.parse_args(argv)

    chapters = parse_chapters()
    if args.all:
        nums = sorted(chapters)
    else:
        nums = args.chapter
        for n in nums:
            if n not in chapters:
                raise SystemExit("unknown chapter %d (expected 1–87)" % n)
    out_dir = args.out or os.path.join(REPO, "dist", "chapters")
    os.makedirs(out_dir, exist_ok=True)
    total_bytes = 0
    total_missing = 0
    for n in nums:
        r = build_zip(n, chapters, out_dir)
        total_bytes += r["bytes"]
        total_missing += len(r["missing"])
        shown = os.path.relpath(r["zip"], os.getcwd())
        if shown.startswith(".."):
            shown = os.path.abspath(r["zip"])
        print("chapter %2d: %2d md, %3d assets, %6.1f KB -> %s%s" % (
            r["chapter"], r["md_files"], r["assets"], r["bytes"] / 1024.0,
            shown,
            "  (missing refs: %d)" % len(r["missing"]) if r["missing"] else ""))
        for a, b in r["missing"][:5]:
            print("    missing: %s -> %s" % (a, b))
    print("done: %d chapter(s), %.1f MB total, %d missing reference(s)" % (
        len(nums), total_bytes / (1024.0 * 1024.0), total_missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
