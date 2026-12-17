#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Convert the D2L-extended LaTeX tree into GitHub-flavoured Markdown.

The LaTeX tree stays the single source of truth; this script only reads it.

    python3 scripts/convert_latex_to_md.py --latex-root latex --repo-root .

Stages (every stage is re-runnable on its own):

  1. expand   resolve \input / \DeepInsert into one linear stream per chapter
  2. number   simulate the LaTeX counters (chapter/section/figure/table/...)
  3. tikz     draw every tikzpicture into a standalone SVG
  4. assets   convert every \includegraphics target into WebP
  5. render   write the Markdown files, the table of contents and the report
"""

import argparse
import collections
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from d2lmd.texlib import find_env_end
from d2lmd.expand import Expander
from d2lmd.number import ChapterParser
from d2lmd.convert import Renderer, anchor_id, relurl
from d2lmd import bib as bibmod
from d2lmd.site import Site
from d2lmd.assets import AssetManager
from d2lmd.tikz import TikzRenderer, tikz_hash
from d2lmd.emphasis import fix_cjk_emphasis
from d2lmd.githubmd import fix_markdown

PART_SLUGS = {
    1: "foundations",
    2: "vision",
    3: "sequences-attention",
    4: "training-performance",
    5: "optimization-math",
    6: "probability-statistics",
    7: "structured-inference",
    8: "reinforcement-control",
    9: "language-models",
    10: "hardware-parallel",
    11: "preference-verification",
    12: "compression-inference",
    13: "agents-reasoning",
    14: "representation-transfer",
    15: "graph-recommendation",
    16: "dynamics-generation",
    17: "multimodal",
    18: "interpretability-failure",
    19: "world-models-embodied",
    20: "science",
    21: "privacy-fairness",
}

STATE = {}


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def read_braced(s, i):
    """s[i] is '{'; return (content, index just after the closing brace)."""
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


def read_tsv(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            rows.append(dict(zip(header, line.split("\t"))))
    return rows


def part_dir(part_no):
    return "part%02d-%s" % (part_no, PART_SLUGS.get(part_no, "part%02d" % part_no))


# ----------------------------------------------------------------------
# metadata
# ----------------------------------------------------------------------
def load_parts(latex_root):
    parts = {}
    for i in range(1, 22):
        p = os.path.join(latex_root, "course", "part%02d.tex" % i)
        if not os.path.isfile(p):
            continue
        txt = open(p, encoding="utf-8", errors="replace").read()
        info = {"no": i, "title": "", "desc": "", "chapters": []}
        pos = 0
        while True:
            k = txt.find("\\CoursePart", pos)
            if k < 0:
                break
            j = k + len("\\CoursePart")
            while j < len(txt) and txt[j] != "{":
                j += 1
            no, j = read_braced(txt, j)
            title, j = read_braced(txt, j)
            desc, j = read_braced(txt, j)
            info["no"] = int(no.strip())
            info["title"] = title.strip()
            info["desc"] = desc.strip()
            pos = j
        pos = 0
        while True:
            k = txt.find("\\CourseUnit", pos)
            if k < 0:
                break
            j = k + len("\\CourseUnit")
            while j < len(txt) and txt[j] != "{":
                j += 1
            no, j = read_braced(txt, j)
            title, j = read_braced(txt, j)
            question, j = read_braced(txt, j)
            route, j = read_braced(txt, j)
            info["chapters"].append({
                "ch": int(no.strip()),
                "title": title.strip(),
                "question": question.strip(),
                "route": route.strip(),
            })
            pos = j
        parts[info["no"]] = info
    return parts


def load_course_order(latex_root):
    r"""Map book chapter number -> source chapter number.

    `course/partXX.tex` lists `\CourseUnit{<source>}` (the chapter number in
    the original LaTeX source tree), while `course/order/chBB.tex` opens with
    `\CourseStart{<book>}{<source>}` and selects which source chapter becomes
    book chapter BB. Part membership must be resolved through the order files:
    using the first `\CourseUnit` argument as the book chapter number puts
    chapters into the wrong parts.
    """
    order_dir = os.path.join(latex_root, "course", "order")
    mapping = {}
    if not os.path.isdir(order_dir):
        return mapping
    for name in sorted(os.listdir(order_dir)):
        if not (name.startswith("ch") and name.endswith(".tex")):
            continue
        path = os.path.join(order_dir, name)
        with open(path, encoding="utf-8", errors="replace") as fh:
            head = fh.read(4096)
        m = re.search(r"\\CourseStart\{(\d+)\}\{(\d+)\}", head)
        if m:
            mapping[int(m.group(1))] = int(m.group(2))
    return mapping


def load_chapter_meta(latex_root):
    meta = {}
    for row in read_tsv(os.path.join(latex_root, "course", "metadata", "chapters.tsv")):
        try:
            ch = int(row.get("课程章号", ""))
        except ValueError:
            continue
        meta[ch] = {
            "title": row.get("章题", "").strip(),
            "part": row.get("篇", "").strip(),
            "source": row.get("原章来源", "").strip(),
        }
    return meta


def load_deep_names(latex_root):
    names = {}
    p = os.path.join(latex_root, "course", "keys.tex")
    if not os.path.isfile(p):
        return names
    txt = open(p, encoding="utf-8", errors="replace").read()
    for m in re.finditer(r"\\csdef\{DeepName@([^}]*)\}\{([^}]*)\}", txt):
        names[m.group(1).strip()] = m.group(2).strip()
    return names


# ----------------------------------------------------------------------
# stage 1 + 2: expand and number every chapter
# ----------------------------------------------------------------------
def parse_all(latex_root, chapters):
    data = {}
    for ch in chapters:
        order = "course/order/ch%02d.tex" % ch
        exp = Expander(latex_root, ch)
        text = exp.expand_file(order)
        parser = ChapterParser(ch, text, theorems=exp.theorems)
        parser.parse()
        data[ch] = {
            "units": parser.units,
            "specs": parser.specs,
            "labels": parser.labels,
            "tikz_defs": list(exp.tikz_defs),
            "missing_inputs": list(exp.missing),
        }
    return data


def _tikz_in(s):
    out = []
    i = 0
    while True:
        k = s.find("\\begin{tikzpicture}", i)
        if k < 0:
            break
        if k > 0 and s[k - 1] == "\\":
            i = k + 1
            continue
        _body, endp = find_env_end(s, k + len("\\begin{tikzpicture}"), "tikzpicture")
        out.append((tikz_hash(s[k:endp]), s[k:endp]))
        i = endp
    return out


def collect_tikz(chapter_data):
    """Every tikzpicture of one chapter: unit bodies plus float bodies."""
    out = []
    for u in chapter_data["units"]:
        out.extend(_tikz_in(u.get("content", "")))
    for _sid, spec in chapter_data["specs"].items():
        out.extend(_tikz_in(spec.get("content") or ""))
    return out


IMG_RE = re.compile(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}")


def collect_images(chapter_data):
    r"""Every \includegraphics target of one chapter: unit bodies plus float bodies."""
    out = []
    for u in chapter_data["units"]:
        for m in IMG_RE.finditer(u.get("content", "")):
            out.append(m.group(1).strip())
    for _sid, spec in chapter_data["specs"].items():
        for m in IMG_RE.finditer(spec.get("content") or ""):
            out.append(m.group(1).strip())
    return out


CITE_RE = re.compile(r"\\(?:parencite|textcite|cite|autocite|citep|citet|Citep|Citet|Bcite)\s*(?:\[[^\]]*\])*\s*\{([^{}]*)\}")


def collect_cites(units):
    keys = []
    for u in units:
        for m in CITE_RE.finditer(u.get("content", "")):
            for k in m.group(1).split(","):
                k = k.strip()
                if k:
                    keys.append(k)
    return keys


# ----------------------------------------------------------------------
# stage 5: rendering
# ----------------------------------------------------------------------
_TITLE_CACHE = {}


def title_md(raw, rel="docs/index.md"):
    """Render a unit title that may still carry LaTeX (math, \\texorpdfstring)."""
    raw = (raw or "").strip()
    if not raw or ("\\" not in raw and "$" not in raw):
        return raw
    key = (raw, rel)
    if key in _TITLE_CACHE:
        return _TITLE_CACHE[key]
    renderer = Renderer(STATE["site"])
    ctx = {"file": rel, "chapter": {"ch": 0, "specs": {}}, "tokens": []}
    md = renderer.inline_md(raw, ctx).replace("\n", " ").strip()
    _TITLE_CACHE[key] = md
    return md


def unit_heading(u):
    num = (u.get("num") or "").strip()
    title = title_md((u.get("title") or "").strip(), u.get("file") or "docs/index.md")
    if num and title:
        return "%s\u3000%s" % (num, title)
    return num or title


def unit_link_text(u):
    kind = u.get("kind")
    rel = u.get("file") or "docs/contents.md"
    if kind == "extrefs":
        return title_md(u.get("title") or "拓展阅读文献", rel)
    return "%s\u3000%s" % (u.get("num"), title_md(u.get("title"), rel))


def render_unit(renderer, u, ctx):
    body = renderer.render_fragment(u.get("content", ""), ctx)
    if u.get("kind") == "answers":
        body = ("<details>\n<summary>展开查看习题解答</summary>\n\n" + body + "\n\n</details>")
    return body


def write_file(repo_root, rel_path, text, md_stats=None):
    if rel_path.endswith(".md") and not rel_path.startswith("scripts/"):
        text = fix_cjk_emphasis(text)
        st = collections.Counter()
        text = fix_markdown(text, st)
        if md_stats is not None:
            md_stats.update(st)
    dest = os.path.join(repo_root, rel_path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def chapter_toc(ch):
    data = STATE["data"][ch]
    lines = ["", "## 本章目录", ""]
    for u in data["units"]:
        if u.get("kind") == "front":
            continue
        href = relurl(u["file"], data["readme"])
        lines.append("- [%s](%s)" % (unit_link_text(u), href))
    lines.append("")
    return "\n".join(lines)


def chapter_nav(ch):
    data = STATE["data"][ch]
    order = STATE["chapter_order"]
    idx = order.index(ch)
    links = []
    if idx > 0:
        prev = order[idx - 1]
        links.append("[上一章：第 %d 章 %s](%s)" % (
            prev, STATE["chmeta"][prev]["title"], relurl(STATE["data"][prev]["readme"], data["readme"])))
    if idx + 1 < len(order):
        nxt = order[idx + 1]
        links.append("[下一章：第 %d 章 %s](%s)" % (
            nxt, STATE["chmeta"][nxt]["title"], relurl(STATE["data"][nxt]["readme"], data["readme"])))
    links.append("[返回目录](../../contents.md)")
    links.append("[文档首页](../../index.md)")
    return "\n---\n\n" + " · ".join(links) + "\n"


def render_chapter(ch):
    """Render every unit of one chapter; returns (warnings, detail, counts)."""
    site = STATE["site"]
    data = STATE["data"][ch]
    base_w = dict(site.warnings)
    base_d = dict((k, len(v)) for k, v in site.warning_detail.items())
    base_p = dict(site.unresolved_prefix)
    renderer = Renderer(site)
    counts = collections.Counter()
    md_stats = collections.Counter()
    for u in data["units"]:
        ctx = {"file": u["file"], "chapter": {"ch": ch, "specs": data["specs"]}, "tokens": []}
        try:
            body = render_unit(renderer, u, ctx)
        except Exception as exc:
            site.warn("render-error", "ch%02d %s: %r" % (ch, u.get("kind"), exc))
            body = "> 此段落在转换时出错，请核对 LaTeX 源文件。"
        kind = u.get("kind")
        if kind == "front":
            text = "# 第 %d 章　%s\n\n" % (ch, STATE["chmeta"][ch]["title"])
            text += body + "\n"
            text += chapter_toc(ch)
            text += chapter_nav(ch)
        else:
            text = "# " + unit_heading(u) + "\n\n" + body + "\n" + chapter_nav(ch)
        text = write_file(STATE["repo_root"], u["file"], text, md_stats)
        counts["units"] += 1
        counts[kind] += 1
        counts["bytes"] += len(text.encode("utf-8"))
    for k, v in md_stats.items():
        counts["md_" + k] = counts.get("md_" + k, 0) + v
    w = {}
    for k, v in site.warnings.items():
        dv = v - base_w.get(k, 0)
        if dv:
            w[k] = dv
    d = {}
    for k, v in site.warning_detail.items():
        n0 = base_d.get(k, 0)
        if len(v) > n0:
            d[k] = list(v[n0:])
    p = {}
    for k, v in site.unresolved_prefix.items():
        pv = v - base_p.get(k, 0)
        if pv:
            p[k] = pv
    return w, d, dict(counts), p


# ----------------------------------------------------------------------
# table of contents / index / references
# ----------------------------------------------------------------------
def build_contents(parts, chmeta, data):
    out = ["# 目录", ""]
    out.append("本书共 **21 篇 / 87 章 / 807 节**（正文节 682 + 数学专题节 125）。"
               "每章的章首页列出本章的全部一级单元，点击即可进入对应的 Markdown 文件。")
    out.append("")
    out.append("[文档首页](index.md) · [参考文献](references.md)")
    out.append("")
    for pno in sorted(parts):
        p = parts[pno]
        out.append("## 第 %d 篇　%s" % (pno, p["title"]))
        out.append("")
        if p["desc"]:
            out.append("> %s" % p["desc"])
            out.append("")
        for c in p["chapters"]:
            ch = c["ch"]
            if ch not in data:
                continue
            out.append("### 第 %d 章　%s" % (ch, chmeta[ch]["title"]))
            out.append("")
            for u in data[ch]["units"]:
                if u.get("kind") == "front":
                    continue
                href = relurl(u["file"], "docs/contents.md")
                out.append("- [%s](%s)" % (unit_link_text(u), href))
            out.append("")
    return "\n".join(out) + "\n"


def build_index(chmeta, data, chapter_order):
    out = []
    out.append("# 《动手学深度学习：拓展与前沿》文档入口")
    out.append("")
    out.append("> **非官方中文增订版**（Dive into Deep Learning: Extended Edition）· v1.0.0")
    out.append("")
    out.append("![《动手学深度学习：拓展与前沿》横向封面 Banner](../assets/banner/banner.png)")
    out.append("")
    out.append("本目录（`docs/`）是全书 **87 章** 的 GitHub 在线阅读版。"
               "每章拆为一个章首页（`README.md`）与若干单元文件，"
               "公式使用 MathJax，TikZ 架构图为 SVG 矢量图，原书插图为 WebP，"
               "交叉引用与参考文献均可点击，习题解答收进可折叠区块。")
    out.append("")
    out.append("## 文档导航")
    out.append("")
    out.append("- [完整目录（21 篇 / 87 章 / 807 节）](contents.md) — 按阅读顺序列出全部篇、章与单元。")
    out.append("- [参考文献](references.md) — 全书引用的文献条目，可点击定位。")
    out.append("- [项目首页](../README.md) — 关于本书、本书特色、内容规模、发布物、署名与许可。")
    out.append("")
    out.append("## 章节目录")
    out.append("")
    out.append("| 章 | 标题 | 单元 |")
    out.append("|---:|---|---|")
    for ch in chapter_order:
        units = "、".join(str(u.get("num") or "") for u in data[ch]["units"]
                          if u.get("kind") in ("section", "ext", "extsub"))
        out.append("| %d | [%s](%s) | %s |" % (
            ch, chmeta[ch]["title"], relurl(data[ch]["readme"], "docs/index.md"), units))
    out.append("")
    out.append("## 文档建设进度")
    out.append("")
    out.append("| 阶段 | 内容 | 状态 |")
    out.append("|---|---|---|")
    out.append("| 第一阶段 | LaTeX 工程入库、README、封面 Banner、完整目录、版权署名、Releases 准备 | 已完成 |")
    out.append("| 第二阶段 | 87 章正文转为 GitHub Markdown（保留公式、图片、交叉引用） | 已完成 |")
    out.append("| 第三阶段 | MkDocs Material + GitHub Pages 在线阅读网站 | 已完成 |")
    out.append("| 第四阶段 | 87 章 Notebook、导读资源与章节独立下载 | 已完成（Notebook 未执行） |")
    out.append("")
    out.append("## 目录规范")
    out.append("")
    out.append("`@text")
    out.append("docs/")
    out.append("├── index.md                # 本文件")
    out.append("├── contents.md             # 完整目录（链接到每个单元）")
    out.append("├── references.md           # 参考文献")
    out.append("└── part01-foundations/ ... # 21 篇；每章一个目录")
    out.append("    └── chapterNN/           # README.md 章首页 + 逐单元 Markdown")
    out.append("`@")
    out.append("")
    out.append("> 约定：`docs/` 下的 Markdown 由 `scripts/convert_latex_to_md.py` 自 LaTeX 源生成，不要手工编辑；本仓库发布 Markdown 教材与转换脚本，不随仓库分发 LaTeX 源码。")
    out.append("")
    out.append("## 版权与署名")
    out.append("")
    out.append("本书改编自 smolix/d2l-neu 与《动手学深度学习》第二版，教材许可为 CC BY-SA 4.0。"
               "完整署名表见 [README.md](../README.md#署名与许可)，"
               "修改说明与第三方材料待核查事项见 [NOTICE.md](../NOTICE.md)。")
    out.append("")
    return "\n".join(out)


def build_references(site):
    out = ["# 参考文献", ""]
    out.append("本文件汇总全书 LaTeX 源码中引用的全部文献条目。正文中的引用标记会链接到本页对应条目。")
    out.append("")
    out.append("[返回目录](contents.md) · [文档首页](index.md)")
    out.append("")
    keys = sorted(site.bib.keys())
    out.append("共 %d 条。" % len(keys))
    out.append("")
    for k in keys:
        entry = site.bib[k]
        out.append('<a id="bib-%s"></a>' % anchor_id(k))
        out.append("")
        out.append("- %s" % bibmod.format_reference(entry))
        out.append("")
    return "\n".join(out)


# ----------------------------------------------------------------------
# parallel workers
# ----------------------------------------------------------------------
def render_tikz_chapter(task):
    ch, items, extra = task
    tr = STATE["tikz_renderer"]
    res, failed = tr.render_chapter(ch, items, extra=extra)
    return ch, res, failed


def convert_asset_chunk(arg):
    names, latex_root, repo_root, use_cache = arg
    am = AssetManager(latex_root, repo_root)
    am.use_cache = use_cache
    am.publish(names)
    return am.by_name, am.by_source, am.missing, am.failed


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="LaTeX -> GitHub Markdown converter")
    ap.add_argument("--latex-root", default="latex")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--skip-tikz", action="store_true")
    ap.add_argument("--skip-assets", action="store_true")
    ap.add_argument("--no-cache", action="store_true",
                    help="re-render every TikZ picture and re-convert every image")
    ap.add_argument("--chapters", default="")
    args = ap.parse_args()

    repo_root = os.path.abspath(args.repo_root)
    latex_root = os.path.abspath(os.path.join(repo_root, args.latex_root))
    work_dir = os.path.abspath(args.work_dir or os.path.join(repo_root, ".d2lmd-work"))
    os.makedirs(work_dir, exist_ok=True)

    if args.chapters:
        chapters = [int(x) for x in args.chapters.split(",") if x.strip()]
    else:
        chapters = list(range(1, 88))

    t0 = time.time()
    parts = load_parts(latex_root)
    chmeta = load_chapter_meta(latex_root)
    print("[1/5] metadata loaded (%.1fs)" % (time.time() - t0))

    t0 = time.time()
    data = parse_all(latex_root, chapters)
    print("[2/5] parsed %d chapters in %.1fs" % (len(chapters), time.time() - t0))

    site = Site(latex_root, repo_root)
    site.bib = bibmod.load_bibs(latex_root)
    site.deep_names = load_deep_names(latex_root)

    chdir = {}
    # parts[].chapters[].ch is the *source* chapter number from \CourseUnit;
    # map source -> part, then resolve book chapter -> source via order/chBB.tex.
    src2part = {}
    for p in parts.values():
        for c in p["chapters"]:
            src2part[c["ch"]] = p["no"]
    book2src = load_course_order(latex_root)
    for ch in chapters:
        pno = None
        src = book2src.get(ch)
        if src is not None:
            pno = src2part.get(src)
        if pno is None:
            for cand, info in parts.items():
                if chmeta.get(ch, {}).get("part") == info["title"]:
                    pno = cand
                    break
        if pno is None:
            pno = 1
        chdir[ch] = part_dir(pno)
        base = "docs/%s/chapter%02d" % (chdir[ch], ch)
        idx = 0
        for u in data[ch]["units"]:
            if u["kind"] == "front":
                u["file"] = base + "/README.md"
            else:
                idx += 1
                u["file"] = "%s/%02d-%02d.md" % (base, ch, idx)
        data[ch]["readme"] = base + "/README.md"

    for ch in chapters:
        plabels = data[ch]["labels"]
        for u in data[ch]["units"]:
            for key in u.get("labels", []):
                info = plabels.get(key, {})
                site.labels[key] = {"num": info.get("num"), "kind": info.get("kind"), "file": u["file"]}
        for key, info in plabels.items():
            if key in site.labels:
                continue
            ui = info.get("unit") or 0
            units = data[ch]["units"]
            u = units[ui] if 0 <= ui < len(units) else None
            site.labels[key] = {"num": info.get("num"), "kind": info.get("kind"),
                                "file": u["file"] if u else None}

    chapter_order = []
    for pno in sorted(parts):
        for c in parts[pno]["chapters"]:
            if c["ch"] in data and c["ch"] not in chapter_order:
                chapter_order.append(c["ch"])
    for ch in chapters:
        if ch not in chapter_order:
            chapter_order.append(ch)

    t0 = time.time()
    tikz_all = {}
    for ch in chapters:
        seen = set()
        uniq = []
        for h, code in collect_tikz(data[ch]):
            if h in seen:
                continue
            seen.add(h)
            uniq.append((h, code))
        tikz_all[ch] = uniq
    total_tikz = sum(len(v) for v in tikz_all.values())
    if args.skip_tikz:
        print("[3/5] TikZ rendering skipped (%d pictures)" % total_tikz)
    else:
        tr = TikzRenderer(latex_root, repo_root, os.path.join(work_dir, "tikz"))
        tr.use_cache = not args.no_cache
        tasks = []
        for ch in chapters:
            uniq = tikz_all[ch]
            if not uniq:
                continue
            tasks.append((ch, uniq, "\n".join(data[ch]["tikz_defs"])))
        tikz_failed = {}
        if args.jobs > 1 and len(tasks) > 1:
            import multiprocessing as mp
            ctxmp = mp.get_context("fork")
            STATE["tikz_renderer"] = tr
            with ctxmp.Pool(processes=min(args.jobs, len(tasks))) as pool:
                for _ch, res, failed in pool.imap_unordered(render_tikz_chapter, tasks):
                    site.tikz.update(res)
                    tikz_failed.update(failed)
        else:
            for ch, uniq, extra in tasks:
                res, failed = tr.render_chapter(ch, uniq, extra=extra)
                site.tikz.update(res)
                tikz_failed.update(failed)
        for h in tikz_failed:
            site.tikz_failed.add(h)
        if tikz_failed:
            site.warnings["tikz-failed"] += len(tikz_failed)
            site.warning_detail["tikz-failed"].extend(sorted(tikz_failed)[:80])
        print("[3/5] rendered %d/%d TikZ pictures (%.1fs)" % (
            len(site.tikz), total_tikz, time.time() - t0))

    t0 = time.time()
    am = AssetManager(latex_root, repo_root)
    am.use_cache = not args.no_cache
    site.asset_manager = am
    if args.skip_assets:
        print("[4/5] asset conversion skipped")
    else:
        names = sorted(set([n for ch in chapters for n in collect_images(data[ch])]))
        if args.jobs > 1 and len(names) > 4:
            import multiprocessing as mp
            ctxmp = mp.get_context("fork")
            nchunk = min(args.jobs * 4, max(1, len(names) // 8 + 1))
            size = (len(names) + nchunk - 1) // nchunk
            chunks = [names[i:i + size] for i in range(0, len(names), size)]
            with ctxmp.Pool(processes=min(args.jobs, len(chunks))) as pool:
                for by_name, by_src, missing, failed in pool.imap_unordered(
                        convert_asset_chunk,
                        [(c, latex_root, repo_root, not args.no_cache) for c in chunks]):
                    am.by_name.update(by_name)
                    am.by_source.update(by_src)
                    am.missing.extend(missing)
                    am.failed.extend(failed)
        else:
            am.publish(names)
        n = len(am.by_source)
        site.assets = am.by_name
        if am.missing:
            site.warnings["image-missing"] += len(am.missing)
            site.warning_detail["image-missing"].extend(sorted(set(am.missing))[:80])
        if am.failed:
            site.warnings["image-failed"] += len(am.failed)
            site.warning_detail["image-failed"].extend(
                ["%s: %s" % (os.path.basename(s), e) for s, e in am.failed[:80]])
        print("[4/5] converted %d images (%d missing, %.1fs)" % (n, len(am.missing), time.time() - t0))

    t0 = time.time()
    STATE["site"] = site
    STATE["data"] = data
    STATE["chmeta"] = chmeta
    STATE["chdir"] = chdir
    STATE["repo_root"] = repo_root
    STATE["chapter_order"] = chapter_order

    warn = collections.Counter()
    detail = collections.defaultdict(list)
    counts = collections.Counter()
    pref = collections.Counter()
    todo = list(chapters)
    if args.jobs > 1 and len(todo) > 1:
        import multiprocessing as mp
        ctxmp = mp.get_context("fork")
        with ctxmp.Pool(processes=min(args.jobs, len(todo))) as pool:
            for w, d, c, p in pool.imap_unordered(render_chapter, todo):
                warn.update(w)
                for k, v in d.items():
                    detail[k].extend(v)
                counts.update(c)
                pref.update(p)
    else:
        for ch in todo:
            w, d, c, p = render_chapter(ch)
            warn.update(w)
            for k, v in d.items():
                detail[k].extend(v)
            counts.update(c)
            pref.update(p)
    for k, v in site.warnings.items():
        warn[k] += v
    for k, v in site.warning_detail.items():
        detail[k].extend(v)
    print("[5/5] rendered %d unit files (%.1fs)" % (counts["units"], time.time() - t0))

    md_stats = collections.Counter()
    write_file(repo_root, "docs/contents.md", build_contents(parts, chmeta, data), md_stats)
    write_file(repo_root, "docs/index.md", build_index(chmeta, data, chapter_order), md_stats)
    write_file(repo_root, "docs/references.md", build_references(site), md_stats)
    for k, v in md_stats.items():
        counts["md_" + k] = counts.get("md_" + k, 0) + v

    report = build_report(site, data, parts, chmeta, counts, warn, detail,
                          len(site.tikz), total_tikz, am if not args.skip_assets else None, pref)
    write_file(repo_root, "scripts/CONVERSION_REPORT.md", report)

    print("\n=== warnings ===")
    for k, v in sorted(warn.items()):
        print("%-22s %d" % (k, v))
    print("\nwritten to %s" % repo_root)


def build_report(site, data, parts, chmeta, counts, warn, detail,
                 n_tikz, n_tikz_total, am, pref=None):
    out = ["# 第二阶段转换报告", ""]
    out.append("本文件由 `scripts/convert_latex_to_md.py` 自动生成，记录本次 LaTeX → Markdown 转换的规模与所有未转换 / 降级项。")
    out.append("")
    out.append("## 规模")
    out.append("")
    out.append("| 项目 | 数量 |")
    out.append("|---|---:|")
    out.append("| 篇 | %d |" % len(parts))
    out.append("| 章 | %d |" % len(data))
    out.append("| 单元（Markdown 文件） | %d |" % counts["units"])
    out.append("| 章首页 README | %d |" % counts["front"])
    out.append("| 正文节 | %d |" % counts["section"])
    out.append("| 数学专题 / 专题节 | %d / %d |" % (counts["ext"], counts["extsub"]))
    out.append("| 习题 / 习题解答 | %d / %d |" % (counts["exercises"], counts["answers"]))
    out.append("| 参考文献单元 | %d |" % counts["refs"])
    out.append("| 专题文献单元 | %d |" % counts["deepsources"])
    out.append("| TikZ 图 | %d / %d |" % (n_tikz, n_tikz_total))
    if am is not None:
        out.append("| 原书插图（WebP） | %d |" % len(am.by_source))
    out.append("| Markdown 总字节 | %s |" % format(counts["bytes"], ","))
    out.append("")
    out.append("## 未转换 / 降级清单")
    out.append("")
    if not warn:
        out.append("无。")
    else:
        out.append("| 类型 | 数量 | 说明 |")
        out.append("|---|---:|---|")
        notes = {
            "unresolved-ref": "交叉引用的 label 在解析结果中找不到，已降级为纯文本。",
            "sourcepage-dropped": "原书物理页 / 印刷页页码标记（LaTeX 源中的页码命令）在 Markdown 版无对应页码，已丢弃。",
            "missing-bib": "引用的文献 key 在 .bib 文件中不存在。",
            "missing-image": "\\includegraphics 指向的图片在 LaTeX 树中不存在。",
            "missing-code-file": "代码段落引用的文件不存在。",
            "tikz-unrendered": "TikZ 图未能渲染成 SVG，正文中改为纯文字占位说明。",
            "tikz-failed": "TikZ 渲染失败的图数。",
            "image-missing": "图片文件未找到。",
            "image-failed": "图片转换失败。",
            "pageref-dropped": "\\pageref 为页码引用，Markdown 中无意义，已丢弃。",
            "render-error": "单元转换报错。",
            "empty-table": "表格转换后为空。",
        }
        for k, v in sorted(warn.items()):
            out.append("| %s | %d | %s |" % (k, v, notes.get(k, "")))
    out.append("")
    pref = pref or collections.Counter()
    if pref:
        pre_notes = {
            "sec:code:": "指向前言「代码」一节（`sec:code`）；该节不属于 87 章正文，链接文字（「代码」「代码节」等）保留为纯文本。",
            "version:": "指向版本记录（`studies/versions.tex`）的条目；不在 87 章正文范围内。",
            "route:": "篇标题锚点（21 篇的篇首页），Markdown 目录未使用该锚点。",
            "bx:": "教材（`textbook/guide.tex`）纹带例题的标签，未纳入 87 章正文。",
            "bibsource:": "文献来源标签（`bibsource:` 前缀），不在 87 章正文内。",
            "ch:": "前言中的章标签（`ch:notation`、`ch:installation` 等），不在 87 章正文内。",
        }
        out.append("### unresolved-ref 按类别分布")
        out.append("")
        out.append("| 前缀 | 次数 | 说明 |")
        out.append("|---|---:|---|")
        for k, v in pref.most_common(12):
            out.append("| `%s` | %d | %s |" % (k, v, pre_notes.get(k, "其他未解析标签（已降级为纯文本）。")))
        out.append("")
    for k in sorted(detail):
        if not detail[k]:
            continue
        out.append("### %s" % k)
        out.append("")
        seen = set()
        for item in detail[k]:
            if not item or item in seen:
                continue
            seen.add(item)
            if len(seen) > 40:
                break
            out.append("- `%s`" % item)
        out.append("")
    md_notes = [
        ("merged", "被图/表浮动体截断的句子重新拼接（直接续写）"),
        ("display_moved", "跨显示公式的浮动体移到续写段之后"),
        ("space_before", "行内数学前补 ASCII 空格（中文/标点紧邻）"),
        ("space_both", "行内数学前后补 ASCII 空格"),
        ("space_after", "行内数学后补 ASCII 空格"),
        ("code_link", "链接文本内行内数学改用代码数学"),
        ("code_em", "强调范围内的行内数学改用代码数学"),
        ("code_md_conflict", "会参与 Markdown 强调配对的行内数学改用代码数学"),
        ("code_quirk", "含 \\begin 环境的行内数学改用代码数学"),
        ("code_close_alnum", "闭合后紧接 ASCII 字母/数字的行内数学改用代码数学"),
        ("code_tight_prev", "紧贴 ASCII 记号的行内数学改用代码数学"),
        ("code_linklike", "含 [..](..) 链接样式的行内数学改用代码数学"),
        ("code_dollar", "含 \\$ 的行内数学改用代码数学"),
        ("code_ab_space", "代码数学前为 a/b 时补空格"),
        ("content_trim", "去除行内数学内容首尾空白"),
        ("newline_join", "跨行行内数学合并为单行"),
        ("table_pipe", "表格行内数学中的竖线改为 \\vert/\\Vert"),
        ("math_vert_word_break", "\\vert/\\Vert 后紧跟字母时补空格，避免粘成未定义宏"),
        ("list_display_inline", "列表内含行内数学时，缩进块级公式改为行内代码数学"),
        ("indented_float_indent", "列表项内浮动体的图片与图注补齐缩进，避免后续列表项变成缩进代码块"),
        ("list_display_orphan", "列表项内掉到行首的 $$ 块改回列表缩进的代码数学，避免正文变成缩进代码块"),
        ("list_code_indent", "列表项内代码块的内容与结束围栏补上列表缩进，避免列表提前结束"),
        ("display_indent", "块级 $$ 公式内容缩进 4 空格以避开 Markdown 块级语法"),
        ("display_linklike", "块级公式内链接样式方括号改为 \\lbrack/\\rbrack"),
        ("display_quotes", "块级公式内的 LaTeX 反引号引号改为 Unicode 引号"),
        ("math_word_break", "数学内含 select/begin 关键字时插入空组"),
        ("footnote_math", "含数学的脚注定义改为编号注释段落"),
        ("em_to_i", "行内数学紧邻强调闭合符时改为 <i>"),
        ("em_tag_to_i", "<em> 内含数学时改为 <i>"),
        ("math_operatorname", "GitHub 禁用的 \\operatorname 改为 \\mathop{\\mathrm{..}}（含带 * 计数）"),
        ("math_operatorname_star", "带 * 的 \\operatorname* 补 \\limits 以保留上下限位置"),
        ("math_phantom", "GitHub 禁用的 \\phantom{-} 改为等宽隐形空白 \\hspace{0.777em}"),
        ("math_bm", "两个 MathJax 都不支持的 \\bm 改为 \\boldsymbol（保持粗体数学符号）"),
        ("aligned_tag_moved", "aligned 环境内的 \\tag 移到 \\end{aligned} 之后（否则 MathJax 报错）"),
        ("aligned_tags_to_align", "同一 aligned 内含多个 \\tag 时改为 align，保留各行标签（避免 Multiple \\tag）"),
        ("multi_aligned_tag_to_align", "旧写法 aligned 外挂多个 \\tag 改为 align，并把标签放回对应行"),
        ("aligned_leading_bracket", "aligned/align 首行以 [ 开头且没有匹配的 ] 时在环境名后补 {}，避免被 MathJax 当成可选参数报错"),
        ("matrix_rowbreak_brace", "矩阵/分段环境中行分隔符后紧跟 { 组时把 { 移到下一行，避免 CommonMark 把行分隔符转义成 {"),
        ("inline_text_dollar", "行内数学的 \\text{...} 内嵌 $...$ 时整段改为代码数学，避免被行内扫描拆成两段"),
        ("math_backslash_escape", "数学中 \\|、\\{、\\}、\\, 等反斜杠标点命令加倍，避免被 CommonMark 吞掉"),
        ("math_row_break_escape", "数学换行 \\\\ 后紧接字母/数字/符号时加倍，避免 GitHub 吞掉换行或粘成未定义宏"),
        ("math_star_escape", "数学中裸 * 转义为 \\*，避免被 Markdown 配对成强调"),
        ("math_lt", "数学中的 < 改为 \\lt（文本模式用 \\textless），避免 GitHub 客户端当作 HTML 标签吞掉公式"),
    ]
    out.append("## GitHub Markdown 兼容修复")
    out.append("")
    _bt = chr(96)
    out.append("转换写盘前自动运行 " + _bt + "d2lmd.githubmd.fix_markdown" + _bt + "，修复 GitHub GFM 渲染问题：")
    out.append("")
    out.append("| 修复项 | 次数 |")
    out.append("|---|---:|")
    float_fixed = counts.get("md_merged", 0) + counts.get("md_display_moved", 0)
    out.append("| **浮动体截断修复（合计）** | **%d** |" % float_fixed)
    for key, desc in md_notes:
        v = counts.get("md_" + key, 0)
        if v:
            out.append("| %s（%s%s%s） | %d |" % (desc, _bt, key, _bt, v))
    out.append("")
    # ---- checks on the generated tree ----
    import xml.etree.ElementTree as ET
    bt = chr(96)
    svg_total = svg_ok = 0
    svg_bad = []
    base = os.path.join(site.repo_root, "assets", "tikz")
    if os.path.isdir(base):
        for dp, _dn, fns in os.walk(base):
            for fn in fns:
                if not fn.endswith(".svg"):
                    continue
                svg_total += 1
                try:
                    ET.parse(os.path.join(dp, fn))
                    svg_ok += 1
                except Exception:
                    svg_bad.append(fn)
    img_total = 0
    img_missing = []
    docs_dir = os.path.join(site.repo_root, "docs")
    if os.path.isdir(docs_dir):
        for dp, _dn, fns in os.walk(docs_dir):
            for fn in fns:
                if not fn.endswith(".md"):
                    continue
                p = os.path.join(dp, fn)
                try:
                    txt = open(p, encoding="utf-8").read()
                except Exception:
                    continue
                for m in re.finditer(r"!\[[^\]]*\]\(([^)\s]+)\)", txt):
                    u = m.group(1)
                    if re.match(r"^(https?:|#)", u):
                        continue
                    img_total += 1
                    tgt = os.path.normpath(os.path.join(dp, u.split("#")[0]))
                    if not os.path.exists(tgt):
                        img_missing.append(os.path.relpath(p, site.repo_root) + ": " + u)
    out.append("## 质量校验")
    out.append("")
    out.append("| 项目 | 结果 |")
    out.append("|---|---:|")
    out.append("| TikZ SVG 通过 XML 解析 | %d / %d |" % (svg_ok, svg_total))
    out.append("| Markdown 图片引用目标缺失 | %d / %d |" % (len(img_missing), img_total))
    out.append("")
    if svg_bad:
        out.append("SVG 解析失败：" + ", ".join(bt + x + bt for x in sorted(svg_bad)[:40]))
        out.append("")
    if img_missing:
        for item in img_missing[:40]:
            out.append("- " + bt + item + bt)
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    main()
