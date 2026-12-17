#!/usr/bin/env python3
"""Build the English reading edition (docs/en) from the upstream English Markdown.

The English text is the upstream Dive into Deep Learning (smolix/d2l-neu,
Quarto Markdown) at a pinned commit. The converter:

* keeps the prose and drops instructor slide decks (everything after
  `<!-- slides -->`) and Quarto-only table-of-contents blocks;
* keeps the PyTorch tab of every multi-framework code block and tab block;
* turns Quarto labels, cross references and citations into ordinary Markdown
  anchors and relative links that work on GitHub and in MkDocs;
* copies only the images actually referenced (into assets/en/img/);
* writes docs/en/contents.md, docs/en/nav.json and docs/en/references.md
  (bibliography built from the upstream d2l.bib).

Usage (from the repository root)::

    python3 scripts/build_en_docs.py --source /path/to/d2l-neu-export

where --source contains the upstream chapter_* directories, _quarto.yml and
d2l.bib (for example an export of commit f228564 of smolix/d2l-neu).
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shutil
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from d2lmd import bib as d2lbib  # noqa: E402

DEFAULT_COMMIT = "f22856488ff84247181008a9e532fa8d7b51dcfc"
UPSTREAM_REPO = "https://github.com/smolix/d2l-neu"

BT = chr(96)
FENCE = BT * 3
CODE_TOKEN_RE = re.compile(r"@@CB(\d+)@@")


def anchor_for(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", key).strip("-")


def bib_anchor(key: str) -> str:
    return "bib-" + anchor_for(key)


def load_source(source: str, qmd: str) -> str:
    rel = qmd[:-4] + ".md" if qmd.endswith(".qmd") else qmd
    path = os.path.join(source, rel)
    if not os.path.isfile(path) and qmd.endswith(".qmd"):
        path = os.path.join(source, qmd)
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def clean_heading(text: str) -> str:
    text = re.sub(r"\{\.[^}]*\}", "", text)
    text = re.sub(r"\{#[^}]*\}", "", text)
    text = text.replace("**", "").replace("*", "").replace(BT, "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def page_title(text: str, fallback: str) -> str:
    body = text.split("<!-- slides -->")[0]
    for line in body.splitlines():
        m = re.match(r"^#\s+(.+)$", line)
        if m:
            title = clean_heading(m.group(1))
            if title:
                return title
    return fallback


def parse_toc(source: str):
    """Return (root_entries, parts) parsed from _quarto.yml book.chapters."""
    lines = open(os.path.join(source, "_quarto.yml"), encoding="utf-8").read().splitlines()
    start = next(
        i for i, l in enumerate(lines) if l.strip() == "chapters:" and l.startswith("  ")
    )
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j] and not lines[j].startswith(" "):
            end = j
            break
    root: list[str] = []
    parts: list[dict] = []
    cur = None
    for line in lines[start + 1:end]:
        if line.lstrip().startswith("#"):
            continue
        m = re.match(r"^    - part:\s*(\S+)\s*$", line)
        if m:
            cur = {"part": m.group(1), "items": []}
            parts.append(cur)
            continue
        m = re.match(r"^    - (\S+\.qmd)\s*$", line)
        if m:
            root.append(m.group(1))
            continue
        m = re.match(r"^        - (\S+\.qmd)\s*$", line)
        if m and cur is not None:
            cur["items"].append(m.group(1))
    # Commented-out "staging" profile in the book config: the development
    # drafts of the language-model chapters.  Include them as a clearly
    # separated draft part so the English reading copy covers them too.
    staging: list[str] = []
    in_staging = False
    for line in lines[start + 1:end]:
        if "@profile staging" in line:
            in_staging = True
            continue
        if "@profile end" in line:
            break
        if in_staging and line.lstrip().startswith("#"):
            m = re.match(r"^\s*#\s*-\s*(\S+\.qmd)\s*$", line)
            if m and m.group(1) != "chapter_language-models/index.qmd":
                staging.append(m.group(1))
    if staging:
        draft = {
            "part": "chapter_language-models/index.qmd",
            "items": staging,
            "title": "Language Models — Development Draft (staging)",
            "skip_intro": True,
            "draft": True,
        }
        pos = next(
            (i + 1 for i, p in enumerate(parts) if p["part"] == "chapter_language-models/index.qmd"),
            len(parts),
        )
        parts.insert(pos, draft)
    return root, parts


def out_rel_path(qmd: str) -> str:
    """docs/en-relative output path for a toc entry."""
    if qmd.endswith(".qmd"):
        qmd = qmd[:-4] + ".md"
    return qmd


class Converter:
    def __init__(self, source: str, repo: str, commit: str):
        self.source = source
        self.repo = repo
        self.commit = commit
        self.out_root = os.path.join(repo, "docs", "en")
        self.img_out = os.path.join(repo, "assets", "en", "img")
        self.titles: dict[str, str] = {}
        self.labels: dict[str, tuple] = {}
        self.duplicate_labels: list[str] = []
        self.used_images: set[str] = set()
        self.warnings: list[str] = []
        self.bib = d2lbib.parse_bib_text(
            open(os.path.join(source, "d2l.bib"), encoding="utf-8").read()
        )
        self.used_cites: set[str] = set()
        self.converted_text: dict[str, str] = {}

    # ------------------------------------------------------------------ labels
    def collect_labels(self, page: str, text: str) -> None:
        body = text.split("<!-- slides -->")[0]
        kind_prefix = (
            ("fig_", "fig"),
            ("tab_", "tab"),
            ("eq_", "eq"),
            ("sec_", "sec"),
            ("subsec_", "sec"),
            ("chap_", "chap"),
            ("ex_", "ex"),
        )

        def kind_of(label: str, default: str = "sec") -> str:
            for pref, kind in kind_prefix:
                if label.startswith(pref):
                    return kind
            return default

        def add(label: str, kind: str, title: str) -> None:
            if label in self.labels and self.labels[label][0] != page:
                self.duplicate_labels.append(label)
                return
            self.labels[label] = (page, label, kind, title)

        for m in re.finditer(r"^(#{1,6})[ \t]+(.+?)[ \t]*\n:label:`([^`]+)`", body, re.M):
            add(m.group(3), kind_of(m.group(3), "sec"), clean_heading(m.group(2)))
        for m in re.finditer(r"^!\[(.*?)\]\([^)\n]+\)[^\n]*\n:label:`([^`]+)`", body, re.M):
            add(m.group(2), "fig", clean_heading(m.group(1))[:80])
        for m in re.finditer(r"^:([^\n`][^\n]*)\n:label:`([^`]+)`", body, re.M):
            add(m.group(2), kind_of(m.group(2), "tab"), clean_heading(m.group(1))[:80])
        for m in re.finditer(r":eqlabel:`([^`]+)`", body):
            add(m.group(1), "eq", "equation")
        for m in re.finditer(r":exlabel:`([^`]+)`", body):
            add(m.group(1), "ex", "exercise")
        for m in re.finditer(r"^:label:`([^`]+)`", body, re.M):
            add(m.group(1), kind_of(m.group(1)), m.group(1))
        for m in re.finditer(r":label:`([^`]+)`", body):
            label = m.group(1)
            if label not in self.labels:
                add(label, kind_of(label), label)

    # ------------------------------------------------------------- conversion
    def convert(self, page: str, text: str) -> str:
        text = text.split("<!-- slides -->")[0]
        if text.startswith("---\n"):
            end = text.find("\n---", 4)
            if end != -1:
                text = text[end + 4:].lstrip("\n")
        lines = text.split("\n")
        out: list[str] = []
        code_blocks: list[str] = []
        i = 0
        n = len(lines)
        skip_div = 0
        while i < n:
            line = lines[i]
            m = re.match(r"^`{3}(.*)$", line)
            if m:
                info = m.group(1).strip()
                j = i + 1
                while j < n and not lines[j].startswith("```"):
                    j += 1
                body = "\n".join(lines[i + 1:j])
                token = None
                if info == "toc":
                    token = None
                elif info.startswith("{.python .input"):
                    blines = body.split("\n")
                    keep = True
                    if blines and blines[0].startswith("%%tab"):
                        fws = [x.strip() for x in blines[0][len("%%tab"):].split(",")]
                        if "pytorch" not in fws:
                            keep = False
                        else:
                            blines = blines[1:]
                    if any("%load_ext d2lbook.tab" in l for l in blines):
                        keep = False
                    if keep:
                        code_blocks.append(FENCE + "python\n" + "\n".join(blines).strip("\n") + "\n" + FENCE)
                        token = "@@CB%d@@" % (len(code_blocks) - 1)
                elif info.startswith("{=html}"):
                    code_blocks.append(body)
                    token = "@@CB%d@@" % (len(code_blocks) - 1)
                elif info.startswith("{"):
                    if "python" in info:
                        code_blocks.append(FENCE + "python\n" + body + "\n" + FENCE)
                        token = "@@CB%d@@" % (len(code_blocks) - 1)
                    else:
                        self.warnings.append("dropped unknown fence %r in %s" % (info, page))
                else:
                    lang = info.strip()
                    if lang in ("py", "python"):
                        lang = "python"
                    code_blocks.append((FENCE + lang + "\n" + body + "\n" + FENCE) if lang else body)
                    token = "@@CB%d@@" % (len(code_blocks) - 1)
                if token:
                    out.extend(["", token, ""])
                i = j + 1
                continue
            if line.startswith(":::"):
                if 'content-visible when-profile="staging"' in line:
                    skip_div += 1
                    i += 1
                    continue
                if skip_div:
                    if line.strip() == ":::":
                        skip_div -= 1
                    i += 1
                    continue
                if "content-hidden when-profile" in line:
                    i += 1
                    continue
                mc = re.match(r'^::: \{\.[\w-]+\s+title="([^"]*)"\}', line)
                if mc:
                    out.extend(["", "**Note — " + clean_heading(mc.group(1)) + "**", ""])
                    i += 1
                    continue
                if line.strip() == ":::":
                    i += 1
                    continue
                out.append(line)
                i += 1
                continue
            out.append(line)
            i += 1
        prose = "\n".join(out)

        # HTML comments (instructor notes, figure placeholders)
        prose = re.sub(r"<!--.*?-->", "", prose, flags=re.S)

        # framework-specific tab blocks: keep only pytorch
        def tab_repl(m: re.Match) -> str:
            fws = [x.strip() for x in m.group(1).split(",")]
            if "pytorch" in fws:
                return m.group(2).strip("\n") + "\n"
            return ""

        prose = re.sub(
            r"(?ms)^:begin_tab:`([^`]+)`[ \t]*\n(.*?)^:end_tab:[ \t]*\n?",
            tab_repl,
            prose,
        )

        # inline profile-conditional spans: release profile keeps content-hidden text
        prose = re.sub(r"\[([^\[\]]*)\]\{\.content-visible[^}]*\}", "", prose)
        prose = re.sub(r"\[([^\[\]]*)\]\{\.content-hidden[^}]*\}", lambda m: m.group(1), prose)

        # image attributes that Quarto writes on their own lines
        prose = re.sub(r"\n[ \t]*(:width:`[^`]*`)", r" \1", prose)
        prose = re.sub(r"\n[ \t]*(:height:`[^`]*`)", r" \1", prose)

        fig_attr = r"(?:[ \t]*(?:\{[^}]*\}|:width:`[^`]*`|:height:`[^`]*`|:class:`[^`]*`))*"
        fig_head = r"(?s)!\[((?:(?!\]\().)*?)\]\((?:\.\./)?img/([^)\s]+)\)" + fig_attr

        def fig_label(m: re.Match) -> str:
            caption = " ".join(m.group(1).split())
            img, label = m.group(2), m.group(3)
            return (
                '<a id="%s"></a>\n\n' % label
                + "![%s](%s)\n\n" % (caption, self.image_link("img/" + img, page))
                + "**Figure.** " + caption
            )

        prose = re.sub(fig_head + r"[ \t]*(?:\n[ \t]*)?[ \t]*:label:`([^`]+)`", fig_label, prose)

        def img_repl(m: re.Match) -> str:
            caption = " ".join(m.group(1).split())
            img = m.group(2)
            return "![%s](%s)" % (caption, self.image_link("img/" + img, page))

        prose = re.sub(fig_head, img_repl, prose)

        def table_repl(m: re.Match) -> str:
            caption, label = m.group(1).strip(), m.group(2)
            return '<a id="%s"></a>\n\n**Table.** %s' % (label, caption)

        prose = re.sub(r"(?m)^:([^\n`][^\n]*)\n[ \t]*:label:`([^`]+)`", table_repl, prose)

        def heading_repl(m: re.Match) -> str:
            hashes, title, label = m.group(1), clean_heading(m.group(2)), m.group(3)
            return '<a id="%s"></a>\n\n%s %s' % (label, hashes, title)

        prose = re.sub(r"(?m)^(#{1,6})[ \t]+(.+?)[ \t]*\n:label:`([^`]+)`", heading_repl, prose)

        def eq_repl(m: re.Match) -> str:
            math, label = m.group(1), m.group(2)
            return '<a id="%s"></a>\n\n%s' % (label, math)

        prose = re.sub(r"(?ms)^(\$\$[^\n]*\n?.*?\$\$)[ \t]*\n[ \t]*:eqlabel:`([^`]+)`", eq_repl, prose)

        prose = re.sub(r":exlabel:`([^`]+)`", lambda m: '<a id="%s"></a>' % m.group(1), prose)
        prose = re.sub(r"^:label:`([^`]+)`", lambda m: '<a id="%s"></a>' % m.group(1), prose, flags=re.M)
        prose = re.sub(r":eqlabel:`([^`]+)`", lambda m: '<a id="%s"></a>' % m.group(1), prose)

        prose = re.sub(
            r"^(#{1,6}[ \t]+[^\n]*?)\s*\{\.[^}]*\}\s*$",
            lambda m: m.group(1).rstrip(),
            prose,
            flags=re.M,
        )

        prose = re.sub(r":numref:`([^`\s]+)`", lambda m: self.ref_link(m.group(1), "numref", page), prose)
        prose = re.sub(r":eqref:`([^`\s]+)`", lambda m: self.ref_link(m.group(1), "eqref", page), prose)
        prose = re.sub(r":exref:`([^`\s]+)`", lambda m: self.ref_link(m.group(1), "exref", page), prose)
        prose = re.sub(r":citet:`([^`\s]+)`", lambda m: self.cite_link(m.group(1), page, textual=True), prose)
        prose = re.sub(r":cite:`([^`\s]+)`", lambda m: self.cite_link(m.group(1), page, textual=False), prose)

        # plain Markdown links to Quarto pages -> .md
        prose = re.sub(r"\]\(([^)\s#]+)\.qmd(#[^)]*)?\)", lambda m: "](%s.md%s)" % (m.group(1), m.group(2) or ""), prose)

        prose = re.sub(r"\n{3,}", "\n\n", prose).strip("\n") + "\n"

        def restore(m: re.Match) -> str:
            return code_blocks[int(m.group(1))]

        prose = CODE_TOKEN_RE.sub(restore, prose)

        for m in re.finditer(r"\]\((?:\.\./)+assets/en/img/([^)\s]+)\)", prose):
            self.used_images.add(m.group(1))
        return prose

    # ------------------------------------------------------------------ links
    def image_link(self, img: str, page: str) -> str:
        name = posixpath.basename(img)
        depth = page.count("/") + 2
        return "../" * depth + "assets/en/img/" + name

    def ref_link(self, label: str, mode: str, page: str) -> str:
        info = self.labels.get(label)
        if info is None:
            self.warnings.append("unresolved %s %s in %s" % (mode, label, page))
            return BT + label + BT
        tgt_page, anchor, kind, title = info
        if tgt_page == page:
            url = "#" + anchor
        else:
            rel = posixpath.relpath(tgt_page, posixpath.dirname(page))
            url = rel + "#" + anchor
        if kind == "fig":
            text = "Figure"
        elif kind == "tab":
            text = "Table"
        elif kind == "eq":
            text = "Eq."
        elif kind == "ex":
            text = "Exercise"
        else:
            text = title or label
        return "[%s](%s)" % (text, url)

    def cite_link(self, keys: str, page: str, textual: bool) -> str:
        parts = []
        for key in [k.strip() for k in keys.split(",") if k.strip()]:
            self.used_cites.add(key)
            entry = self.bib.get(key)
            if entry is None:
                self.warnings.append("missing bib key %s in %s" % (key, page))
                parts.append(BT + key + BT)
                continue
            label = d2lbib.cite_entry(entry)
            if textual:
                m = re.match(r"^(.*?)\s+(\d{4}|n\.d\.)$", label)
                if m:
                    label = "%s (%s)" % (m.group(1), m.group(2))
            rel = posixpath.relpath("references.md", posixpath.dirname(page))
            parts.append("[%s](%s#%s)" % (label, rel, bib_anchor(key)))
        if textual:
            return "; ".join(parts)
        return "(" + "; ".join(parts) + ")"

    # ------------------------------------------------------------------ driver
    def run(self, check_only: bool = False) -> dict:
        root, parts = parse_toc(self.source)
        all_pages: list[str] = []
        for p in parts:
            for item in p["items"]:
                if item not in all_pages:
                    all_pages.append(item)
        for item in root:
            if item not in all_pages:
                all_pages.append(item)
        for p in parts:
            if p["part"] not in all_pages:
                all_pages.insert(0, p["part"])
        for qmd in all_pages:
            if qmd in ("index.qmd", "references.qmd"):
                continue
            page = out_rel_path(qmd)
            text = load_source(self.source, qmd)
            self.titles[page] = page_title(text, posixpath.basename(page))
            self.collect_labels(page, text)
        for qmd in all_pages:
            if qmd in ("index.qmd", "references.qmd"):
                continue
            page = out_rel_path(qmd)
            text = load_source(self.source, qmd)
            self.converted_text[page] = self.convert(page, text)

        leftover = []
        directives = (
            ":numref:", ":eqref:", ":exref:", ":citet:", ":cite:", ":label:",
            ":eqlabel:", ":exlabel:", ":begin_tab:", ":end_tab:",
        )
        for page, md in self.converted_text.items():
            stripped = re.sub(r"`{3,}[\s\S]*?`{3,}", "", md)
            stripped = re.sub(r"`[^`\n]*`", "", stripped)
            hits = [d for d in directives if d in stripped]
            if "{." in stripped:
                hits.append("{.")
            if any(t in stripped for t in ("@fig", "@tbl", "@sec", "@eq")):
                hits.append("@ref")
            if hits:
                leftover.append((page, hits))
        report = {
            "pages": len(self.converted_text),
            "parts": len(parts),
            "labels": len(self.labels),
            "used_images": len(self.used_images),
            "used_cites": len(self.used_cites),
            "missing_bib": sorted(k for k in self.used_cites if k not in self.bib),
            "warnings": self.warnings,
            "leftover": leftover,
            "duplicate_labels": sorted(set(self.duplicate_labels)),
        }
        if check_only:
            return report

        for page, md in self.converted_text.items():
            out_path = os.path.join(self.out_root, page)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(md)

        if os.path.isdir(self.img_out):
            shutil.rmtree(self.img_out)
        os.makedirs(self.img_out, exist_ok=True)
        copied = 0
        for name in sorted(self.used_images):
            src = os.path.join(self.source, "img", name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(self.img_out, name))
                copied += 1
            else:
                self.warnings.append("missing image file img/%s" % name)
        report["images_copied"] = copied

        self.write_index()
        self.write_contents(parts)
        self.write_nav(parts)
        self.write_references()
        report["warnings"] = self.warnings
        return report

    # ---------------------------------------------------------------- outputs
    def write_index(self) -> None:
        md = """# Dive into Deep Learning — Extended Edition (English Reading Copy)

> Non-official English reading mirror of the upstream English text, generated from
> [smolix/d2l-neu](%s) at commit %s (Quarto Markdown).
> The Chinese extended edition (**21 parts / 87 chapters**) is the main text of this
> repository: [Chinese edition](../index.md) · [Chinese contents](../contents.md).

This English section keeps the upstream English prose, equations and references, selects
the **PyTorch** tab of every multi-framework code block, and drops the instructor slide
decks and Quarto-only directives. Images referenced by the text are copied to
assets/en/img/.

The Chinese edition contains substantial **extended material** (extra chapters, thematic
math notes and frontier topics) that has no upstream English counterpart and is therefore
**not translated here**; for those chapters read the [Chinese edition](../contents.md).

## Start reading

- [Contents (English)](contents.md) — all %d sections in book order.
- [References (English)](references.md) — bibliography built from d2l.bib.
- Online site: https://siitw.github.io/d2l-extended/en/
- [Learning paths](../learning-paths.md) · [Knowledge graph](../knowledge-graph.md) — Chinese guides covering all 87 chapters.

## Licence and attribution

Original English text © Alexander J. Smola and the Dive into Deep Learning authors,
licensed under CC BY-SA 4.0 (see [LICENSE](../../LICENSE) and [NOTICE.md](../../NOTICE.md)).
This Markdown rendering is a format conversion for GitHub / MkDocs reading; see
[NOTICE.md](../../NOTICE.md) for the modification statement.
""" % (UPSTREAM_REPO, self.commit[:7], len(self.converted_text))
        with open(os.path.join(self.out_root, "index.md"), "w", encoding="utf-8") as fh:
            fh.write(md)

    def write_contents(self, parts: list[dict]) -> None:
        lines = [
            "# Contents — English Reading Copy",
            "",
            "Upstream English text ([smolix/d2l-neu](%s), commit %s) — **%d parts · %d pages**. "
            "PyTorch tabs only; instructor slides omitted." % (UPSTREAM_REPO, self.commit[:7], len(parts), len(self.converted_text)),
            "",
            "[English home](index.md) · [References](references.md) · [中文版目录](../contents.md)",
            "",
        ]
        for part in parts:
            part_page = out_rel_path(part["part"])
            part_title = part.get("title") or self.titles.get(part_page, part_page)
            lines += ["## " + part_title, ""]
            for item in part["items"]:
                page = out_rel_path(item)
                title = self.titles.get(page, page)
                if posixpath.basename(page) == "index.md":
                    lines += ["### [%s](%s)" % (title, page), ""]
                else:
                    lines.append("- [%s](%s)" % (title, page))
            lines.append("")
        with open(os.path.join(self.out_root, "contents.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    def write_nav(self, parts: list[dict]) -> None:
        nav: list = [
            {"English Home": "en/index.md"},
            {"English Contents": "en/contents.md"},
        ]
        for part in parts:
            part_page = out_rel_path(part["part"])
            part_title = part.get("title") or self.titles.get(part_page, part_page)
            part_nav: list = [] if part.get("skip_intro") else [{"Part introduction": "en/" + part_page}]
            chapters: list[dict] = []
            cur_ch = None
            for item in part["items"]:
                page = out_rel_path(item)
                title = self.titles.get(page, page)
                if page == part_page:
                    continue
                if posixpath.basename(page) == "index.md":
                    cur_ch = {"title": title, "page": "en/" + page, "sections": []}
                    chapters.append(cur_ch)
                elif cur_ch is None:
                    cur_ch = {"title": part_title, "page": "en/" + part_page, "sections": []}
                    chapters.append(cur_ch)
                    cur_ch["sections"].append({title: "en/" + page})
                else:
                    cur_ch["sections"].append({title: "en/" + page})
            for ch in chapters:
                items: list = [ch["page"]]
                items.extend(ch["sections"])
                part_nav.append({ch["title"]: items})
            nav.append({part_title: part_nav})
        nav.append({"English References": "en/references.md"})
        with open(os.path.join(self.out_root, "nav.json"), "w", encoding="utf-8") as fh:
            json.dump(nav, fh, ensure_ascii=False, indent=1)
            fh.write("\n")

    def write_references(self) -> None:
        lines = [
            "# References — English Reading Copy",
            "",
            "Bibliography built from the upstream d2l.bib (smolix/d2l-neu, commit %s). "
            "%d entries; %d cited in the English pages." % (self.commit[:7], len(self.bib), len(self.used_cites)),
            "",
            "[English home](index.md) · [English contents](contents.md) · [中文版参考文献](../references.md)",
            "",
        ]
        entries = sorted(
            self.bib.items(),
            key=lambda kv: (d2lbib.cite_entry(kv[1]).lower(), kv[0].lower()),
        )
        for key, entry in entries:
            lines.append('<a id="%s"></a>' % bib_anchor(key))
            lines.append("")
            lines.append("- " + d2lbib.format_reference(entry))
            lines.append("")
        with open(os.path.join(self.out_root, "references.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="directory with upstream chapter_* .md, _quarto.yml and d2l.bib")
    ap.add_argument("--repo", default=os.path.dirname(SCRIPT_DIR), help="repository root")
    ap.add_argument("--commit", default=DEFAULT_COMMIT, help="upstream commit hash for provenance")
    ap.add_argument("--check", action="store_true", help="convert in memory and only print the report")
    args = ap.parse_args()
    conv = Converter(args.source, args.repo, args.commit)
    report = conv.run(check_only=args.check)
    slim = dict(report)
    for k in ("warnings", "leftover", "duplicate_labels", "missing_bib"):
        if k in slim:
            slim[k] = len(slim[k])
            if slim[k] <= 8:
                slim[k + "_items"] = report[k]
    print(json.dumps(slim, ensure_ascii=False, indent=2))
    return 0 if not report.get("leftover") else 1


if __name__ == "__main__":
    raise SystemExit(main())
