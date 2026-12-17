"""MkDocs hooks for the D2L Extended online edition.

The Markdown sources under docs/ are written to be readable directly on GitHub:

* image references are relative to the repository root (../../../assets/...);
* inline math that contains Markdown-sensitive characters uses the GitHub /
  Quarto form (dollar-backtick ... backtick-dollar);
* a few links in docs/index.md point to repository-level files (README.md...).

This hook adapts those references at build time without touching the sources:

1. on_config: builds the full navigation (21 parts -> 87 chapters -> sections)
   from docs/contents.md, using each chapter README.md as the chapter index page.
2. on_page_markdown: rewrites image paths so that the assets staged into
   docs/assets/ are resolved by MkDocs, turns repository-level links into
   GitHub URLs, and normalises the backtick-wrapped inline math to the $...$
   form handled by pymdownx.arithmatex.
"""

from __future__ import annotations

import logging
import os
import posixpath
import re
from typing import Any

log = logging.getLogger("mkdocs.hooks.d2l_extended")

REPO_BLOB_URL = "https://github.com/SIITW/d2l-extended/blob/main/"

_PART_RE = re.compile(r"^##\s+(第\s*\d+\s*篇.*)$")
_CHAPTER_RE = re.compile(r"^###\s+(第\s*\d+\s*章.*)$")
_ITEM_RE = re.compile(r"^\s*-\s+\[([^\]]+)\]\(([^)#\s]+)(?:#[^)]*)?\)\s*$")

# Relative link or image target (skip reference-style and angle-bracket forms,
# which are not used by the generated Markdown).
_LINK_RE = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)(\))")

# Assets are referenced relative to the repository root (one level above docs/).
_ASSET_RE = re.compile(r"(?<![\w/])\.\./(?:\.\./)*assets/")

# Inline math wrapped in backticks: $`...`$
_BACKTICK_MATH_RE = re.compile(r"\$\x60([^\x60\n]+)\x60\$")

# The converter over-escaped TeX characters that follow a backslash in the
# LaTeX source (\\{ \\} \\% \\# \\_), which is not needed when arithmatex hands
# the math to MathJax verbatim. (\\& and \\[2pt] are real line breaks / optional
# spacing in LaTeX and must be preserved.)
_MATH_ESCAPE_RE = re.compile(r"\\\\([{}%#_])")

# Raw HTML blocks that need light normalisation for python-markdown.
_DETAILS_RE = re.compile(r"<details(\s[^>]*)?>")
_LONGTABLE_OPEN = '<div class="longtable">'


def _build_nav(config: dict[str, Any]) -> list[Any]:
    docs_dir = config["docs_dir"]
    contents_path = os.path.join(docs_dir, "contents.md")
    if not os.path.isfile(contents_path):
        log.warning("docs/contents.md not found; keeping default navigation")
        return []

    nav: list[Any] = [{"首页": "index.md"}, {"完整目录": "contents.md"}]
    current_part: list[Any] | None = None
    current_chapter: list[Any] | None = None
    part_count = chapter_count = item_count = 0
    seen_chapters: set[str] = set()

    with open(contents_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")

            m = _PART_RE.match(line)
            if m:
                current_part = []
                nav.append({m.group(1).strip(): current_part})
                current_chapter = None
                part_count += 1
                continue

            m = _CHAPTER_RE.match(line)
            if m and current_part is not None:
                current_chapter = []
                current_part.append({m.group(1).strip(): current_chapter})
                chapter_count += 1
                continue

            m = _ITEM_RE.match(line)
            if m and current_chapter is not None:
                title, target = m.group(1).strip(), m.group(2).strip()
                chapter_dir = posixpath.dirname(target)
                readme = posixpath.join(chapter_dir, "README.md")
                if chapter_dir not in seen_chapters:
                    seen_chapters.add(chapter_dir)
                    if os.path.isfile(os.path.join(docs_dir, readme)):
                        current_chapter.append(readme)
                    else:
                        log.warning("chapter README not found: %s", readme)
                current_chapter.append({title: target})
                item_count += 1

    if os.path.isfile(os.path.join(docs_dir, "references.md")):
        nav.append({"参考文献": "references.md"})

    log.info(
        "D2L nav built from contents.md: %d parts, %d chapters, %d sections",
        part_count,
        chapter_count,
        item_count,
    )
    return nav


def on_config(config: dict[str, Any]) -> dict[str, Any]:
    nav = _build_nav(config)
    if nav:
        config["nav"] = nav
    return config


def on_page_markdown(
    markdown: str, page: Any, config: dict[str, Any], files: Any
) -> str:
    src_uri = page.file.src_uri

    # 1. Point asset references at the staged docs/assets/ copy so that MkDocs
    #    resolves them to the correct relative URL for every page depth.
    depth = src_uri.count("/")
    markdown = _ASSET_RE.sub("../" * depth + "assets/", markdown)

    # 2. Links that still escape docs/ (e.g. docs/index.md -> ../README.md)
    #    are repository-level files; point them at GitHub instead.
    def _rewrite_link(match: re.Match[str]) -> str:
        prefix, target, suffix = match.groups()
        if target.startswith(
            ("http://", "https://", "#", "mailto:", "data:", "/")
        ):
            return match.group(0)
        path, sep, fragment = target.partition("#")
        if not path:
            return match.group(0)
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(src_uri), path))
        if not resolved.startswith("../"):
            return match.group(0)
        repo_path = resolved[3:]
        url = REPO_BLOB_URL + repo_path
        if sep:
            url += "#" + fragment
        return prefix + url + suffix

    markdown = _LINK_RE.sub(_rewrite_link, markdown)

    # 3. GitHub/Quarto-style inline math $`...`$ -> $...$
    def _rewrite_math(match: re.Match[str]) -> str:
        return "$" + match.group(1).strip() + "$"

    markdown = _BACKTICK_MATH_RE.sub(_rewrite_math, markdown)

    # 3b. Undo the converter's GitHub-style double escaping of TeX characters
    #     (\\{ -> \{, \\% -> \%, ... ) so MathJax sees the intended commands.
    markdown = _MATH_ESCAPE_RE.sub(lambda m: "\\" + m.group(1), markdown)

    # 4. Let python-markdown parse the Markdown inside <details> blocks (used by
    #    exercise solutions).
    markdown = _DETAILS_RE.sub(
        lambda m: '<details markdown="1"' + (m.group(1) or "") + ">", markdown
    )

    # 5. A few converted longtable blocks in docs/ open <div class="longtable">
    #    without closing it; close the block right after its rows so that the
    #    rest of the page is still parsed as Markdown.
    if _LONGTABLE_OPEN in markdown:
        markdown = _close_longtables(markdown)

    return markdown


def _close_longtables(markdown: str) -> str:
    lines = markdown.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        out.append(line)
        i += 1
        if line.strip() != _LONGTABLE_OPEN:
            continue
        while i < n and not lines[i].strip():
            out.append(lines[i])
            i += 1
        while i < n and lines[i].strip():
            out.append(lines[i])
            i += 1
        out.append("</div>")
        out.append("")
    return "\n".join(out)
