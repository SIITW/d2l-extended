"""MkDocs hooks for the D2L Extended online edition.

The Markdown sources under docs/ are written to be readable directly on GitHub:

* image references are relative to the repository root (../../../assets/...);
* inline math that contains Markdown-sensitive characters uses the GitHub /
  Quarto form (dollar-backtick ... backtick-dollar);
* chapter/section files carry a trailing GitHub navigation line;
* a few links in docs/index.md point to repository-level files (README.md...).

This hook adapts those sources at build time for the MkDocs Material website:

1. on_config: builds a 6-tab navigation tree (首页 / 4 textbook modules covering
   all 21 parts -> 87 chapters -> sections / 导读与索引) from docs/contents.md.
2. on_page_markdown: rewrites asset paths, repository-level links, math escapes,
   exercise badges, and strips redundant GitHub-only footers on content pages;
   hides sidebars on the homepage for an uncluttered landing layout.
3. on_post_build: writes legacy redirect pages and compacts search_index.json.
"""

from __future__ import annotations

import json
import logging
import os
import posixpath
import re
from typing import Any
from urllib.parse import urlparse

log = logging.getLogger("mkdocs.hooks.d2l_extended")

REPO_BLOB_URL = "https://github.com/SIITW/d2l-extended/blob/main/"

_PART_RE = re.compile(r"^##\s+(第\s*(\d+)\s*篇.*)$")
_CHAPTER_RE = re.compile(r"^###\s+(第\s*\d+\s*章.*)$")
_ITEM_RE = re.compile(r"^\s*-\s+\[([^\]]+)\]\(([^)#\s]+)(?:#[^)]*)?\)\s*$")

# Group the 21 parts into 4 thematic top-level tabs so the header stays compact
# and each tab's left sidebar displays only 4-8 parts instead of all 21.
_MODULE_TABS: list[tuple[str, range]] = [
    ("基础与架构", range(1, 9)),
    ("大模型与智能体", range(9, 14)),
    ("多模态与生成", range(14, 18)),
    ("前沿与科学智能", range(18, 22)),
]

# Deep-dive frontier engineering chapters nested under "前沿工程专题".
_FRONTIER_PAGES: list[tuple[str, str]] = [
    ("专题总览", "frontier-engineering.md"),
    ("专题一：上下文工程与记忆治理", "frontier/context-engineering.md"),
    ("专题二：Agent Harness 与协议生态", "frontier/agent-harness-protocols.md"),
    ("专题三：Agentic RL 与在线策略蒸馏", "frontier/agentic-rl-opd.md"),
    ("专题四：推理引擎与低门槛微调部署", "frontier/inference-and-finetuning.md"),
    ("专题五：生产级全栈 RAG 与评测闭环", "frontier/fullstack-rag.md"),
    ("专题六：具身智能与世界模型工具链", "frontier/embodied-vla-toolchain.md"),
]

# Study & reference pages grouped under the "导读与索引" tab.
_GUIDE_PAGES: list[tuple[str, str | list[tuple[str, str]]]] = [
    ("快速上手与环境准备", "getting-started.md"),
    ("白盒子实战实验", "labs-guide.md"),
    ("前沿工程专题", _FRONTIER_PAGES),
    ("完整目录", "contents.md"),
    ("学习路线", "learning-paths.md"),
    ("知识图谱与先修关系", "knowledge-graph.md"),
    ("数学公式速查", "math-cheatsheet.md"),
    ("经典论文与章节对应表", "classic-papers.md"),
    ("模型架构图索引", "architecture-index.md"),
    ("离线阅读与下载", "downloads.md"),
    ("参考文献", "references.md"),
    ("勘误与反馈", "errata.md"),
]

# Relative link or image target.
_LINK_RE = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)(\))")

# Assets are referenced relative to the repository root (one level above docs/).
_ASSET_RE = re.compile(r"(?<![\w/])\.\./(?:\.\./)*assets/")

# Inline math wrapped in backticks: $`...`$
_BACKTICK_MATH_RE = re.compile(r"\$\x60([^\x60\n]+)\x60\$")

# Un-double backslash escapes inside math spans for MathJax.
_MATH_ESCAPE_RE = re.compile(r"\\{2,}([{}%#_,|!;])")
_MATH_SPAN_RE = re.compile(r"\$\$.*?\$\$|(?<!\$)\$(?!\$)(?:\\.|[^$\n])+?\$", re.S)
_FENCE_LINE_RE = re.compile(r"^\s*(?:\x60{3,}|~{3,})")

# Raw HTML <details> blocks need markdown="1" for python-markdown.
_DETAILS_RE = re.compile(r"<details(\s[^>]*)?>")

# Trailing GitHub-only chapter navigation bar (Material already provides a rich
# native Prev/Next footer + top breadcrumbs + sticky module tabs).
_GH_FOOTER_RE = re.compile(
    r"\n+---\n+(?:\[(?:上一章|下一章)：[^\n]+?\]\([^\n]+?\)\s*·\s*)+(?:\[返回目录\]\([^)]+\)\s*·\s*)?\[文档首页\]\([^)]+\)\s*$"
)

# Styled badge for programming exercises on the web edition.
_CODE_BADGE_RE = re.compile(r"\*\*\[编程\]\*\*")


def _build_nav(config: dict[str, Any]) -> list[Any]:
    docs_dir = config["docs_dir"]
    contents_path = os.path.join(docs_dir, "contents.md")
    if not os.path.isfile(contents_path):
        log.warning("docs/contents.md not found; keeping default navigation")
        return []

    parts_by_num: dict[int, tuple[str, list[Any]]] = {}
    current_part: list[Any] | None = None
    current_chapter: list[Any] | None = None
    part_count = chapter_count = item_count = 0
    seen_chapters: set[str] = set()

    with open(contents_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")

            m = _PART_RE.match(line)
            if m:
                part_title = m.group(1).strip()
                part_num = int(m.group(2))
                current_part = []
                parts_by_num[part_num] = (part_title, current_part)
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

    nav: list[Any] = [{"首页": "index.md"}]
    assigned_parts: set[int] = set()
    for tab_title, part_range in _MODULE_TABS:
        tab_items: list[Any] = []
        for num in part_range:
            if num in parts_by_num:
                p_title, p_chapters = parts_by_num[num]
                tab_items.append({p_title: p_chapters})
                assigned_parts.add(num)
        if tab_items:
            nav.append({tab_title: tab_items})

    # Fallback: include any unexpected part number so nothing is silently dropped.
    for num in sorted(parts_by_num):
        if num not in assigned_parts:
            p_title, p_chapters = parts_by_num[num]
            nav.append({p_title: p_chapters})

    guides: list[Any] = []
    for title, entry in _GUIDE_PAGES:
        if isinstance(entry, str):
            if os.path.isfile(os.path.join(docs_dir, entry)):
                guides.append({title: entry})
        else:
            children = [
                {child_title: child_path}
                for child_title, child_path in entry
                if os.path.isfile(os.path.join(docs_dir, child_path))
            ]
            if children:
                guides.append({title: children})
    if guides:
        nav.append({"导读与索引": guides})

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

    # Give the landing page a clean full-width canvas without sidebars.
    if src_uri == "index.md":
        page.meta.setdefault("hide", ["navigation", "toc"])

    # 1. Point asset references at the staged docs/assets/ copy.
    depth = src_uri.count("/")
    markdown = _ASSET_RE.sub("../" * depth + "assets/", markdown)

    # 2. Rewrite repository-level relative links (e.g. ../README.md) to GitHub URLs.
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

    # 3b. Restore math escapes and style exercise tags outside code fences.
    markdown = _process_prose(markdown)

    # 4. Let python-markdown parse Markdown inside <details> blocks.
    markdown = _DETAILS_RE.sub(
        lambda m: '<details markdown="1"' + (m.group(1) or "") + ">", markdown
    )

    # 5. Remove redundant trailing GitHub nav bar on chapter/section pages.
    if src_uri.startswith("part"):
        markdown = _GH_FOOTER_RE.sub("", markdown)

    return markdown


def _process_prose(markdown: str) -> str:
    """Un-double TeX escapes in math spans and style exercise badges outside code fences."""
    lines = markdown.split("\n")
    chunks: list[tuple[bool, list[str]]] = []
    in_fence = False
    buf: list[str] = []
    for line in lines:
        if _FENCE_LINE_RE.match(line):
            chunks.append((in_fence, buf))
            buf = []
            in_fence = not in_fence
            chunks.append((True, [line]))
            continue
        buf.append(line)
    chunks.append((in_fence, buf))

    def fix_span(match: re.Match[str]) -> str:
        return _MATH_ESCAPE_RE.sub(lambda m: "\\" + m.group(1), match.group(0))

    out: list[str] = []
    for is_code, chunk in chunks:
        text = "\n".join(chunk)
        if is_code:
            out.append(text)
        else:
            text = _MATH_SPAN_RE.sub(fix_span, text)
            text = _CODE_BADGE_RE.sub('<span class="d2l-badge-code">编程题</span>', text)
            out.append(text)
    return "\n".join(out)


def _source_to_url_path(src_uri: str) -> str:
    """Map a docs-relative Markdown source path to its MkDocs directory URL."""
    if src_uri.endswith("README.md"):
        rel = posixpath.dirname(src_uri)
    else:
        rel = src_uri[:-3] if src_uri.endswith(".md") else src_uri
    return rel.strip("/") + ("/" if rel.strip("/") else "")


def on_post_build(config: dict[str, Any]) -> None:
    """Write HTML redirects for legacy URLs and compact search_index.json."""
    docs_dir = config["docs_dir"]
    repo_root = os.path.dirname(os.path.abspath(docs_dir))
    legacy_path = os.path.join(repo_root, "scripts", "legacy_paths.json")
    if os.path.isfile(legacy_path):
        with open(legacy_path, encoding="utf-8") as fh:
            moves = json.load(fh).get("moves", [])
        site_dir = config["site_dir"]
        base = urlparse(config.get("site_url") or "/").path
        if not base.endswith("/"):
            base += "/"
        written = 0
        for old_src, new_src in moves:
            old_url = _source_to_url_path(old_src)
            new_url = _source_to_url_path(new_src)
            if old_url == new_url or not old_url:
                continue
            target = site_dir + "/" + old_url + "index.html"
            if os.path.exists(target):
                continue
            href = base + new_url
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(
                    "<!doctype html>\n<html lang=\"zh-CN\">\n<head>\n"
                    "<meta charset=\"utf-8\">\n"
                    "<title>页面已迁移</title>\n"
                    "<meta name=\"robots\" content=\"noindex\">\n"
                    "<link rel=\"canonical\" href=\"" + href + "\">\n"
                    "<meta http-equiv=\"refresh\" content=\"0; url=" + href + "\">\n"
                    "</head>\n<body>\n<p>页面已迁移到 <a href=\"" + href + "\">" + href + "</a>。</p>\n"
                    "<script>location.replace(" + json.dumps(href) + ");</script>\n"
                    "</body>\n</html>\n"
                )
            written += 1
        if written:
            log.info("D2L legacy redirects written: %d", written)

    # Rewrite the Material search index with raw UTF-8 instead of \uXXXX escapes.
    site_dir = config["site_dir"]
    search_index = os.path.join(site_dir, "search", "search_index.json")
    if os.path.isfile(search_index):
        with open(search_index, encoding="utf-8") as fh:
            data = json.load(fh)
        with open(search_index, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, separators=(",", ":"), default=str)
        log.info("D2L search index rewritten as UTF-8: %d bytes", os.path.getsize(search_index))
