#!/usr/bin/env python3
"""Audit the built MkDocs site (run after: mkdocs build).

Usage: python3 scripts/audit_site.py [site_dir]
Checks sitemap/pages parity, internal links and anchors, images, legacy
redirects, robots.txt, search index, math/prose escapes and Mermaid setup.
Exits non-zero on failure. Standard library only.
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse, urlsplit

REPO = Path(__file__).resolve().parent.parent
SITE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else REPO / "site"

FAILS: list[str] = []
NOTES: list[str] = []


def fail(msg: str) -> None:
    FAILS.append(msg)


def source_to_url_path(src_uri: str) -> str:
    if src_uri.endswith("README.md"):
        rel = posixpath.dirname(src_uri)
    else:
        rel = src_uri[:-3] if src_uri.endswith(".md") else src_uri
    return rel.strip("/") + ("/" if rel.strip("/") else "")


SKIP_TAGS = {"script", "style", "code", "pre", "svg", "mjx-container", "nav"}
VOID_TAGS = {"br", "img", "meta", "link", "input", "hr", "source", "col", "area", "base", "embed", "wbr"}
SKIP_CLASSES = ("arithmatex", "mermaid", "highlight", "md-nav", "md-header", "md-search")


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.links: list[tuple[str, str]] = []
        self.imgs: list[tuple[str, bool]] = []
        self.stack: list[bool] = []
        self.vis: list[str] = []
        self.math_stack: list[bool] = []
        self.math: list[str] = []

    def _flags(self, tag: str, attrs: list[tuple[str, str | None]]) -> tuple[bool, bool]:
        d = dict(attrs)
        cls = d.get("class") or ""
        if d.get("id"):
            self.ids.add(d["id"])
        if tag == "a" and d.get("href") is not None:
            self.links.append((d.get("href") or "", ""))
        if tag == "img":
            src = d.get("src") or ""
            self.imgs.append((src, bool(d.get("alt") is not None)))
        skip = tag in SKIP_TAGS or any(c in cls for c in SKIP_CLASSES)
        is_math = "arithmatex" in cls
        return skip, is_math

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._flags(tag, attrs)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        skip, is_math = self._flags(tag, attrs)
        if tag not in VOID_TAGS:
            self.stack.append(skip)
            self.math_stack.append(is_math)

    def handle_endtag(self, tag: str) -> None:
        if tag not in VOID_TAGS:
            if self.stack:
                self.stack.pop()
            if self.math_stack:
                self.math_stack.pop()

    def handle_data(self, data: str) -> None:
        if self.math_stack and any(self.math_stack):
            self.math.append(data)
        if not any(self.stack):
            self.vis.append(data)


def resolve_ref(page_rel: str, ref: str, base_path: str):
    """Return (kind, target_rel, fragment) where kind is 'external' or 'local'."""
    ref = ref.strip()
    if not ref:
        return "external", "", ""
    sp = urlsplit(ref)
    if sp.scheme or sp.netloc:
        return "external", "", ""
    path = unquote(sp.path)
    frag = unquote(sp.fragment)
    if not path:
        return "local", page_rel, frag
    if path.startswith("/"):
        if base_path and path.startswith(base_path):
            path = path[len(base_path):]
        else:
            # absolute path outside the site base
            return "local", "/__outside__" + path, frag
        target = path
    else:
        target = posixpath.normpath(posixpath.join(posixpath.dirname(page_rel), path))
    if target.startswith("../") or target == "..":
        return "local", "/__outside__" + target, frag
    if target == "." or target == "":
        target = "index.html"
    return "local", target, frag


def locate(target: str):
    cands = []
    if target.endswith("/"):
        cands.append(target + "index.html")
    elif Path(target).suffix:
        cands.append(target)
    else:
        cands.append(target + "/index.html")
        cands.append(target)
        cands.append(target + ".html")
    for c in cands:
        if (SITE / c).is_file():
            return c
    return None


def main() -> int:
    if not (SITE / "index.html").is_file():
        print("audit_site: site/ not built at", SITE)
        return 1
    mk = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
    m = re.search(r"^site_url:\s*(\S+)", mk, re.M)
    site_url = m.group(1) if m else ""
    base_path = urlparse(site_url).path
    if not base_path.endswith("/"):
        base_path += "/"

    # ---- sitemap -----------------------------------------------------
    sm_path = SITE / "sitemap.xml"
    if not sm_path.is_file():
        fail("missing site/sitemap.xml")
        urls: list[str] = []
    else:
        tree = ET.parse(sm_path)
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        urls = [loc.text.strip() for loc in tree.getroot().findall(".//s:loc", ns) if loc.text]
    pages: list[str] = []
    for u in urls:
        if not u.startswith(site_url):
            fail("sitemap URL outside site_url: " + u)
            continue
        rel = u[len(site_url):]
        rel = unquote(rel)
        page = rel + "index.html" if (rel == "" or rel.endswith("/")) else rel
        if not (SITE / page).is_file():
            fail("sitemap URL has no file: " + u)
        else:
            pages.append(page)
    notes_md = sum(1 for p in (REPO / "docs").rglob("*.md") if "assets" not in p.relative_to(REPO / "docs").parts)
    if len(pages) != notes_md:
        fail("sitemap pages %d != docs markdown %d" % (len(pages), notes_md))
    if len(set(pages)) != len(pages):
        fail("duplicate pages in sitemap")

    # ---- robots / 404 / redirects -----------------------------------
    robots = SITE / "robots.txt"
    if not robots.is_file():
        fail("missing site/robots.txt")
    else:
        rb = robots.read_text(encoding="utf-8", errors="replace")
        if "Sitemap: " + site_url + "sitemap.xml" not in rb:
            fail("robots.txt does not point to sitemap")
    if not (SITE / "404.html").is_file():
        fail("missing site/404.html")
    lp = json.loads((REPO / "scripts" / "legacy_paths.json").read_text(encoding="utf-8"))
    moves = lp["moves"]
    redirect_paths = set()
    for old, new in moves:
        old_url = source_to_url_path(old)
        new_url = source_to_url_path(new)
        target = old_url + "index.html" if old_url else "index.html"
        redirect_paths.add(target)
        fp = SITE / target
        if not fp.is_file():
            fail("missing redirect page: " + target)
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        if 'http-equiv="refresh"' not in txt or ('url=' + base_path + new_url) not in txt:
            fail("bad redirect page: " + target + " -> expected " + base_path + new_url)
    idx_count = sum(1 for r, _d, fs in os.walk(SITE) for f in fs if f == "index.html")
    if idx_count != len(pages) + len(redirect_paths):
        fail("index.html count %d != pages %d + redirects %d" % (idx_count, len(pages), len(redirect_paths)))

    # ---- parse all real pages ---------------------------------------
    info: dict[str, PageParser] = {}
    link_count = 0
    img_count = 0
    for rel in pages:
        p = PageParser()
        try:
            p.feed((SITE / rel).read_text(encoding="utf-8"))
            p.close()
        except Exception as exc:  # pragma: no cover
            fail("HTML parse error %s: %s" % (rel, exc))
            continue
        info[rel] = p
        link_count += len(p.links)
        img_count += len(p.imgs)

    bad_links = 0
    bad_anchors = 0
    bad_imgs = 0
    for rel, p in info.items():
        for href, _ in p.links:
            kind, target, frag = resolve_ref(rel, href, base_path)
            if kind == "external":
                continue
            loc = locate(target)
            if loc is None:
                if bad_links < 30:
                    fail("broken internal link in %s -> %s" % (rel, href))
                bad_links += 1
                continue
            if frag:
                tp = info.get(loc)
                if tp is None and loc.endswith(".html") and (SITE / loc).is_file() and loc not in info:
                    tp = PageParser(); tp.feed((SITE / loc).read_text(encoding="utf-8")); tp.close(); info[loc] = tp
                if tp is None or (frag not in tp.ids and not frag.startswith("__")):
                    if bad_anchors < 30:
                        fail("broken anchor in %s -> %s" % (rel, href))
                    bad_anchors += 1
        for src, has_alt in p.imgs:
            if not has_alt:
                fail("img missing alt in %s: %s" % (rel, src))
            if src.startswith("data:"):
                continue
            kind, target, frag = resolve_ref(rel, src, base_path)
            if kind == "external":
                continue
            if locate(target) is None:
                if bad_imgs < 30:
                    fail("missing image in %s -> %s" % (rel, src))
                bad_imgs += 1

    # ---- math / prose residues --------------------------------------
    math_bad = 0
    body_bad = 0
    math_spans = 0
    for rel, p in info.items():
        math_text = "".join(p.math)
        if math_text:
            math_spans += math_text.count("arithmatex") + 1
            for mm in re.finditer(r"\\\\[,|!;{}%#_]", math_text):
                math_bad += 1
                if math_bad <= 10:
                    fail("math double-escape residue in %s: %r" % (rel, math_text[max(0, mm.start() - 25): mm.end() + 25]))
        vis = re.sub(r"\s+", " ", "".join(p.vis))
        if "\\allowbreak" in vis:
            body_bad += 1
            fail("visible allowbreak residue in " + rel)
        for mm in re.finditer(r"\\[%&]", vis):
            body_bad += 1
            if body_bad <= 10:
                fail("visible backslash residue in %s: %r" % (rel, vis[max(0, mm.start() - 20): mm.end() + 20]))
    NOTES.append("pages: %d, links: %d, images: %d, math spans ~%d" % (len(pages), link_count, img_count, math_spans))

    # ---- search index ------------------------------------------------
    si = SITE / "search" / "search_index.json"
    if not si.is_file():
        fail("missing search/search_index.json")
    else:
        raw = si.read_text(encoding="utf-8")
        if len(raw.encode("utf-8")) > 45 * 1024 * 1024:
            fail("search index larger than 45 MB: %d bytes" % len(raw.encode("utf-8")))
        try:
            data = json.loads(raw)
        except Exception as exc:
            fail("search index invalid JSON: %s" % exc)
            data = {}
        entries = data.get("docs", [])
        if len(entries) < 10000:
            fail("search index has too few entries: %d" % len(entries))
        bad_loc = 0
        for e in entries:
            loc = e.get("location", "")
            if loc.startswith("#"):
                page_rel, frag = "index.html", loc[1:]
            else:
                path, _, frag = loc.partition("#")
                if path.endswith("/") or path == "":
                    page_rel = path + "index.html"
                elif (SITE / path).is_file():
                    page_rel = path
                else:
                    page_rel = path + "/index.html"
            if not (SITE / page_rel).is_file():
                bad_loc += 1
                if bad_loc <= 10:
                    fail("search entry location missing: " + loc)
                continue
            if frag:
                tp = info.get(page_rel)
                if tp is None:
                    tp = PageParser(); tp.feed((SITE / page_rel).read_text(encoding="utf-8")); tp.close(); info[page_rel] = tp
                if unquote(frag) not in tp.ids:
                    bad_loc += 1
                    if bad_loc <= 10:
                        fail("search entry anchor missing: " + loc)
        NOTES.append("search index: %d entries, %.1f MB raw" % (len(entries), len(raw.encode("utf-8")) / 1e6))

    # ---- mermaid / no stale CDN hooks --------------------------------
    lp_html = (SITE / "learning-paths" / "index.html").read_text(encoding="utf-8", errors="replace")
    if lp_html.count('class="mermaid"') < 7:
        fail("learning-paths page does not contain 7 mermaid diagrams")
    if "mermaid-init.js" in lp_html:
        fail("stale mermaid-init.js reference present")
    if "cdn.jsdelivr.net/npm/mermaid@11" not in lp_html:
        fail("mermaid 11 script tag missing on learning-paths page")

    for n in NOTES:
        print("NOTE:", n)
    if FAILS:
        for f in FAILS[:60]:
            print("FAIL:", f)
        print("audit_site: %d failure(s)" % len(FAILS))
        return 1
    print("audit_site: OK (%d pages, %d links, %d images, %d redirects)" % (len(pages), link_count, img_count, len(redirect_paths)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
