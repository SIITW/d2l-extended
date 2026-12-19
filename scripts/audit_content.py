#!/usr/bin/env python3
"""Content/structure audit for the d2l-extended repository.

Run from anywhere: python3 scripts/audit_content.py
Exits non-zero and prints FAIL lines when an invariant is violated.
Requires only the Python standard library.
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DOCS = REPO / "docs"
BT = chr(96)
FENCE_RE = re.compile(r"^\s*(\x60{3,}|~{3,})(.*)$")

FAILS: list[str] = []
NOTES: list[str] = []


def fail(msg: str) -> None:
    FAILS.append(msg)


def check(cond: bool, msg: str) -> bool:
    if not cond:
        fail(msg)
    return cond


def strip_front_fences(text: str):
    """Yield (line_no, line, in_code) for every line."""
    in_code = False
    for no, line in enumerate(text.splitlines(), 1):
        m = FENCE_RE.match(line)
        if m:
            yield no, line, True
            in_code = not in_code
            continue
        yield no, line, in_code


def md_files():
    for p in sorted(DOCS.rglob("*.md")):
        if "assets" in p.relative_to(DOCS).parts:
            continue
        yield p


def main() -> int:
    # ---- part map vs physical layout -------------------------------
    pm = json.loads((REPO / "scripts" / "part-map.json").read_text(encoding="utf-8"))
    parts = pm["parts"]
    check(len(parts) == 21, "part-map: expected 21 parts, got %d" % len(parts))
    seen_ch: list[int] = []
    for part in parts:
        slug = part["slug"]
        pdir = "part%02d-%s" % (part["part"], slug)
        check((DOCS / pdir).is_dir(), "missing part dir: " + pdir)
        seen_ch.extend(part["chapters"])
        phys = []
        if (DOCS / pdir).is_dir():
            for d in sorted((DOCS / pdir).glob("chapter*")):
                if d.is_dir():
                    m = re.match(r"chapter(\d+)$", d.name)
                    if m:
                        phys.append(int(m.group(1)))
                        check((d / "README.md").is_file(), "missing chapter README: %s/%s" % (pdir, d.name))
        check(phys == part["chapters"], "part %s chapters mismatch: map=%s physical=%s" % (pdir, part["chapters"], phys))
    check(seen_ch == list(range(1, 88)), "chapters 1..87 not contiguous/unique in part-map")
    extra_parts = sorted(d.name for d in DOCS.glob("part*") if d.is_dir() and not any(
        d.name == "part%02d-%s" % (p["part"], p["slug"]) for p in parts))
    check(not extra_parts, "extra part dirs: %s" % extra_parts)

    # ---- contents.md -------------------------------------------------
    contents = (DOCS / "contents.md").read_text(encoding="utf-8")
    unit_links = []
    cur_part = None
    chapters_in_contents: list[tuple[int, list[int]]] = []
    cur_chapters: list[int] = []
    cur_units: list[str] = []
    for line in contents.splitlines():
        m = re.match(r"^##\s+第\s*(\d+)\s*篇", line)
        if m:
            if cur_part is not None:
                chapters_in_contents.append((cur_part, cur_chapters))
            cur_part = int(m.group(1))
            cur_chapters = []
            continue
        m = re.match(r"^###\s+第\s*(\d+)\s*章", line)
        if m:
            cur_chapters.append(int(m.group(1)))
            continue
        m = re.match(r"^\s*-\s+\[([^\]]+)\]\(([^)#\s]+)(?:#[^)]*)?\)\s*$", line)
        if m:
            rel = m.group(2)
            unit_links.append(rel)
            if not (DOCS / rel).is_file():
                fail("contents.md link missing: " + rel)
    if cur_part is not None:
        chapters_in_contents.append((cur_part, cur_chapters))
    expect_parts = [(p["part"], p["chapters"]) for p in parts]
    check(chapters_in_contents == expect_parts, "contents.md chapters/parts differ from part-map")
    check(len(unit_links) == 1091, "contents.md unit links: expected 1091, got %d" % len(unit_links))
    check(len(set(unit_links)) == len(unit_links), "contents.md has duplicate unit links")
    # every chapter unit file referenced exactly once
    on_disk_units = set()
    for p in DOCS.glob("part*/chapter*/*.md"):
        if p.name != "README.md":
            on_disk_units.add(str(p.relative_to(DOCS)))
    missing_in_contents = sorted(on_disk_units - set(unit_links))
    extra_in_contents = sorted(set(unit_links) - on_disk_units)
    check(not missing_in_contents, "unit files not in contents.md: %d (%s)" % (len(missing_in_contents), missing_in_contents[:3]))
    check(not extra_in_contents, "contents.md links not unit files: %s" % extra_in_contents[:3])

    # ---- docs count / index table ------------------------------------
    all_md = list(md_files())
    check(len(all_md) == 1197, "docs markdown count: expected 1197, got %d" % len(all_md))
    idx = (DOCS / "index.md").read_text(encoding="utf-8")
    idx_nums = []
    for m in re.finditer(r"\[([^\]]+)\]\((part\d+-[^/]+/chapter(\d+)/README\.md)\)", idx):
        rel = m.group(2)
        num = int(m.group(3))
        if num not in idx_nums:
            idx_nums.append(num)
        check((DOCS / rel).is_file(), "index.md chapter link missing: " + rel)
    check(idx_nums == list(range(1, 88)), "index.md chapter links not 1..87 in order")

    # ---- markdown internal file links --------------------------------
    link_re = re.compile(r"!?\[[^\]]*\]\(\s*([^)\s]+)(?:\s+\"[^\"]*\")?\s*\)")
    n_links = 0
    for p in all_md:
        text = p.read_text(encoding="utf-8")
        for no, line, in_code in strip_front_fences(text):
            if in_code:
                continue
            line = re.sub(r"\$`[^`]*`\$", "", line)
            line = re.sub(r"`[^`]*`", "", line)
            line = re.sub(r"\$\$.*?\$\$", "", line)
            line = re.sub(r"\$[^\$]*\$", "", line)
            for m in link_re.finditer(line):
                t = m.group(1).strip("<>")
                if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", t) or t.startswith("#"):
                    continue
                target = t.split("#", 1)[0]
                if not target:
                    continue
                # markdown links inside docs: relative to the file's directory or site root
                rel = os.path.normpath(os.path.join(os.path.dirname(str(p.relative_to(DOCS))), target))
                if not (DOCS / rel).is_file():
                    fail("broken link %s:%d -> %s" % (p.relative_to(REPO), no, t))
                n_links += 1
    NOTES.append("markdown links checked: %d" % n_links)

    # ---- legacy paths ------------------------------------------------
    lp = json.loads((REPO / "scripts" / "legacy_paths.json").read_text(encoding="utf-8"))
    moves = lp["moves"]
    check(len(moves) == 816, "legacy_paths: expected 816 moves, got %d" % len(moves))
    for old, new in moves:
        check(not (DOCS / old).exists(), "legacy old path still exists: " + old)
        check((DOCS / new).is_file(), "legacy new path missing: " + new)

    # ---- longtable / allowbreak / inline code ------------------------
    longtable = 0
    allowbreak = 0
    bad_inline = []
    py_text_fences = []
    chapter_md = [p for p in all_md if p.relative_to(DOCS).parts[0].startswith("part")]
    for p in chapter_md:
        text = p.read_text(encoding="utf-8")
        if "\\allowbreak" in text:
            allowbreak += text.count("\\allowbreak")
    for p in all_md:
        text = p.read_text(encoding="utf-8")
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            if '<div class="longtable">' in line:
                longtable += 1
            fm = FENCE_RE.match(line)
            if fm and (line.lstrip().startswith("```") or line.lstrip().startswith("~~~")):
                marker = fm.group(1)
                info = fm.group(2).strip()
                body = []
                j = i + 1
                while j < len(lines) and not lines[j].lstrip().startswith(marker[:3]):
                    body.append(lines[j]); j += 1
                if (info.split()[0] if info else "") == "text":
                    txt = "\n".join(body).strip("\n")
                    if txt.strip() and len(body) <= 80 and max(len(x) for x in body) <= 400:
                        first = next((x.strip() for x in body if x.strip()), "")
                        if not re.match(r"^(tensor\(|array\(|\(tensor|\[|\{|\(|torch\.Size|device\(|Linear\(|Sequential\(|Text\(|PosixPath\()", first):
                            try:
                                ast.parse(txt)
                                ok = True
                            except Exception:
                                ok = False
                            if ok and any(re.match(r"(import |from \S+ import |def |class |for .* in .*:|if .*:|while |with |return |assert |print\(|[A-Za-z_][\w\.\[\], ]*=([^=]|$)|[A-Za-z_][\w\.]*\.[A-Za-z_]\w*\()", x.strip()) for x in body if x.strip()):
                                py_text_fences.append("%s:%d" % (p.relative_to(DOCS), i + 1))
                i = j + 1
                continue
            i += 1
        # inline code spans outside fences
        for no, line, in_code in strip_front_fences(text):
            if in_code:
                continue
            for code in re.findall(r"`([^`\n]+)`", line):
                if re.search(r"_\s|2em", code):
                    bad_inline.append("%s:%d: %s" % (p.relative_to(DOCS), no, code[:40]))
    check(longtable == 0, "longtable blocks remaining: %d" % longtable)
    check(allowbreak == 0, "\\allowbreak occurrences: %d" % allowbreak)
    check(not bad_inline, "broken inline code spans: %d (%s)" % (len(bad_inline), bad_inline[:3]))
    check(not py_text_fences, "python-looking text fences: %d (%s)" % (len(py_text_fences), py_text_fences[:5]))

    # ---- banned files / large files ----------------------------------
    banned_ext = {".tex", ".bib", ".sty", ".cls", ".aux", ".bbl", ".pdf", ".zip", ".7z", ".tar", ".gz"}
    skip_dirs = {".git", "site", "dist", "__pycache__", ".venv", ".venv-docs", ".d2lmd-work", "assets"}
    big = []
    banned = []
    for root, dirs, files in os.walk(REPO):
        rel_root = Path(root).relative_to(REPO)
        if any(part in skip_dirs or part.startswith(".venv") for part in rel_root.parts):
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".venv") and not (rel_root == Path("docs") and d == "assets")]
        for fn in files:
            fp = Path(root) / fn
            if fp.suffix.lower() in banned_ext:
                banned.append(str(fp.relative_to(REPO)))
            try:
                if fp.stat().st_size > 3 * 1024 * 1024:
                    big.append(str(fp.relative_to(REPO)))
            except OSError:
                pass
    check(not banned, "banned source/archive files present: %s" % banned[:5])
    check(not big, "files larger than 3MB: %s" % big[:5])
    check(not (DOCS / "en").exists() and not (REPO / "assets" / "en").exists() and not (REPO / "README.en.md").exists(),
          "removed English edition artefacts still present")

    # ---- unused assets -----------------------------------------------
    all_assets = set()
    for p in (REPO / "assets").rglob("*"):
        if p.is_file():
            all_assets.add(str(p.relative_to(REPO)))
    ref_text = ""
    for base in (DOCS, REPO / "notebooks", REPO):
        if base.is_file():
            ref_text += base.read_text(encoding="utf-8", errors="ignore")
        elif base.is_dir():
            for p in base.rglob("*"):
                if p.is_file() and p.suffix in (".md", ".json", ".ipynb", ".py", ".txt", ".yml"):
                    if any(x in p.parts for x in (".git", "site", "dist", "assets", ".venv")):
                        continue
                    ref_text += p.read_text(encoding="utf-8", errors="ignore")
    refs = set(re.findall(r"assets/[A-Za-z0-9_./\-]+\.(?:webp|png|svg|jpg|jpeg|gif)", ref_text))
    unused = sorted(all_assets - refs)
    check(not unused, "unreferenced assets: %d (%s)" % (len(unused), unused[:5]))

    # ---- notebooks ---------------------------------------------------
    nb_index = json.loads((REPO / "notebooks" / "index.json").read_text(encoding="utf-8"))
    tot = nb_index["totals"]
    check(tot.get("notebooks") == 87 and tot.get("parts") == 21, "notebooks index: unexpected totals %s" % tot)
    actual_code = actual_md = 0
    listed = 0
    for part in nb_index["parts"]:
        for ch in part["chapters"]:
            nb = REPO / "notebooks" / ch["notebook"]
            check(nb.is_file(), "notebook missing: " + ch["notebook"])
            listed += 1
            if nb.is_file():
                cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
                actual_code += sum(1 for c in cells if c["cell_type"] == "code")
                actual_md += sum(1 for c in cells if c["cell_type"] == "markdown")
    check(listed == 87, "notebooks listed in index: %d" % listed)
    check(actual_code == tot.get("code_cells") and actual_md == tot.get("markdown_cells"),
          "notebooks cell counts mismatch index: code=%d/%s md=%d/%s" % (actual_code, tot.get("code_cells"), actual_md, tot.get("markdown_cells")))
    on_disk_nbs = {str(p.relative_to(REPO / "notebooks")) for p in (REPO / "notebooks").glob("part*/chapter*.ipynb")}
    listed_nbs = {ch["notebook"] for part in nb_index["parts"] for ch in part["chapters"]}
    check(on_disk_nbs == listed_nbs, "notebook files on disk differ from index")
    NOTES.append("notebooks: %d chapters, %d code cells, %d markdown cells" % (listed, actual_code, actual_md))

    # ---- references / guides -----------------------------------------
    kg = json.loads((REPO / "references" / "knowledge-graph.json").read_text(encoding="utf-8"))
    lp_ref = json.loads((REPO / "references" / "learning-paths.json").read_text(encoding="utf-8"))
    cp = json.loads((REPO / "references" / "classic-papers.json").read_text(encoding="utf-8"))
    nodes = kg.get("nodes") if isinstance(kg, dict) else kg
    edges = kg.get("edges") if isinstance(kg, dict) else []
    check(len(nodes) == 87 and len(edges) == 201, "knowledge-graph: %d nodes / %d edges" % (len(nodes), len(edges)))
    routes = lp_ref.get("routes") if isinstance(lp_ref, dict) else lp_ref
    check(len(routes) == 7, "learning-paths: %d routes" % len(routes))
    papers = cp.get("papers") if isinstance(cp, dict) else cp
    check(len(papers) == 613, "classic-papers: %d entries" % len(papers))
    for name in (
        "getting-started.md",
        "labs-guide.md",
        "frontier-engineering.md",
        "frontier/context-engineering.md",
        "frontier/agent-harness-protocols.md",
        "frontier/agentic-rl-opd.md",
        "frontier/inference-and-finetuning.md",
        "frontier/fullstack-rag.md",
        "frontier/embodied-vla-toolchain.md",
        "learning-paths.md",
        "knowledge-graph.md",
        "architecture-index.md",
        "classic-papers.md",
        "math-cheatsheet.md",
        "errata.md",
        "downloads.md",
        "references.md",
        "robots.txt",
        "llms.txt",
    ):
        check((DOCS / name).is_file(), "missing docs page: " + name)
    robots = (DOCS / "robots.txt").read_text(encoding="utf-8")
    check("Sitemap: https://siitw.github.io/d2l-extended/sitemap.xml" in robots, "robots.txt missing sitemap line")

    # ---- GitHub chapter footers --------------------------------------
    footer_re = re.compile(
        r"^(?:\[(?:上一章|下一章)：[^\n]+?\]\([^\n]+?\)\s*·\s*)+(?:\[返回目录\]\([^)]+\)\s*·\s*)?\[文档首页\]\([^)]+\)\s*$"
    )
    bad_footers = []
    for p in sorted(DOCS.glob("part*/chapter*/*.md")):
        ch_num = int(re.search(r"chapter(\d+)/", str(p)).group(1))
        ls = p.read_text(encoding="utf-8").splitlines()
        last = next((l.strip() for l in reversed(ls) if l.strip()), "")
        if footer_re.match(last):
            mp = re.search(r"\[上一章：第\s*(\d+)\s*章", last)
            mn = re.search(r"\[下一章：第\s*(\d+)\s*章", last)
            if ch_num > 1 and (not mp or int(mp.group(1)) != ch_num - 1):
                bad_footers.append(str(p.relative_to(DOCS)))
            elif ch_num < 87 and (not mn or int(mn.group(1)) != ch_num + 1):
                bad_footers.append(str(p.relative_to(DOCS)))
    check(not bad_footers, "wrong chapter footer links: %d (%s)" % (len(bad_footers), bad_footers[:5]))

    # ---- runnable white-box labs -------------------------------------
    for lab_name in (
        "README.md",
        "01_mini_bpe_and_attention.py",
        "02_grpo_rlvr_verifier.py",
        "03_radix_kv_scheduler.py",
        "04_hybrid_rag_pipeline.py",
        "05_context_agent_harness.py",
        "06_lora_and_quantization.py",
        "07_opd_and_tool_rl_masking.py",
        "08_embodied_vla_control_loop.py",
    ):
        check((REPO / "labs" / lab_name).is_file(), "missing lab file: labs/" + lab_name)

    # ---- report ------------------------------------------------------
    for n in NOTES:
        print("NOTE:", n)
    if FAILS:
        for f in FAILS[:80]:
            print("FAIL:", f)
        print("audit_content: %d failure(s)" % len(FAILS))
        return 1
    print("audit_content: OK (21 parts, 87 chapters, %d docs, 1091 units, 816 redirects)" % len(all_md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
