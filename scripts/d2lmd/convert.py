"""Convert parsed units (LaTeX + placeholder markers) into GitHub Markdown."""
import os
import re
import subprocess
import json
import hashlib
import html as _html

from .texlib import ctrlseq, read_group, read_optional, skip_ws, find_env_end
from .number import split_rows, take_labels

B = "\\"
BT = chr(96)
TOKEN_RE = re.compile(r"DZPH(\d{5})")
DZL_MARKERS = {"DZLANCHOR", "DZLHEAD", "DZLPAIR", "DZLSPEC", "DZLTHMBEGIN", "DZLTHMEND",
                "DZLPROOFBEGIN", "DZLPROOFEND", "DZLDEEPSTART", "DZLDEEPEND",
                "DZLBOOKADDITION", "DZLBOOKADDITIONEND"}

MATH_INLINE_ENVS = {"equation", "align", "gather", "multline", "eqnarray", "alignat", "flalign",
                    "equation*", "align*", "gather*", "multline*", "eqnarray*", "alignat*", "flalign*",
                    "displaymath", "math"}


def anchor_id(key):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", key).strip("-")


_MATHML_RE = re.compile(r'<math\b([^>]*)>(.*?)</math>', flags=re.S)
_TEX_ANNOT_RE = re.compile(r'<annotation encoding="application/x-tex">(.*?)</annotation>', flags=re.S)


def mathml_to_tex(md):
    """Turn pandoc's MathML output back into $...$ / $$...$$ for MathJax."""
    def rep(m):
        attrs, body = m.group(1), m.group(2)
        am = _TEX_ANNOT_RE.search(body)
        if not am:
            return m.group(0)
        tex = _html.unescape(am.group(1)).strip()
        if 'display="block"' in attrs:
            return "$$\n" + tex + "\n$$"
        return "$" + tex + "$"
    return _MATHML_RE.sub(rep, md)


_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", flags=re.S)
_TR_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", flags=re.S)
_CELL_RE = re.compile(r"<(td|th)\b([^>]*)>(.*?)</\1>", flags=re.S)


def _cell_md(inner):
    s = inner
    s = re.sub(r"(?is)</p>\s*<p[^>]*>", "<br>", s)
    s = re.sub(r"(?is)<p[^>]*>", "", s)
    s = re.sub(r"(?is)</p>", "", s)
    s = re.sub(r"(?is)<br\s*/?>", "<br>", s)
    s = re.sub(r"\s*\n\s*", " ", s)
    s = re.sub(r"[ \t]+", " ", s).strip()
    return s.replace("|", "\\|")


def _simple_colspec(spec):
    """Reduce a LaTeX column specification to the matching number of `l` columns."""
    ncol = 0
    i = 0
    n = len(spec)
    while i < n:
        c = spec[i]
        if c in " \t\r\n|":
            i += 1
            continue
        if c in ">@<":
            j = skip_ws(spec, i + 1)
            if j < n and spec[j] == "{":
                _, i = read_group(spec, j)
                continue
            i += 1
            continue
        if c in "pmb":
            j = skip_ws(spec, i + 1)
            if j < n and spec[j] == "{":
                ncol += 1
                _, i = read_group(spec, j)
                continue
            ncol += 1
            i += 1
            continue
        if c == "*":
            j = skip_ws(spec, i + 1)
            if j < n and spec[j] == "{":
                num, k = read_group(spec, j)
                k2 = skip_ws(spec, k)
                if k2 < n and spec[k2] == "{":
                    sub, k3 = read_group(spec, k2)
                    try:
                        m = int(num.strip())
                    except Exception:
                        m = 1
                    ncol += m * len(_simple_colspec(sub))
                    i = k3
                    continue
            i += 1
            continue
        if c in "lcrLCRSX":
            ncol += 1
            i += 1
            continue
        i += 1
    return "l" * max(1, ncol)


def simplify_table_specs(s):
    """Rewrite tabular/tabularx/longtable preambles to plain `l` columns.

    pandoc mis-parses `>{...}p{...}` column specs and silently drops the first
    number of a cell; the column widths are meaningless in Markdown anyway.
    """
    names = ("tabular", "longtable", "tabularx", "tabular*", "longtable*")
    out = []
    i = 0
    while True:
        best = None
        for env in names:
            token = "\\begin{" + env + "}"
            k = s.find(token, i)
            if k >= 0 and (best is None or k < best[0]):
                best = (k, env)
        if best is None:
            out.append(s[i:])
            break
        k, env = best
        p = k + len("\\begin{" + env + "}")
        p2 = skip_ws(s, p)
        if p2 < len(s) and s[p2] == "[":
            _, p = read_optional(s, p2)
        if env in ("tabular*", "tabularx", "longtable*"):
            p2 = skip_ws(s, p)
            if p2 < len(s) and s[p2] == "{":
                _, p = read_group(s, p2)
        p2 = skip_ws(s, p)
        if p2 < len(s) and s[p2] == "{":
            spec, p3 = read_group(s, p2)
            out.append(s[i:p2])
            out.append("{" + _simple_colspec(spec) + "}")
            i = p3
        else:
            out.append(s[i:p])
            i = p
    return "".join(out)


def html_table_to_md(tbl):
    """Convert one HTML <table> (pandoc output) into a GFM pipe table.

    Cells with rowspan / colspan are expanded into an empty-filled grid; tables that
    contain block level markup or too many columns are returned unchanged.
    """
    cap = ""
    m = re.search(r"(?is)<caption\b[^>]*>(.*?)</caption>", tbl)
    if m:
        cap = _cell_md(m.group(1))
        tbl = tbl[:m.start()] + tbl[m.end():]
    rows = []
    for rm in _TR_RE.finditer(tbl):
        cells = []
        for cm in _CELL_RE.finditer(rm.group(1)):
            attrs = cm.group(2) or ""
            cs = re.search(r'colspan\s*=\s*"?(\d+)', attrs)
            rs = re.search(r'rowspan\s*=\s*"?(\d+)', attrs)
            cells.append((_cell_md(cm.group(3)),
                          int(cs.group(1)) if cs else 1,
                          int(rs.group(1)) if rs else 1))
        if cells:
            rows.append(cells)
    if not rows:
        return tbl
    occupied = {}
    maxr = 0
    maxc = 0
    for r, cells in enumerate(rows):
        col = 0
        for (md, cs, rs) in cells:
            while (r, col) in occupied:
                col += 1
            cs = max(1, min(cs, 12))
            rs = max(1, min(rs, 50))
            for dr in range(rs):
                for dc in range(cs):
                    occupied[(r + dr, col + dc)] = md if (dr == 0 and dc == 0) else ""
                    maxr = max(maxr, r + dr)
                    maxc = max(maxc, col + dc)
            col += cs
    ncols = maxc + 1
    if ncols > 14:
        return tbl
    for v in occupied.values():
        if re.search(r"<(?:ul|ol|li|pre|div|table|blockquote)\b", v):
            return tbl

    def rline(cells):
        return "| " + " | ".join(c if c else " " for c in cells) + " |"

    out = []
    if cap:
        out.append(cap)
        out.append("")
    out.append(rline([occupied.get((0, c), "") for c in range(ncols)]))
    out.append("|" + "|".join(["---"] * ncols) + "|")
    for r in range(1, maxr + 1):
        out.append(rline([occupied.get((r, c), "") for c in range(ncols)]))
    return "\n".join(out)



def run_pandoc(latex):
    p = subprocess.run(["pandoc", "-f", "latex", "-t", "gfm-tex_math_gfm", "--wrap=none"],
                       input=latex.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError("pandoc failed: " + p.stderr.decode("utf-8", "replace")[:400])
    return p.stdout.decode("utf-8")


def strip_paragraph(md):
    md = md.strip()
    if md.startswith("<p>") and md.endswith("</p>") and md.count("<p>") == 1:
        return md[3:-4].strip()
    return md


def relurl(target, from_file):
    """Relative URL from docs-relative markdown file to docs-relative target."""
    if not target or not from_file:
        return target
    a = from_file.split("/")[:-1]
    b = target.split("/")
    i = 0
    while i < len(a) and i < len(b) - 1 and a[i] == b[i]:
        i += 1
    rel = "/".join([".."] * (len(a) - i) + b[i:])
    return rel


class Renderer:
    def __init__(self, site):
        self.site = site

    # ------------------------------------------------------------------
    # tokens
    # ------------------------------------------------------------------
    def token(self, ctx, md, block=False):
        idx = len(ctx["tokens"])
        ctx["tokens"].append(md)
        t = "DZPH%05d" % idx
        if block:
            return "\n\n" + t + "\n\n"
        return t

    def resolve_tokens(self, md, ctx):
        toks = ctx["tokens"]
        for _ in range(10):
            if "DZPH" not in md:
                break
            def rep(m):
                i = int(m.group(1))
                return toks[i] if i < len(toks) else m.group(0)
            md = TOKEN_RE.sub(rep, md)
        return md

    def warn(self, kind, msg):
        self.site.warn(kind, msg)

    # ------------------------------------------------------------------
    # links / citations
    # ------------------------------------------------------------------
    def link(self, key, ctx, text=None, prefix="", suffix="", allow_missing_num=True):
        info = self.site.labels.get(key)
        anchor = anchor_id(key)
        if info:
            num = info.get("num")
            file = info.get("file")
        else:
            num = None
            file = None
        if text is None:
            text = num if num else key
        text = prefix + text + suffix
        if file:
            href = relurl(file, ctx["file"])
            if href == "":
                href = "#" + anchor
            else:
                href = href + "#" + anchor
            return "[" + text.replace("]", "\\]") + "](" + href + ")"
        self.warn("unresolved-ref", key)
        guess = None
        m = re.match(r"^(?:eq|fig|tab|sec|ex|lem|prop|thm):([0-9]+(?:\.[0-9]+)*)$", key)
        if m:
            guess = m.group(1)
        elif re.match(r"^ch:([0-9]+)$", key):
            guess = re.match(r"^ch:([0-9]+)$", key).group(1)
        if guess and text == key:
            text = guess
        return text

    def cite_md(self, keys, ctx, textual=False):
        parts = []
        for k in keys:
            k = k.strip()
            if not k:
                continue
            entry = self.site.bib.get(k)
            if not entry:
                self.warn("missing-bib", k)
                parts.append("[" + k + "]")
                continue
            from . import bib as bibmod
            label = bibmod.cite_entry(entry)
            href = relurl("docs/references.md", ctx["file"]) + "#bib-" + anchor_id(k)
            parts.append("[" + label + "](" + href + ")")
        if textual:
            return "; ".join(parts)
        return "(" + "; ".join(parts) + ")"

    def code_span(self, text):
        text = text.strip()
        if not text:
            return ""
        return BT + text + BT

    def texttt_code(self, raw):
        """Render the argument of \\texttt as a Markdown code span.

        Returns None when the argument still contains TeX markup that is not
        plain code (math, unknown commands); the caller then falls back to
        rendering the content as ordinary inline text.
        """
        t = raw
        t = t.replace("\\allowbreak", "")
        t = re.sub(r"\\textvisiblespace(?:\{\})?", " ", t)
        t = t.replace("\\{", "\x01").replace("\\}", "\x02")
        t = t.replace("\\textbackslash", "\x03")
        repl = (("\\textasciitilde", "~"),
                ("\\textasciicircum", "^"), ("\\textunderscore", "_"),
                ("\\textbar", "|"), ("\\textless", "<"), ("\\textgreater", ">"),
                ("\\textbraceleft", "{"), ("\\textbraceright", "}"),
                ("\\textquotesingle", "'"), ("\\textquotedbl", '"'))
        for k, v in repl:
            t = t.replace(k, v)
        t = re.sub(r"\\([_%#&$])", r"\1", t)
        t = t.replace("\\ ", " ")
        t = t.replace("{", "").replace("}", "")
        t = t.replace("\x01", "{").replace("\x02", "}")
        t = t.replace("~", " ")
        t = re.sub(r"\s+", " ", t).strip()
        if "\\" in t or "$" in t:
            return None
        t = t.replace("\x03", "\\")
        if not t:
            return ""
        runs = re.findall(r"`+", t)
        fence = BT
        if runs:
            fence = BT * (max(len(r) for r in runs) + 1)
        pad = ""
        if t.startswith(BT) or t.endswith(BT):
            pad = " "
        return fence + pad + t + pad + fence

    # ------------------------------------------------------------------
    # outside-math scanning
    # ------------------------------------------------------------------
    def map_nonmath(self, s, fn):
        out = []
        buf = []
        i = 0
        n = len(s)

        def flush():
            if buf:
                out.append(fn("".join(buf)))
                buf.clear()

        while i < n:
            c = s[i]
            if c == "$":
                if i > 0 and s[i - 1] == B:
                    buf.append(c)
                    i += 1
                    continue
                if s.startswith("$$", i):
                    k = s.find("$$", i + 2)
                    if k < 0:
                        k = n
                    flush()
                    out.append(s[i:k + 2] if k < n else s[i:])
                    i = (k + 2) if k < n else n
                    continue
                k = i + 1
                while k < n:
                    if s[k] == "$" and s[k - 1] != B:
                        break
                    k += 1
                if k < n:
                    flush()
                    out.append(s[i:k + 1])
                    i = k + 1
                    continue
                buf.append(c)
                i += 1
                continue
            if c == B and i + 1 < n and s[i + 1] in "[(":
                closer = "\\]" if s[i + 1] == "[" else "\\)"
                k = s.find(closer, i + 2)
                if k >= 0:
                    flush()
                    out.append(s[i:k + 2])
                    i = k + 2
                    continue
            buf.append(c)
            i += 1
        flush()
        return "".join(out)

    def scan_nonmath(self, seg, ctx):
        """Single pass over LaTeX: math regions stay verbatim, commands are handled.

        The pass must not split the string on "$" before the commands are read,
        otherwise a command whose argument contains math (a heading title, a
        glossary entry, ...) would be cut in half.
        """
        out = []
        i = 0
        n = len(seg)
        while i < n:
            c = seg[i]
            if c == "$":
                if i > 0 and seg[i - 1] == B:
                    out.append(c)
                    i += 1
                    continue
                if seg.startswith("$$", i):
                    k = seg.find("$$", i + 2)
                    if k < 0:
                        k = n
                    out.append(seg[i:k + 2] if k < n else seg[i:])
                    i = (k + 2) if k < n else n
                    continue
                k = i + 1
                while k < n:
                    if seg[k] == "$" and seg[k - 1] != B:
                        break
                    k += 1
                if k < n:
                    out.append(seg[i:k + 1])
                    i = k + 1
                    continue
                out.append(c)
                i += 1
                continue
            if c == B and i + 1 < n and seg[i + 1] in "[(":
                closer = "]" if seg[i + 1] == "[" else ")"
                k = seg.find(B + closer, i + 2)
                if k >= 0:
                    out.append(seg[i:k + 2])
                    i = k + 2
                    continue
            if c == B:
                name, j = ctrlseq(seg, i)
                glue = self._after_control_word(seg, i)
                if name in DZL_MARKERS:
                    txt, j2 = self.replace_marker(name, seg, j, i, ctx)
                    if glue and txt and not txt[0].isspace():
                        out.append(" ")
                    out.append(txt)
                    i = j2
                    continue
                res = self.inline_cmd(name, seg, j, i, ctx)
                if res is None:
                    out.append(B + name)
                    i = j
                else:
                    txt, j2 = res
                    if glue and txt and not txt[0].isspace():
                        out.append(" ")
                    out.append(txt)
                    i = j2
                continue
            out.append(c)
            i += 1
        return "".join(out)

    @staticmethod
    def _after_control_word(s, k):
        """True when position k directly follows the letters of a control word (\\item)."""
        j = k - 1
        if j < 0 or not (s[j].isalpha() or s[j] == "@"):
            return False
        while j >= 0 and (s[j].isalpha() or s[j] == "@"):
            j -= 1
        return j >= 0 and s[j] == B

    def _grp(self, s, p):
        return read_group(s, p)

    def inline_cmd(self, name, s, j, i, ctx):
        """Handle one control sequence outside math. Return (replacement, newpos) or None."""
        n = len(s)
        # ---- references ----
        if name in ("ref", "ref*"):
            p = j
            if p < n and s[p] == "*":
                p += 1
            a, p = read_group(s, p)
            return (self.token(ctx, self.link(a.strip(), ctx)), p)
        if name == "eqref":
            a, p = read_group(s, j)
            key = a.strip()
            info = self.site.labels.get(key)
            num = info.get("num") if info else None
            text = "(" + num + ")" if num else "(" + key + ")"
            return (self.token(ctx, self.link(key, ctx, text=text, allow_missing_num=False)), p)
        if name in ("pageref", "pageref*"):
            p = j
            if p < n and s[p] == "*":
                p += 1
            a, p = read_group(s, p)
            self.warn("pageref-dropped", a.strip())
            return ("", p)
        if name == "hyperref":
            lab, p = read_optional(s, j)
            if lab is None:
                a, p = read_group(s, j)
                return (self.token(ctx, self.link(a.strip(), ctx)), p)
            txt, p = read_group(s, p)
            inner = self.inline_md(txt, ctx)
            md = self.link(lab.strip(), ctx, text=inner, allow_missing_num=False)
            return (self.token(ctx, md), p)
        if name == "href":
            u, p = read_group(s, j)
            txt, p = read_group(s, p)
            inner = self.inline_md(txt, ctx)
            return (self.token(ctx, "[" + inner + "](" + u.strip() + ")"), p)
        if name == "url":
            u, p = read_group(s, j)
            u = u.strip()
            return (self.token(ctx, "[" + u + "](" + u + ")"), p)
        if name in ("nolinkurl", "path", "lmcode"):
            a, p = read_group(s, j)
            return (self.token(ctx, self.code_span(a)), p)
        if name == "verb":
            if j < n:
                d = s[j]
                k = s.find(d, j + 1)
                if k < 0:
                    k = n
                return (self.token(ctx, self.code_span(s[j + 1:k])), k + 1)
            return ("", j)
        # ---- citations ----
        if name in ("parencite", "textcite", "cite", "autocite", "citep", "citet", "Citep", "Citet"):
            p = j
            for _ in range(2):
                opt, p2 = read_optional(s, p)
                if opt is not None:
                    p = p2
            a, p = read_group(s, p)
            keys = a.split(",")
            textual = name in ("textcite", "citet", "Citet")
            return (self.token(ctx, self.cite_md(keys, ctx, textual=textual)), p)
        if name == "Bcite":
            a, p = read_group(s, j)
            return (self.token(ctx, self.cite_md(["bx-" + a.strip()], ctx)), p)
        if name == "BookCite":
            a, p = read_group(s, j)
            keys = [k.strip() for k in a.split(",") if k.strip()]
            return (self.token(ctx, "[" + ", ".join(keys) + "]"), p)
        if name == "DeepCite":
            a, p = read_group(s, j)
            keys = [k.strip() for k in a.split(",") if k.strip()]
            names = [self.site.deep_names.get(k, k) for k in keys]
            return (self.token(ctx, "[" + ", ".join(names) + "]"), p)
        # ---- custom cross references ----
        if name == "BookRef":
            a, p = read_group(s, j)
            key = "sec:" + a.strip()
            info = self.site.labels.get(key)
            num = info.get("num") if info else a.strip()
            return (self.token(ctx, self.link(key, ctx, text="第 " + str(num) + " 节")), p)
        if name == "BookChap":
            a, p = read_group(s, j)
            key = "ch:" + a.strip()
            info = self.site.labels.get(key)
            num = info.get("num") if info else a.strip()
            return (self.token(ctx, self.link(key, ctx, text="第 " + str(num) + " 章")), p)
        if name == "RouteSlice":
            a, p = read_group(s, j)
            key = "sec:" + a.strip()
            info = self.site.labels.get(key)
            num = info.get("num") if info else a.strip()
            return (self.token(ctx, self.link(key, ctx, text=str(num))), p)
        if name == "RouteNumber":
            a, p = read_group(s, j)
            key = "ch:" + a.strip()
            info = self.site.labels.get(key)
            num = info.get("num") if info else a.strip()
            return (self.token(ctx, self.link(key, ctx, text=str(num))), p)
        if name == "RoutePath":
            a, p = read_group(s, j)
            t, p = read_group(s, p)
            return (self.scan_nonmath(t, ctx), p)
        if name == "BXfuture":
            a, p = read_group(s, j)
            t, p = read_group(s, p)
            inner = self.scan_nonmath(t, ctx)
            return (self.token(ctx, self.link("sec:" + a.strip(), ctx, text=inner)), p)
        if name == "BXRoad":
            a, p = read_group(s, j)
            b, p = read_group(s, p)
            c, p = read_group(s, p)
            k1 = "sec:" + a.strip()
            k2 = "sec:" + b.strip()
            n1 = (self.site.labels.get(k1) or {}).get("num", a.strip())
            n2 = (self.site.labels.get(k2) or {}).get("num", b.strip())
            md = self.link(k1, ctx, text="回到第 " + str(n1) + " 节") + "　·　" + self.link(k2, ctx, text="续读第 " + str(n2) + " 节")
            return (self.token(ctx, md, block=True), p)
        if name == "BXReturn":
            a, p = read_group(s, j)
            b, p = read_group(s, p)
            k1 = "ch:" + a.strip()
            n1 = (self.site.labels.get(k1) or {}).get("num", a.strip())
            md = self.link(k1, ctx, text="回到专题 " + str(n1)) + "　·　" + self.link(b.strip(), ctx, text="接着读")
            return (self.token(ctx, md, block=True), p)
        if name == "BXHint":
            a, p = read_group(s, j)
            b, p = read_group(s, p)
            md = "**" + self.scan_nonmath(a, ctx) + "**　" + self.scan_nonmath(b, ctx)
            return (self.token(ctx, md, block=True), p)
        if name in ("BXStripeNav", "BXnav"):
            _, p = read_group(s, j)
            _, p = read_group(s, p)
            return ("", p)
        if name == "BXCloseRead":
            a, p = read_group(s, j)
            b, p = read_group(s, p)
            c, p = read_group(s, p)
            md = self.scan_nonmath(a, ctx) + "**" + self.scan_nonmath(b, ctx) + "**　" + self.scan_nonmath(c, ctx)
            return (self.token(ctx, md, block=True), p)
        if name == "Bsource":
            a, p = read_group(s, j)
            md = "> " + self.scan_nonmath(a, ctx).strip()
            return (self.token(ctx, md, block=True), p)
        if name == "BookEdition":
            a, p = read_group(s, j)
            t, p = read_group(s, p)
            md = "**文献版本**　" + self.scan_nonmath(t, ctx)
            return (self.token(ctx, md, block=True), p)
        if name == "BookDated":
            a, p = read_group(s, j)
            t, p = read_group(s, p)
            u, p = read_group(s, p)
            md = "**版本旁注**　" + self.scan_nonmath(t, ctx) + "　" + self.scan_nonmath(u, ctx)
            return (self.token(ctx, md, block=True), p)
        if name == "BookHistory":
            a, p = read_group(s, j)
            t, p = read_group(s, p)
            u, p = read_group(s, p)
            md = self.scan_nonmath(t, ctx) + "　" + self.scan_nonmath(u, ctx)
            return (self.token(ctx, md, block=True), p)
        if name == "BookCaveat":
            a, p = read_group(s, j)
            t, p = read_group(s, p)
            u, p = read_group(s, p)
            md = "**译校注**　" + self.scan_nonmath(t, ctx) + "　" + self.scan_nonmath(u, ctx)
            return (self.token(ctx, md, block=True), p)
        if name == "BXEdNote":
            a, p = read_group(s, j)
            t, p = read_group(s, p)
            md = "（编者注：" + self.scan_nonmath(t, ctx) + "）"
            return (self.token(ctx, md), p)
        if name == "label":
            a, p = read_group(s, j)
            return (self.token(ctx, '<a id="' + anchor_id(a.strip()) + '"></a>'), p)
        if name == "CourseExtraLine" or name == "csdef" or name == "addcontentsline":
            cnt = 3 if name == "addcontentsline" else 2
            p = j
            for _ in range(cnt):
                _, p = read_group(s, p)
            return ("", p)
        if name == "numberline":
            a, p = read_group(s, j)
            return (self.scan_nonmath(a, ctx), p)
        if name == "special":
            _, p = read_group(s, j)
            return ("", p)
        if name in ("XeTeXgenerateactualtext",):
            p = j
            m = re.match(r"\s*=\s*\d+", s[p:])
            if m:
                p += m.end()
            return ("", p)
        if name in ("chTwentyEllipsisCharClass", "chTwentyDevaFont", "chTwentyMathMono", "chTwentyWideCharClass",
                    "chEighteenMathMono"):
            return ("", j)
        if name == "sourcepageref":
            _, p = read_group(s, j)
            return ("", p)
        if name == "texorpdfstring":
            a, p = read_group(s, j)
            _, p = read_group(s, p)
            return (self.scan_nonmath(a, ctx), p)
        if name == "resizebox":
            _, p = read_group(s, j)
            _, p = read_group(s, p)
            t, p = read_group(s, p)
            return (self.scan_nonmath(t, ctx), p)
        if name in ("color", "hspace", "vspace", "hspace*", "vspace*", "phantom", "hphantom", "vphantom", "kern",
                    "fontsize", "Needspace", "needspace", "vskip", "hskip", "mkern", "mskip"):
            p = j
            opt, p2 = read_optional(s, p)
            if opt is not None and name in ("hspace", "vspace", "kern", "hspace*", "vspace*", "mkern", "mskip", "hskip", "vskip"):
                p = p2
            _, p = read_group(s, p)
            if name == "fontsize":
                _, p = read_group(s, p)
            return ("", p)
        if name == "textcolor":
            _, p = read_group(s, j)
            t, p = read_group(s, p)
            return (self.scan_nonmath(t, ctx), p)
        if name in ("quad",):
            return ("\u3000", j)
        if name in ("qquad",):
            return ("\u3000\u3000", j)
        if name == "enspace":
            return ("\u2009", j)
        if name == " ":
            return (" ", j)
        if name == "hbox" or name == "mbox":
            t, p = read_group(s, j)
            return (self.scan_nonmath(t, ctx), p)
        if name == "nolinebreak":
            opt, p2 = read_optional(s, j)
            if opt is not None:
                return ("", p2)
            return ("", j)
        if name in ("textbullet",):
            return ("•", j)
        if name == "L":
            return ("Ł", j)
        if name == "l":
            return ("ł", j)
        if name == "textbackslash":
            return ("\\", j)
        if name == "textasciitilde":
            return ("~", j)
        if name == "textasciicircum":
            return ("^", j)
        if name == "textunderscore":
            return ("\\_", j)
        if name in ("hyperlink",):
            _, p = read_group(s, j)
            t, p = read_group(s, p)
            return (self.scan_nonmath(t, ctx), p)
        if name in ("hypertarget",):
            a, p = read_group(s, j)
            t, p = read_group(s, p)
            return (self.token(ctx, '<a id="' + anchor_id(a.strip()) + '"></a>') + self.scan_nonmath(t, ctx), p)
        if name in ("makeatletter", "makeatother", "selectfont", "normalcolor", "protect"):
            return ("", j)
        if name in ("rmfamily", "sffamily", "ttfamily", "bfseries", "mdseries", "itshape", "slshape", "scshape",
                    "normalfont", "upshape", "em", "bf", "it", "rm", "sf", "tt", "tiny", "scriptsize", "footnotesize",
                    "small", "normalsize", "large", "Large", "LARGE", "huge", "Huge", "centering", "raggedright",
                    "raggedleft", "noindent", "indent", "par", "relax", "leavevmode", "ignorespaces", "nobreak",
                    "allowbreak", "hfill", "vfill", "bigskip", "medskip", "smallskip", "clearpage", "cleardoublepage",
                    "newpage", "FloatBarrier", "vspace", "vspace*", "hrule", "null", "sloppy", "fussy"):
            return ("", j)
        # ---- project level commands ----
        if name == "CourseStart":
            _, p = read_group(s, j)
            _, p = read_group(s, p)
            return ("", p)
        if name == "sourcepage":
            _, p = read_group(s, j)
            _, p = read_group(s, p)
            self.warn("sourcepage-dropped", "")
            return ("", p)
        if name == "DeepEntry":
            key, p = read_group(s, j)
            text, p = read_group(s, p)
            label = self.site.deep_names.get(key.strip(), key.strip())
            inner = self.inline_md(text, ctx)
            return (self.token(ctx, "- **[" + label + "]** " + inner), p)
        if name == "BookRefEntry":
            key, p = read_group(s, j)
            text, p = read_group(s, p)
            inner = self.inline_md(text, ctx)
            return (self.token(ctx, "- [" + key.strip() + "] " + inner), p)
        if name == "DeepCiteOne":
            a, p = read_group(s, j)
            return (self.token(ctx, self.site.deep_names.get(a.strip(), a.strip())), p)
        if name == "BookCiteOne":
            a, p = read_group(s, j)
            return (self.token(ctx, a.strip()), p)
        if name == "csuse":
            a, p = read_group(s, j)
            a = a.strip()
            if a.startswith("DeepName@"):
                a = self.site.deep_names.get(a[len("DeepName@"):], a)
            return (self.token(ctx, a), p)
        if name == "newterm":
            key, p = read_group(s, j)
            cn, p = read_group(s, p)
            en, p = read_group(s, p)
            md = "**" + self.inline_md(cn, ctx).strip() + "**（" + self.inline_md(en, ctx).strip() + "）"
            return (self.token(ctx, md), p)
        if name == "termcn":
            a, p = read_group(s, j)
            return (self.token(ctx, "**" + a.strip() + "**"), p)
        if name == "let":
            p = skip_ws(s, j)
            if p < n and s[p] == B:
                _n1, p = ctrlseq(s, p)
            if p < n and s[p] == "=":
                p += 1
            p = skip_ws(s, p)
            if p < n and s[p] == B:
                _n2, p = ctrlseq(s, p)
            elif p < n and s[p] not in ("}", "\n", " "):
                p += 1
            return ("", p)
        if name in ("setlength", "xeCJKDeclareCharClass"):
            _g, p = read_group(s, j)
            _g, p = read_group(s, p)
            return ("", p)
        if name in ("newlength", "addvspace", "needspace", "Needspace", "setlist",
                    "fvset", "theoremstyle"):
            _g, p = read_group(s, j)
            return ("", p)
        if name == "pgfmathsetmacro":
            p = skip_ws(s, j)
            _nm, p = ctrlseq(s, p)
            _g, p = read_group(s, p)
            return ("", p)
        if name == "qedsymbol":
            return ("□", j)
        if name == "thefigure" or name == "theHfigure":
            return (self.token(ctx, "图"), j)
        if name == "thetable" or name == "theHtable":
            return (self.token(ctx, "表"), j)
        if name == "theequation" or name == "theHequation":
            return (self.token(ctx, "式"), j)
        if name in ("textit", "emph", "textsl"):
            t, p = read_group(s, j)
            inner = self.scan_nonmath(t, ctx).strip()
            if not inner:
                return ("", p)
            return (self.token(ctx, "*" + inner + "*"), p)
        if name == "textbf":
            t, p = read_group(s, j)
            inner = self.scan_nonmath(t, ctx).strip()
            if not inner:
                return ("", p)
            return (self.token(ctx, "**" + inner + "**"), p)
        if name == "texttt":
            raw, p = read_group(s, j)
            code = self.texttt_code(raw)
            if code is not None:
                return (self.token(ctx, code), p)
            return (self.token(ctx, self.inline_md(raw, ctx)), p)
        if name in ("textsf", "textup", "textrm", "textmd", "textsc",
                    "textnormal", "text"):
            return ("", j)
        if name in ("phantomsection", "arraystretch", "labelenumii", "labelenumi", "labelenumiii",
                    "termfont", "CourseBack", "BookTheme", "BookThemeLine", "CSHead", "CSGroup",
                    "CSLine", "CourseLine", "CourseBand", "MTCurrentSourcePhysical",
                    "MTCurrentSourcePrinted", "sourcepageinline", "sourcepart", "BXiGo", "BXiItem",
                    "BXiBlock", "BXiEnd", "BXiKind", "BookBibScope", "BookAdded", "FloatBarrier",
                    "Needspace", "needspace", "phantomsection"):
            return ("", j)
        if name in ("code",):
            return None
        return None

    @staticmethod
    def merge_adjacent_math(s):
        """Join two inline math segments that lost the command between them.

        `$a=$\\sourcepageinline{..}{..}$b$` used to leave `$a=$$b$`, which
        MathJax reads as the start of display math.
        """
        return re.sub(r"\$([^$\n]+?)\$\$([^$\n]+?)\$", r"$\1\2$", s)

    def preprocess_pass(self, s, ctx):
        s = self.scan_nonmath(s, ctx)
        return self.merge_adjacent_math(s)

    # ------------------------------------------------------------------
    # structural markers (already produced by the numbering pass)
    # ------------------------------------------------------------------
    def extract_markers(self, s, ctx):
        r"""Replace every structural marker (\DZL...) by a token.

        The markers carry LaTeX of their own (a heading title may contain math), so
        they must be pulled out *before* the math aware splitting happens.
        """
        out = []
        i = 0
        n = len(s)
        while i < n:
            k = s.find(B + "DZL", i)
            if k < 0:
                out.append(s[i:])
                break
            if k > 0 and s[k - 1] == B:
                out.append(s[i:k + 1])
                i = k + 1
                continue
            out.append(s[i:k])
            name, j = ctrlseq(s, k)
            if name not in DZL_MARKERS:
                out.append(B + name)
                i = j
                continue
            txt, p = self.replace_marker(name, s, j, k, ctx)
            if txt and not txt[0].isspace() and self._after_control_word(s, k):
                out.append(" ")
            out.append(txt)
            i = p
        return "".join(out)

    def replace_markers(self, s, ctx):
        out = []
        i = 0
        n = len(s)
        while i < n:
            if s[i] != B:
                j = s.find(B, i)
                if j < 0:
                    j = n
                out.append(s[i:j])
                i = j
                continue
            name, j = ctrlseq(s, i)
            txt, i = self.replace_marker(name, s, j, i, ctx)
            out.append(txt)
        return "".join(out)

    def replace_marker(self, name, s, j, i, ctx):
        """Handle one structural marker; return (replacement_text, new_position)."""
        if name == "DZLANCHOR":
            a, p = read_group(s, j)
            return (self.token(ctx, '<a id="' + anchor_id(a.strip()) + '"></a>'), p)
        if name == "DZLHEAD":
            lvl, p = read_group(s, j)
            num, p = read_group(s, p)
            title, p = read_group(s, p)
            title_md = self.inline_md(title.strip(), ctx)
            level = {"3": "##", "4": "###", "5": "####"}.get(lvl.strip(), "##")
            numpart = (num.strip() + "\u3000") if num.strip() else ""
            md = "\n\n" + level + " " + numpart + title_md + "\n\n"
            return (self.token(ctx, md, block=True), p)
        if name == "DZLPAIR":
            cnt, p = read_group(s, j)
            tgt, p = read_group(s, p)
            md = self.link(tgt.strip(), ctx, text="**" + cnt.strip() + ".**", allow_missing_num=False)
            return (self.token(ctx, md), p)
        if name == "DZLSPEC":
            a, p = read_group(s, j)
            sid = int(a.strip())
            md = self.render_spec(sid, ctx)
            return (self.token(ctx, md, block=True), p)
        if name == "DZLTHMBEGIN":
            t, p = read_group(s, j)
            num, p = read_group(s, p)
            head = "**" + t.strip() + (" " + num.strip() if num.strip() else "") + ".**\u3000"
            return (self.token(ctx, "\n\n" + head, block=True), p)
        if name == "DZLTHMEND":
            return ("", j)
        if name == "DZLPROOFBEGIN":
            a, p = read_group(s, j)
            return (self.token(ctx, "\n\n**证明.**\u3000", block=True), p)
        if name == "DZLPROOFEND":
            return (self.token(ctx, "\u3000□\n\n", block=True), j)
        if name == "DZLDEEPSTART":
            a, p = read_group(s, j)
            return (self.token(ctx, "\n\n---\n\n", block=True), p)
        if name == "DZLDEEPEND":
            return (self.token(ctx, "", block=True), j)
        if name == "DZLBOOKADDITION":
            a, p = read_group(s, j)
            return (self.token(ctx, "\n\n---\n\n", block=True), p)
        if name == "DZLBOOKADDITIONEND":
            return (self.token(ctx, "", block=True), j)
        return (B + name, j)

    # ------------------------------------------------------------------
    # tikz / graphics
    # ------------------------------------------------------------------
    def extract_tikz(self, s, ctx):
        out = []
        i = 0
        n = len(s)
        while i < n:
            k = s.find(B + "begin{tikzpicture}", i)
            if k < 0:
                out.append(s[i:])
                break
            if k > 0 and s[k - 1] == B:
                out.append(s[i:k + 1])
                i = k + 1
                continue
            out.append(s[i:k])
            body, endp = find_env_end(s, k + len(B + "begin{tikzpicture}"), "tikzpicture")
            code = s[k:endp]
            h = hashlib.sha1(code.encode("utf-8")).hexdigest()[:12]
            svg = self.site.tikz.get(h)
            chno = ctx["chapter"]["ch"]
            if svg:
                url = relurl(svg, ctx["file"])
                md = "![TikZ 图](" + url + ")"
            else:
                self.warn("tikz-unrendered", "ch%02d:%s" % (chno, h))
                self.site.tikz_failed.add(h)
                md = "**图（TikZ 矢量图未能渲染，已省略）**"
            out.append(self.token(ctx, "\n\n" + md + "\n\n", block=True))
            i = endp
        return "".join(out)

    def extract_graphics(self, s, ctx):
        out = []
        i = 0
        n = len(s)
        while i < n:
            if s[i] != B:
                j = s.find(B, i)
                if j < 0:
                    j = n
                out.append(s[i:j])
                i = j
                continue
            name, j = ctrlseq(s, i)
            if name == "includegraphics":
                p = j
                opt, p2 = read_optional(s, p)
                if opt is not None:
                    p = p2
                fn, p = read_group(s, p)
                md = self.img_tag(fn.strip(), opt or "", ctx)
                out.append(self.token(ctx, md))
                i = p
                continue
            out.append(B + name)
            i = j
        return "".join(out)

    def img_tag(self, fn, opt, ctx):
        chno = ctx["chapter"]["ch"]
        asset = self.site.asset_for(fn, chno)
        if not asset:
            self.warn("missing-image", fn)
            return "<!-- missing image: " + fn + " -->"
        url = relurl(asset, ctx["file"])
        w = None
        m = re.search(r"width\s*=\s*([0-9.]+)\s*\\linewidth", opt)
        if m:
            w = int(round(float(m.group(1)) * 100))
        m = re.search(r"width\s*=\s*([0-9.]+)\s*cm", opt)
        if m and w is None:
            w = int(round(float(m.group(1)) * 38))
        return "![插图](" + url + ")"

    # ------------------------------------------------------------------
    # layout cleanup + pandoc
    # ------------------------------------------------------------------
    def strip_layout(self, s):
        def clean(seg):
            for _ in range(4):
                seg = re.sub(re.escape(B) + r"begin\{minipage\}(\[[^\]]*\])?\{[^{}]*(\{[^{}]*\}[^{}]*)*\}", "", seg)
            seg = seg.replace(B + "end{minipage}", "")
            for env in ("center", "sloppypar", "samepage", "flushleft", "flushright"):
                seg = seg.replace(B + "begin{" + env + "}", "")
                seg = seg.replace(B + "end{" + env + "}", "")
            seg = seg.replace(B + "begin{multicols}{2}", "").replace(B + "end{multicols}", "")
            seg = seg.replace(B + "begin{quotation}", B + "begin{quote}").replace(B + "end{quotation}", B + "end{quote}")
            seg = seg.replace("~", "\u00a0")
            seg = re.sub(re.escape(B) + r"(centering|raggedright|raggedleft|par|relax|noindent|indent|smallskip|medskip|bigskip|hfill|vfill|allowbreak|nobreak|leavevmode|ignorespaces|clearpage)(?![A-Za-z])", "", seg)
            seg = re.sub(r"[ \t]+\n", "\n", seg)
            seg = re.sub(r"\n{3,}", "\n\n", seg)
            return seg
        return self.map_nonmath(s, clean)

    def to_markdown(self, latex):
        md = run_pandoc(latex)
        md = re.sub(r'<span class="sans-serif">(.*?)</span>', r"\1", md, flags=re.S)
        md = re.sub(r'<span class="[a-z-]+">(.*?)</span>', r"\1", md, flags=re.S)
        md = md.replace("</div>\n", "\n")
        md = re.sub(r'<div class="(center|quote)">\n*', "", md)
        md = mathml_to_tex(md)
        md = _TABLE_RE.sub(lambda m: html_table_to_md(m.group(0)), md)
        md = re.sub(r"\n{3,}", "\n\n", md)
        return md.strip()

    def inline_md(self, latex, ctx):
        c2 = {"file": ctx["file"], "chapter": ctx["chapter"], "tokens": []}
        s = self.extract_markers(latex, c2)
        s = self.extract_tikz(s, c2)
        s = self.extract_graphics(s, c2)
        s = self.preprocess_pass(s, c2)
        s = self.strip_layout(s)
        md = self.to_markdown(s)
        md = self.resolve_tokens(md, c2)
        return strip_paragraph(md)

    def render_fragment(self, raw, ctx):
        s = self.extract_markers(raw, ctx)
        s = self.extract_tikz(s, ctx)
        s = self.extract_graphics(s, ctx)
        s = self.preprocess_pass(s, ctx)
        s = self.strip_layout(s)
        md = self.to_markdown(s)
        md = self.resolve_tokens(md, ctx)
        return md.strip()

    # ------------------------------------------------------------------
    # specs: math / code / figure / table
    # ------------------------------------------------------------------
    def render_spec(self, sid, ctx):
        spec = ctx["chapter"]["specs"][sid]
        t = spec["type"]
        if t == "math":
            return self.render_math(spec)
        if t == "code":
            return self.render_code(spec, ctx)
        return self.render_float(spec, ctx)

    def render_math(self, spec):
        rows = spec["rows"]
        anchors = []
        for r in rows:
            for k in r.get("labelkeys", []):
                a = '<a id="' + anchor_id(k) + '"></a>'
                if a not in anchors:
                    anchors.append(a)
        env = spec["env"]
        base = env[:-1] if env.endswith("*") else env
        if base == "equation" or env in ("displaymath", "math", "["):
            tex = rows[0]["tex"].strip() if rows else ""
            tag = rows[0].get("tag") if rows else None
            if tag:
                body = "$$\n" + tex + "\n" + B + "tag{" + tag + "}\n$$"
            else:
                body = "$$\n" + tex + "\n$$"
        else:
            envname = {"gather": "gathered", "gather*": "gathered", "multline": "gathered", "multline*": "gathered"}.get(env, "aligned")
            lines = []
            for r in rows:
                t = r["tex"].strip()
                if not t:
                    continue
                if r.get("tag"):
                    t = t + " " + B + "tag{" + r["tag"] + "}"
                lines.append(t)
            if not lines:
                return ""
            body = "$$\n" + B + "begin{" + envname + "}\n" + "\\\\\n".join(lines) + "\n" + B + "end{" + envname + "}\n$$"
        head = "\n".join(anchors)
        return (head + "\n\n" if head else "") + body

    @staticmethod
    def guess_lang(text, env="", opt=""):
        m = re.search(r"language\s*=\s*\[?\s*([A-Za-z+#]+)", opt or "")
        if m:
            lang = m.group(1).lower()
            return {"python": "python", "py": "python", "r": "r", "julia": "julia", "bash": "bash",
                    "sh": "bash", "c": "c", "cpp": "cpp", "java": "java", "matlab": "matlab", "tex": "latex",
                    "latex": "latex", "text": "text", "plain": "text", "sql": "sql"}.get(lang, lang)
        if env == "DeepCode":
            return "python"
        lines = [l for l in text.split("\n") if l.strip()]
        if not lines:
            return "text"
        # Printed outputs (tensor(...), repr of layers/plots, paths) are not code.
        if re.match(r"(tensor\(|array\(|\(tensor|\[|\{|\(|torch\.Size|device\(|Linear\(|Sequential\(|Text\(|PosixPath\()", lines[0].strip()):
            return "text"
        pyish = 0
        for l in lines[:40]:
            s = l.strip()
            if re.match(r"(import |from \S+ import |def |class |for .* in |if .*:|print\(|return |with |elif |else:|while |assert )", s):
                pyish += 1
            elif re.search(r"(torch\.|np\.|\.shape|\.sum\(|=\s*\[|=\s*\{|f\"|#\s)", s):
                pyish += 1
            elif re.match(r"[A-Za-z_][\w\.\[\], ]*=([^=]|$)", s) or re.match(r"[A-Za-z_][\w\.]*\.[A-Za-z_]\w*\(", s):
                pyish += 1
        if pyish >= max(1, len(lines[:40]) // 6):
            return "python"
        return "text"

    def render_code(self, spec, ctx):
        if spec.get("body") is not None:
            text = spec["body"]
            src = spec.get("env", "")
        else:
            fn = spec.get("file", "")
            text = self.site.read_text(fn)
            src = fn
            if text is None:
                self.warn("missing-code-file", fn)
                return "<!-- missing code file: " + fn + " -->"
            if spec.get("first") is not None:
                try:
                    a = int(spec["first"]) - 1
                    b = int(spec["last"])
                    text = "\n".join(text.split("\n")[a:b])
                except Exception:
                    pass
        text = text.replace("\r\n", "\n").strip("\n")
        lang = self.guess_lang(text, spec.get("env", ""), spec.get("opt", ""))
        if src.endswith(".py"):
            lang = "python"
        fence = BT * 3
        if fence in text:
            fence = "~" * 3
        return fence + lang + "\n" + text + "\n" + fence

    def render_float(self, spec, ctx):
        is_table = spec.get("captype") == "table" or spec["type"] == "table"
        num = spec.get("num")
        caption = spec.get("caption")
        labels = spec.get("labels") or []
        anchors = "\n".join('<a id="' + anchor_id(k) + '"></a>' for k in labels)
        cap_md = self.inline_md(caption, ctx) if caption else ""
        parts = []
        if anchors:
            parts.append(anchors)
        if is_table:
            content = re.sub(r"^\s*\[[^\]]*\]", "", spec["content"])
            content = simplify_table_specs(content)
            content = self.extract_tikz(content, ctx)
            content = self.extract_graphics(content, ctx)
            tc = self.preprocess_pass(content, ctx)
            tc = self.strip_layout(tc)
            md = self.to_markdown(tc)
            md = self.resolve_tokens(md, ctx)
            if not md.strip():
                self.warn("empty-table", str(spec.get("id")))
                md = ""
            parts.append(md.strip())
            if cap_md:
                lab = ("**表 " + num + "**\u3000") if num else ""
                parts.append(lab + cap_md)
            return "\n\n".join(p for p in parts if p.strip())
        else:
            inner = self.render_fragment(re.sub(r"^\s*\[[^\]]*\]", "", spec["content"]), ctx)
            inner = inner.strip()
            parts.append(inner)
            if cap_md:
                lab = ("**图 " + num + "**\u3000") if num else ""
                parts.append(lab + cap_md)
            return "\n\n".join(p for p in parts if p.strip())
