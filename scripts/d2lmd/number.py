"""Structural pass: split an expanded chapter into readable units, simulate the
LaTeX counters, and replace every numbered block by a placeholder object."""
import re
from .texlib import ctrlseq, read_group, read_optional, skip_ws, find_env_end

B = "\\"

MATH_NUMBERED = {"equation", "align", "gather", "multline", "eqnarray", "alignat", "flalign"}
MATH_STAR = {e + "*" for e in MATH_NUMBERED} | {"displaymath", "equation*", "math"}
THEOREM_ENVS = ("definition", "lemma", "theorem", "corollary", "proposition", "remark", "example", "problem")
THEOREM_NAMES = {"definition": "定义", "lemma": "引理", "theorem": "定理", "corollary": "推论",
                 "proposition": "命题", "remark": "注", "example": "例", "problem": "问题"}
CODE_ENVS = {"lstlisting", "DeepCode", "Verbatim", "Verbatim*", "verbatim", "BVerbatim", "LVerbatim"}


def alph(n):
    if 1 <= n <= 26:
        return chr(ord("A") + n - 1)
    return str(n)


def split_rows(body):
    """Split an align-like body at top-level \\\\ row separators."""
    rows = []
    buf = []
    i = 0
    n = len(body)
    brace = 0
    envd = 0
    while i < n:
        c = body[i]
        if c == B:
            name, j = ctrlseq(body, i)
            if name == "begin":
                envd += 1
            elif name == "end":
                envd -= 1
            elif name == "\\":
                # row separator?
                k = j
                if k < n and body[k] == "*":
                    k += 1
                if brace == 0 and envd == 0:
                    rows.append("".join(buf))
                    buf = []
                    # skip optional spacing arg [..]
                    p = k
                    while p < n and body[p] in " \t":
                        p += 1
                    if p < n and body[p] == "[":
                        q = body.find("]", p)
                        if q > 0:
                            k = q + 1
                    i = k
                    continue
                buf.append(body[i:j])
                i = j
                continue
            buf.append(body[i:j])
            i = j
            continue
        if c == "{":
            brace += 1
        elif c == "}":
            brace = max(0, brace - 1)
        buf.append(c)
        i += 1
    rows.append("".join(buf))
    return rows


def take_labels(s):
    """Remove all \\label{..} from s. Returns (s without labels, [keys])."""
    keys = []
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == B:
            name, j = ctrlseq(s, i)
            if name == "label":
                a, j2 = read_group(s, j)
                keys.append(a.strip())
                i = j2
                continue
            out.append(s[i:j])
            i = j
            continue
        out.append(s[i])
        i += 1
    return ("".join(out), keys)


def find_top_command(s, cmd):
    r"""Find a top-level (env depth 0) command \cmd and return (arg, start, end)."""
    i = 0
    n = len(s)
    envd = 0
    while i < n:
        if s[i] == B:
            name, j = ctrlseq(s, i)
            if name == "begin":
                envd += 1
            elif name == "end":
                envd -= 1
            elif name == cmd and envd == 0:
                p = skip_ws(s, j)
                if p < n and s[p] == "*":
                    p += 1
                opt, p2 = read_optional(s, p)
                if opt is not None:
                    p = p2
                grp, p3 = read_group(s, p)
                return grp, i, p3
            i = j
        else:
            i += 1
    return None


def strip_notag(s):
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == B:
            name, j = ctrlseq(s, i)
            if name in ("notag", "nonumber"):
                i = j
                continue
            out.append(s[i:j])
            i = j
            continue
        out.append(s[i])
        i += 1
    return "".join(out)


def take_tag(s):
    """Remove a top-level \tag{X} or \tag*{X}; return (clean, tag or None)."""
    i = 0
    n = len(s)
    brace = 0
    envd = 0
    while i < n:
        if s[i] == B:
            name, j = ctrlseq(s, i)
            if name == "begin":
                envd += 1
            elif name == "end":
                envd -= 1
            elif name == "tag" and brace == 0 and envd == 0:
                p = skip_ws(s, j)
                if p < n and s[p] == "*":
                    p += 1
                grp, p3 = read_group(s, p)
                return s[:i] + s[p3:], grp.strip()
            i = j
        else:
            if s[i] == "{":
                brace += 1
            elif s[i] == "}":
                brace -= 1
            i += 1
    return s, None


class ChapterParser:
    def __init__(self, ch_no, text, theorems=None):
        self.ch = ch_no
        self.s = text
        self.n = len(text)
        self.theorems = theorems or {}
        self.units = []
        self.specs = {}
        self.spec_n = 0
        self.labels = {}      # key -> dict(num, unit, kind)
        self.warnings = []
        self.buf = []
        self.cur = None
        # counters
        self.chapter = ch_no
        self.section = 0
        self.subsection = 0
        self.subsubsection = 0
        self.equation = 0
        self.figure = 0
        self.table = 0
        self.deepF = self.deepT = self.deepE = 0
        self.in_deep = None
        self.deep_prefix = None
        self.in_ext = None
        self.ext_stack = []
        self.course_counts = {}
        self.thm = {k: 0 for k in THEOREM_ENVS}
        self.paragraph = 0
        self.list_stack = []
        self.current_ref = None
        self.book_add_prefix = None
        self._deep_saved = None
        self.cur_kind_ref = None

    # ---------------- buffer / units ----------------
    def append(self, t):
        self.buf.append(t)

    def start_unit(self, kind, num=None, title=None, extra=None):
        self.finish_unit()
        self.cur = {"kind": kind, "num": num, "title": title, "extra": extra or {}, "labels": []}
        self.buf = []

    def finish_unit(self):
        if self.cur is not None:
            content = "".join(self.buf)
            self.cur["content"] = content
            self.units.append(self.cur)
            self.cur = None
            self.buf = []

    def add_spec(self, d):
        self.spec_n += 1
        sid = self.spec_n
        d["id"] = sid
        self.specs[sid] = d
        self.append("\\DZLSPEC{%d}" % sid)

    def anchor(self, key):
        self.append("\\DZLANCHOR{%s}" % key)

    def register_label(self, key, num=None, kind=None, anchor_only=False):
        if key not in self.labels:
            self.labels[key] = {"num": num, "unit": len(self.units) if self.cur is None else len(self.units),
                                "kind": kind}
            if num is None and not anchor_only:
                pass
        else:
            if self.labels[key]["num"] is None and num is not None:
                self.labels[key]["num"] = num
        if self.cur is not None:
            self.cur["labels"].append(key)

    # ---------------- number formats ----------------
    def ext_or_ch(self):
        if self.in_ext:
            return self.in_ext
        return str(self.chapter)

    def eq_str(self):
        if getattr(self, "book_add_prefix", None):
            return "%s%d" % (self.book_add_prefix, self.equation)
        if self.in_deep is not None:
            return "%s.S%d" % (self.chapter, self.equation)
        return "%s.%d" % (self.ext_or_ch(), self.equation)

    def fig_str(self, kind="figure"):
        cnt = self.figure if kind == "figure" else self.table
        if getattr(self, "book_add_prefix", None):
            return "%s%d" % (self.book_add_prefix, cnt)
        if self.in_deep is not None:
            return "%s.S%d" % (self.chapter, cnt)
        return "%s.%d" % (self.ext_or_ch(), cnt)

    def sec_prefix(self):
        if self.in_ext:
            return "%s.%d" % (self.in_ext, self.subsection)
        return "%s.%d.%d" % (self.chapter, self.section, self.subsection)

    def course_new_id(self, parent):
        self.course_counts[parent] = self.course_counts.get(parent, 0) + 1
        return "%s.%s" % (parent, alph(self.course_counts[parent]))

    # ---------------- main loop ----------------
    def parse(self):
        s = self.s
        n = self.n
        i = 0
        while i < n:
            c = s[i]
            if c != B:
                j = s.find(B, i)
                if j < 0:
                    j = n
                self.append(s[i:j])
                i = j
                continue
            name, j = ctrlseq(s, i)
            i = self.dispatch(name, j, s, i)
        self.finish_unit()

    def dispatch(self, name, j, s, i):
        n = self.n
        # ---------- structural headings ----------
        if name == "chapter":
            p = j
            opt, p2 = read_optional(s, p)
            if opt is not None:
                p = p2
            title, p = read_group(s, p)
            self.start_unit("front", num=str(self.ch), title=title.strip())
            self.section = self.subsection = self.subsubsection = 0
            self.equation = self.figure = self.table = 0
            self.deepF = self.deepT = self.deepE = 0
            self.thm = {k: 0 for k in THEOREM_ENVS}
            self.paragraph = 0
            self.course_counts = {}
            self.current_ref = (str(self.ch), "chapter")
            return p
        if name == "section":
            p = j
            opt, p2 = read_optional(s, p)
            if opt is not None:
                p = p2
            title, p = read_group(s, p)
            if self.in_ext:
                # numbered subsection inside an ext (safety)
                return p
            self.section += 1
            self.subsection = 0
            self.subsubsection = 0
            self.thm = {k: 0 for k in THEOREM_ENVS}
            num = "%d.%d" % (self.chapter, self.section)
            self.start_unit("section", num=num, title=title.strip())
            self.current_ref = (num, "section")
            return p
        if name == "subsection":
            p = skip_ws(s, j)
            if p < n and s[p] == "*":
                p += 1
            opt, p2 = read_optional(s, p)
            if opt is not None:
                p = p2
            title, p = read_group(s, p)
            if self.in_ext:
                self.subsection += 1
                self.subsubsection = 0
                self.thm = {k: 0 for k in THEOREM_ENVS}
                num = "%s.%d" % (self.in_ext, self.subsection)
                self.start_unit("extsub", num=num, title=title.strip())
                self.current_ref = (num, "section")
                return p
            self.subsection += 1
            self.subsubsection = 0
            num = "%d.%d.%d" % (self.chapter, self.section, self.subsection)
            self.append("\\DZLHEAD{3}{%s}{%s}" % (num, title.strip()))
            self.current_ref = (num, "subsection")
            return p
        if name == "subsubsection":
            p = skip_ws(s, j)
            if p < n and s[p] == "*":
                p += 1
            opt, p2 = read_optional(s, p)
            if opt is not None:
                p = p2
            title, p = read_group(s, p)
            self.subsubsection += 1
            if self.in_ext:
                num = "%s.%d.%d" % (self.in_ext, self.subsection, self.subsubsection)
            else:
                num = "%d.%d.%d.%d" % (self.chapter, self.section, self.subsection, self.subsubsection)
            self.append("\\DZLHEAD{4}{%s}{%s}" % (num, title.strip()))
            self.current_ref = (num, "subsubsection")
            return p
        if name == "section*":
            return j
        if name == "BXOpenExt":
            idv, p = read_group(s, j)
            title, p = read_group(s, p)
            idv = idv.strip()
            self.start_unit("ext", num=idv, title=title.strip())
            self.ext_stack.append((self.section, self.subsection, self.subsubsection,
                                   self.equation, self.figure, self.table, dict(self.thm)))
            self.in_ext = idv
            self.section = 0
            self.subsection = 0
            self.subsubsection = 0
            self.equation = self.figure = self.table = 0
            self.thm = {k: 0 for k in THEOREM_ENVS}
            self.current_ref = (idv, "section")
            return p
        if name == "BXCloseExt":
            self.finish_unit()
            if self.ext_stack:
                (self.section, self.subsection, self.subsubsection,
                 self.equation, self.figure, self.table, self.thm) = self.ext_stack.pop()
            self.in_ext = None
            return j
        if name in ("BookExercises", "BookAnswers", "BXrefs", "BookSources", "BXExtRefs", "DEEPSOURCES", "CourseSectionExtra"):
            p = j
            if name == "CourseSectionExtra":
                title, p = read_group(s, p)
                numid = self.course_new_id(str(self.chapter))
                self.start_unit("extra", num=numid, title=title.strip(), extra={"cand": numid})
                self.current_ref = (numid, "section")
                return p
            arg, p = read_group(s, p)
            arg = arg.strip()
            if name == "BookExercises":
                numid = self.course_new_id(str(self.chapter))
                self.start_unit("exercises", num=numid, title="习题", extra={"key": arg})
                self.anchor("qx:" + arg)
                self.register_label("qx:" + arg, numid, "unit")
            elif name == "BookAnswers":
                numid = self.course_new_id(str(self.chapter))
                self.start_unit("answers", num=numid, title="习题解答", extra={"key": arg})
                self.anchor("ax:" + arg)
                self.register_label("ax:" + arg, numid, "unit")
            elif name in ("BXrefs", "BookSources"):
                numid = self.course_new_id(str(self.chapter))
                self.start_unit("refs", num=numid, title="本章参考文献", extra={"key": arg})
                self.anchor("bx:refs:" + arg)
                self.register_label("bx:refs:" + arg, numid, "unit")
            elif name == "BXExtRefs":
                self.start_unit("extrefs", num=None, title="拓展阅读文献", extra={"key": arg})
            elif name == "DEEPSOURCES":
                numid = self.course_new_id(str(self.chapter))
                self.start_unit("deepsources", num=numid, title="专题文献", extra={"key": arg})
            self.current_ref = (numid if name != "BXExtRefs" else None, "section")
            return p
        # ---------- sub headings / notes ----------
        if name == "DEEPSTART":
            key, p = read_group(s, j)
            self.in_deep = key.strip()
            self.deep_prefix = self.in_deep
            # swap counters
            self._deep_saved = (self.equation, self.figure, self.table)
            self.equation, self.figure, self.table = self.deepE, self.deepF, self.deepT
            self.append("\\DZLDEEPSTART{%s}" % self.in_deep)
            return p
        if name == "DEEPEND":
            self.append("\\DZLDEEPEND")
            self.deepE, self.deepF, self.deepT = self.equation, self.figure, self.table
            self.equation, self.figure, self.table = self._deep_saved
            self.in_deep = None
            return j
        if name == "DeepTopic":
            key, p = read_group(s, j)
            title, p = read_group(s, p)
            key = key.strip()
            if self.in_deep is not None:
                parent = self.in_deep if self.subsection == 0 else "%s.%d" % (self.in_deep, self.subsection)
            else:
                parent = str(self.chapter) if self.section == 0 else "%d.%d" % (self.chapter, self.section)
            numid = self.course_new_id(parent)
            self.anchor("unit:" + key)
            self.register_label("unit:" + key, numid, "unit")
            self.append("\\DZLHEAD{3}{%s}{%s}" % (numid, title.strip()))
            self.current_ref = (numid, "subsection")
            return p
        if name in ("CourseSubExtra",):
            parent, p = read_group(s, j)
            title, p = read_group(s, p)
            parent = parent.strip()
            if parent == "\\BXnum":
                parent = str(self.in_ext or self.chapter)
            numid = self.course_new_id(parent)
            self.append("\\DZLHEAD{4}{%s}{%s}" % (numid, title.strip()))
            self.current_ref = (numid, "subsection")
            return p
        if name == "BXStripeCase":
            key, p = read_group(s, j)
            title, p = read_group(s, p)
            if self.in_deep is not None:
                numid = self.course_new_id(self.in_deep)
                self.anchor("bx:stripe:" + key.strip())
                self.register_label("bx:stripe:" + key.strip(), numid, "subsection")
                self.append("\\DZLHEAD{4}{%s}{纹带例题\\quad %s}" % (numid, title.strip()))
                self.current_ref = (numid, "subsection")
            else:
                self.anchor("bx:stripe:" + key.strip())
                self.append("\\DZLHEAD{3}{}{纹带例题\\quad %s}" % title.strip())
            return p
        if name == "BXcase":
            key, p = read_group(s, j)
            title, p = read_group(s, p)
            numid = self.course_new_id(str(self.chapter))
            self.anchor("bx:case:" + key.strip())
            self.register_label("bx:case:" + key.strip(), numid, "section")
            self.extra_case_id = numid
            self.append("\\DZLHEAD{3}{%s}{贯穿例题\\quad %s}" % (numid, title.strip()))
            self.current_ref = (numid, "section")
            return p
        if name == "BXNext":
            a, p = read_group(s, j)
            b, p = read_group(s, p)
            if hasattr(self, "extra_case_id") and a.strip() in ("23", "24", "25", "46"):
                parent = self.extra_case_id
            else:
                parent = "%d.%d" % (self.chapter, self.section)
            numid = self.course_new_id(parent)
            self.anchor("bx:next:" + a.strip())
            self.register_label("bx:next:" + a.strip(), numid, "subsection")
            self.append("\\DZLHEAD{4}{%s}{变式与解答\\quad %s}" % (numid, b.strip()))
            return p
        if name == "BookAdded":
            key, p = read_group(s, j)
            title, p = read_group(s, p)
            self.anchor("xp:" + key.strip())
            self.register_label("xp:" + key.strip(), None, "added")
            self.append("\\DZLHEAD{4}{}{拓展\\quad %s}" % title.strip())
            return p
        if name == "BXsmalltitle":
            title, p = read_group(s, j)
            self.append("\\DZLHEAD{4}{}{%s}" % title.strip())
            return p
        if name == "BookMarkPair":
            a, p = read_group(s, j)
            b, p = read_group(s, p)
            a = a.strip()
            b = b.strip()
            cnt = 0
            for it in reversed(self.list_stack):
                if it["type"] == "enumerate":
                    cnt = it["count"]
                    break
            self.anchor(a)
            self.register_label(a, cnt, "item")
            self.append("\\DZLPAIR{%d}{%s}" % (cnt, b))
            return p
        if name == "label":
            key, p = read_group(s, j)
            key = key.strip()
            self.anchor(key)
            num = None
            kind = None
            if isinstance(self.current_ref, tuple):
                num, kind = self.current_ref
            self.register_label(key, num, kind)
            return p
        # ---------- counters ----------
        if name == "setcounter":
            cname, p = read_group(s, j)
            val, p = read_group(s, p)
            self._set_counter(cname.strip(), val.strip())
            return p
        if name == "addtocounter":
            cname, p = read_group(s, j)
            val, p = read_group(s, p)
            self._add_counter(cname.strip(), val.strip())
            return p
        if name in ("stepcounter", "refstepcounter"):
            cname, p = read_group(s, j)
            cname = cname.strip()
            self._add_counter(cname, "1")
            if cname == "paragraph":
                self.current_ref = ("%d.%d.%d" % (self.chapter, self.section, self.paragraph), "paragraph")
            elif cname == "exercise":
                self.current_ref = (str(self.thm.get("_exercise", 0)), "exercise")
            return p
        # ---------- items ----------
        if name == "item":
            if self.list_stack and self.list_stack[-1]["type"] == "enumerate":
                it = self.list_stack[-1]
                it["count"] += 1
                self.current_ref = ("%d" % it["count"], "item")
            self.append("\\item")
            # description-style optional label [..] is left in place
            return j
        # ---------- code / image commands ----------
        if name == "VerbatimInput":
            p = j
            opt, p2 = read_optional(s, p)
            if opt is not None:
                p = p2
            fn, p = read_group(s, p)
            self.add_spec({"type": "code", "env": "VerbatimInput", "file": fn.strip(), "opt": opt or "", "body": None})
            return p
        if name == "lstinputlisting":
            p = j
            opt, p2 = read_optional(s, p)
            if opt is not None:
                p = p2
            fn, p = read_group(s, p)
            self.add_spec({"type": "code", "env": "lstinputlisting", "file": fn.strip(), "opt": opt or "", "body": None})
            return p
        if name == "Blisting":
            a, p = read_group(s, j)
            b, p = read_group(s, p)
            c, p = read_group(s, p)
            self.add_spec({"type": "code", "env": "Blisting", "file": "labs/ch%s.py" % a.strip(),
                           "first": b.strip(), "last": c.strip(), "opt": "", "body": None})
            return p
        if name == "includegraphics":
            p = j
            opt, p2 = read_optional(s, p)
            if opt is not None:
                p = p2
            fn, p = read_group(s, p)
            raw = "\\includegraphics" + (("[%s]" % opt) if opt is not None else "") + "{%s}" % fn
            self.add_spec({"type": "figure", "content": raw, "caption": None, "num": None, "labels": [], "captype": "figure"})
            return p
        # ---------- environments ----------
        if name == "begin":
            env, p = read_group(s, j)
            env = env.strip()
            if env in CODE_ENVS:
                p0 = p
                opt, p2 = read_optional(s, p)
                if opt is not None:
                    p = p2
                endmark = "\\end{" + env + "}"
                k = s.find(endmark, p)
                if k < 0:
                    k = n
                body = s[p:k]
                if body.startswith("\n"):
                    body = body[1:]
                self.add_spec({"type": "code", "env": env, "body": body, "opt": opt or ""})
                return (k + len(endmark)) if k < n else n
            if env in MATH_NUMBERED or env in MATH_STAR:
                body, endp = find_env_end(s, p, env)
                self._handle_math(env, body)
                return endp
            if env == "tikzpicture":
                body, endp = find_env_end(s, p, env)
                self.add_spec({"type": "figure", "content": "\\begin{tikzpicture}" + body + "\\end{tikzpicture}",
                               "caption": None, "num": None, "labels": [], "captype": "figure", "bare_tikz": True})
                return endp
            if env == "figure":
                body, endp = find_env_end(s, p, env)
                self._handle_figure(body, "figure")
                return endp
            if env == "table":
                body, endp = find_env_end(s, p, env)
                self._handle_figure(body, "table")
                return endp
            if env == "longtable":
                body, endp = find_env_end(s, p, env)
                self._handle_longtable(body)
                return endp
            if env == "minipage":
                w, p2 = read_group(s, p)
                body, endp = find_env_end(s, p2, env)
                if (B + "caption") in body or (B + "@captype") in body or ((B + "includegraphics") in body and "footnotesize" in body):
                    cap_type = "table" if "@captype{table}" in body.replace(" ", "") else "figure"
                    opt, bp = read_optional(s, p2)
                    # optional placement before \centering may precede minipage; ignore
                    self._handle_figure(body, cap_type)
                    return endp
                else:
                    # generic minipage: scan content inline
                    self.scan_fragment(body)
                    return endp
            if env in self.theorems or env in THEOREM_ENVS or re.match(r"^ch[A-Za-z]+(Proposition|Theorem|Lemma|Corollary)$", env):
                body, endp = find_env_end(s, p, env)
                self._handle_theorem(env, body)
                return endp
            if env == "proof" or re.match(r"^ch\w+Proof$", env):
                body, endp = find_env_end(s, p, env)
                sub = ChapterParser.__new__(ChapterParser)
                # scan proof body with current state by temporarily recursing
                self.append("\\DZLPROOFBEGIN{%s}" % env)
                self.scan_fragment(body)
                self.append("\\DZLPROOFEND")
                return endp
            if env == "refsection":
                return p
            if env in ("tabular", "tabularx"):
                body, endp = find_env_end(s, p, env)
                self._handle_unnumbered_table(env, body)
                return endp
            if env == "BookAddition":
                idv, p = read_group(s, p)
                self._book_add_stack = getattr(self, "_book_add_stack", [])
                self._book_add_stack.append((self.equation, self.figure, self.table))
                self.equation = self.figure = self.table = 0
                self.book_add_prefix = idv.strip()
                self.append("\\DZLBOOKADDITION{%s}" % idv.strip())
                return p
            if env in ("enumerate", "itemize", "description"):
                opt, p2 = read_optional(s, p)
                self.list_stack.append({"type": env, "count": 0})
                self.append("\\begin{%s}" % env)
                if opt is not None:
                    self.append("[%s]" % opt)
                return p
            # generic env: emit and continue scanning inside
            self.append("\\begin{%s}" % env)
            return p
        if name == "end":
            env, p = read_group(s, j)
            env = env.strip()
            if env in ("enumerate", "itemize", "description"):
                if self.list_stack:
                    self.list_stack.pop()
                self.append("\\end{%s}" % env)
                return p
            if env == "BookAddition":
                if getattr(self, "_book_add_stack", None):
                    self.equation, self.figure, self.table = self._book_add_stack.pop()
                self.book_add_prefix = None
                self.append("\\DZLBOOKADDITIONEND")
                return p
            if env in ("refsection",):
                return p
            self.append("\\end{%s}" % env)
            return p
        # ---------- math delimiters ----------
        if name == "[":
            k = s.find("\\]", j)
            if k < 0:
                k = n
            body = s[j:k]
            self.add_spec({"type": "math", "env": "[", "rows": [{"tex": body.strip(), "tag": None}], "numbered": False})
            return k + 2
        if name == "(":
            k = s.find("\\)", j)
            if k < 0:
                k = n
            self.append("\\(" + s[j:k] + "\\)")
            return k + 2
        # ---------- misc consumed ----------
        if name in ("theparagraph", "theequation", "thefigure", "thetable"):
            if name == "theparagraph":
                self.append("%d.%d.%d" % (self.chapter, self.section, self.paragraph))
            elif name == "theequation":
                self.append(self.eq_str())
            elif name == "thefigure":
                self.append(self.fig_str("figure"))
            else:
                self.append(self.fig_str("table"))
            return j
        if name == "sourcepage" or name == "sourcepageinline":
            _, p = read_group(s, j)
            _, p = read_group(s, p)
            if name == "sourcepageinline":
                tail = "".join(self.buf[-2:])[-1:] if self.buf else ""
                if tail == "$" and s[p:p + 1] == "$":
                    self.append(" ")
            return p
        if name == "phantomsection":
            return j
        # default: keep
        self.append("\\" + name)
        return j

    def scan_fragment(self, text):
        """Scan a sub-fragment in place (same state), without unit splitting."""
        sub = ChapterParser(self.ch, text, self.theorems_snapshot())
        # share state objects by temporarily swapping
        for attr in ("section", "subsection", "subsubsection", "equation", "figure", "table",
                     "deepF", "deepT", "deepE", "in_deep", "in_ext", "chapter", "paragraph",
                     "current_ref", "course_counts", "list_stack"):
            setattr(sub, attr, getattr(self, attr))
        sub.labels = self.labels
        sub.specs = self.specs
        sub.spec_n = self.spec_n
        sub.units = self.units
        sub.buf = self.buf
        sub.cur = None  # do not attach unit
        sub.ext_stack = self.ext_stack
        sub.thm = self.thm
        sub._deep_saved = getattr(self, "_deep_saved", None)
        # scan tokens by calling dispatch through parse-like loop
        s = text
        n = len(s)
        i = 0
        while i < n:
            c = s[i]
            if c != B:
                j = s.find(B, i)
                if j < 0:
                    j = n
                sub.append(s[i:j])
                i = j
                continue
            name, j = ctrlseq(s, i)
            i = sub.dispatch(name, j, s, i)
        for attr in ("section", "subsection", "subsubsection", "equation", "figure", "table",
                     "deepF", "deepT", "deepE", "in_deep", "in_ext", "paragraph",
                     "current_ref", "course_counts", "list_stack"):
            setattr(self, attr, getattr(sub, attr))
        self.buf = sub.buf
        self.spec_n = sub.spec_n
        self._deep_saved = getattr(sub, "_deep_saved", None)

    def theorems_snapshot(self):
        return self.theorems

    # ---------------- helpers ----------------
    def _set_counter(self, cname, val):
        try:
            v = int(val)
        except ValueError:
            return
        if cname == "section":
            self.section = v
        elif cname == "subsection":
            self.subsection = v
        elif cname == "subsubsection":
            self.subsubsection = v
        elif cname == "equation":
            self.equation = v
        elif cname == "figure":
            self.figure = v
        elif cname == "table":
            self.table = v
        elif cname == "paragraph":
            self.paragraph = v

    def _add_counter(self, cname, val):
        try:
            v = int(val)
        except ValueError:
            return
        if cname == "section":
            self.section += v
        elif cname == "subsection":
            self.subsection += v
        elif cname == "equation":
            self.equation += v
        elif cname == "figure":
            self.figure += v
        elif cname == "table":
            self.table += v
        elif cname == "paragraph":
            self.paragraph += v
        else:
            self.thm[cname] = self.thm.get(cname, 0) + v

    def _handle_math(self, env, body):
        starred = env.endswith("*") or env in ("displaymath", "math")
        if env.endswith("*"):
            base = env[:-1]
        else:
            base = env
        numbered = not starred
        rows_out = []
        if base == "equation" or env in ("displaymath", "math"):
            row = {"tex": body.strip(), "tag": None}
            clean, keys = take_labels(row["tex"])
            clean = strip_notag(clean)
            if B + "notag" in body or B + "nonumber" in body:
                numbered = False
            clean, tag = take_tag(clean)
            row["tex"] = clean
            row["labelkeys"] = keys
            if tag is not None:
                row["tag"] = tag
                row["num"] = tag
            elif numbered:
                self.equation += 1
                row["num"] = self.eq_str()
                row["tag"] = row["num"]
                self.current_ref = (row["num"], "equation")
            for k in keys:
                self.register_label(k, row.get("num"), "equation")
            rows_out.append(row)
        else:
            rows = split_rows(body)
            # drop trailing empty row
            if rows and not rows[-1].strip():
                rows = rows[:-1]
            for r in rows:
                clean, keys = take_labels(r)
                if B + "notag" in clean or B + "nonumber" in clean:
                    clean = strip_notag(clean)
                    num = None
                    tag = None
                else:
                    clean, tag = take_tag(clean)
                    if tag is not None:
                        num = tag
                    elif numbered:
                        self.equation += 1
                        num = self.eq_str()
                        tag = num
                        self.current_ref = (num, "equation")
                    else:
                        num = None
                        tag = None
                rowd = {"tex": clean.strip(), "tag": tag, "num": num, "labelkeys": keys}
                for k in keys:
                    self.register_label(k, num, "equation")
                rows_out.append(rowd)
        self.add_spec({"type": "math", "env": env, "rows": rows_out, "numbered": numbered})

    def _handle_figure(self, body, captype):
        # find top-level \caption
        cap_info = find_top_command(body, "caption")
        labels_all = []
        if cap_info is not None:
            cap, cstart, cend = cap_info
            body2 = body[:cstart] + body[cend:]
        else:
            cap = None
            body2 = body
        # caption itself may contain \label: pull labels out of body2 too
        body3, keys = take_labels(body2)
        keys_cap = []
        if cap:
            cap, keys_cap = take_labels(cap)
        labels_all = keys + keys_cap
        numbered = cap is not None
        num = None
        if numbered:
            if captype == "table":
                self.table += 1
                num = self.fig_str("table")
            else:
                self.figure += 1
                num = self.fig_str("figure")
            self.current_ref = (num, captype)
        for k in labels_all:
            self.register_label(k, num, captype)
        # clean leftover layout commands in body3
        self.add_spec({"type": captype, "content": body3, "caption": cap, "num": num, "labels": labels_all, "captype": captype})

    def _handle_longtable(self, body):
        cap_info = find_top_command(body, "caption")
        cap = None
        body2 = body
        if cap_info is not None:
            cap, cstart, cend = cap_info
            body2 = body[:cstart] + body[cend:]
        body3, keys = take_labels(body2)
        keys_cap = []
        if cap:
            cap, keys_cap = take_labels(cap)
        labels_all = keys + keys_cap
        self.table += 1
        num = self.fig_str("table")
        for k in labels_all:
            self.register_label(k, num, "table")
        self.add_spec({"type": "table", "content": "\\begin{longtable}" + body3 + "\\end{longtable}", "caption": cap,
                       "num": num, "labels": labels_all, "captype": "table", "raw_longtable": True})

    def _handle_unnumbered_table(self, env, body):
        body3, keys = take_labels(body)
        for k in keys:
            self.register_label(k, None, "table")
        self.add_spec({"type": "table", "content": "\\begin{%s}" % env + body3 + "\\end{%s}" % env, "caption": None,
                       "num": None, "labels": keys, "captype": "table"})

    def _handle_theorem(self, env, body):
        if env in self.theorems:
            title, numbered, opt = self.theorems[env]
        else:
            title = THEOREM_NAMES.get(env, None)
            numbered = env in THEOREM_ENVS
            if title is None:
                for suf, nm in (("Proposition", "命题"), ("Theorem", "定理"), ("Lemma", "引理"), ("Corollary", "推论")):
                    if env.endswith(suf):
                        title = nm
                numbered = False
        num = None
        if numbered:
            self.thm[env] = self.thm.get(env, 0) + 1
            # number is section-based
            if self.in_ext:
                secnum = "%s.%d" % (self.in_ext, self.subsection)
            elif self.subsection > 0:
                secnum = "%d.%d.%d" % (self.chapter, self.section, self.subsection)
            else:
                secnum = "%d.%d" % (self.chapter, self.section)
            num = "%s.%d" % (secnum, self.thm[env])
            self.current_ref = (num, env)
        self.append("\\DZLTHMBEGIN{%s}{%s}" % (title, num or ""))
        self.scan_fragment(body)
        self.append("\\DZLTHMEND")
