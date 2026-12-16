"""Expand the project's LaTeX body into a single linear token stream per chapter.

Only project specific, chapter-local macros (names beginning with 'ch') and a
small set of TeX conditionals are expanded textually.  Standard LaTeX is left
untouched for the converter.
"""
import os
import re

from .texlib import (ctrlseq, strip_comments, read_group, read_optional,
                     skip_ws, find_env_end)

VERBATIM_ENVS = {"lstlisting", "DeepCode", "Verbatim", "Verbatim*", "verbatim", "minted", "BVerbatim", "LVerbatim"}
# Only \tikzset is dropped here: its definition is needed to draw the TikZ
# pictures.  The remaining layout commands are kept in the stream, because
# they may appear inside a tikzpicture (e.g. \pgfmathsetmacro); the Markdown
# converter removes them afterwards.
DROP_WITH_ARGS = {
    "tikzset": 1,
}
DROP_NOARG = {"makeatletter", "makeatother", "ExplSyntaxOn", "ExplSyntaxOff", "protect", "relax", "ignorespaces",
              "leavevmode", "clearpage", "cleardoublepage", "FloatBarrier", "bigskip", "medskip", "smallskip",
              "noindent", "centering", "raggedright", "raggedleft", "allowbreak", "nobreak", "newpage",
              "smallbreak", "hfill", "vfill", "qed", "par", "indent", "hrule", "null"}
DEF_CMDS = {"newcommand", "renewcommand", "providecommand", "DeclareRobustCommand"}
KEEP_STRUCTURAL = {"setcounter", "addtocounter", "stepcounter", "refstepcounter"}


class Expander:
    def __init__(self, root, ch_no, verbose=False):
        self.root = root
        self.ch = ch_no
        self.macros = {}      # name -> (nargs, default, body, is_env_begin?)
        self.envs = {}        # name -> (nargs, default, beginbody, endbody)
        self.theorems = {}    # name -> (title, numbered)
        self.missing = []
        self.cache = {}
        self.depth = 0
        self.env_stack = []
        self.stats = {"ifs": 0}
        self.tikz_defs = []   # raw \tikzset / \usetikzlibrary statements (needed to draw TikZ)
        self.in_tikz = 0      # nesting depth inside tikzpicture environments

    # ---------- file IO ----------
    def _read(self, rel):
        if rel in self.cache:
            return self.cache[rel]
        p = os.path.join(self.root, rel)
        if not os.path.exists(p):
            self.cache[rel] = None
            return None
        s = open(p, encoding="utf-8", errors="replace").read()
        s = strip_comments(s)
        self.cache[rel] = s
        return s

    def _resolve(self, rel):
        rel = rel.strip()
        cands = [rel] if rel.endswith(".tex") else [rel + ".tex", rel]
        for c in cands:
            p = os.path.join(self.root, c)
            if os.path.exists(p):
                return c
        return None

    def expand_file(self, rel):
        r = self._resolve(rel)
        if r is None:
            self.missing.append(rel)
            return "\n% [missing input: %s]\n" % rel
        if len(self.env_stack) > 40:
            return ""
        s = self._read(r)
        return self.expand_text(s)

    # ---------- main scanner ----------
    def expand_text(self, s):
        self.depth += 1
        if self.depth > 60:
            self.depth -= 1
            return s
        try:
            return self._scan(s)
        finally:
            self.depth -= 1

    def _scan(self, s):
        out = []
        i = 0
        n = len(s)
        B = "\\"
        while i < n:
            c = s[i]
            if c != B:
                out.append(c)
                i += 1
                continue
            name, j = ctrlseq(s, i)
            # ---------- input / inserts ----------
            if name == "input":
                arg, j2 = read_group(s, j)
                out.append("\n" + self.expand_file(arg.strip()) + "\n")
                i = j2
                continue
            if name == "DeepInsert":
                arg, j2 = read_group(s, j)
                key = arg.strip()
                self.env_stack.append(("DeepBlock", key))
                out.append("\n\\DEEPSTART{%s}\n" % key)
                out.append(self.expand_file("course/text/%s.tex" % key))
                out.append("\n\\DEEPEND\n")
                self.env_stack.pop()
                i = j2
                continue
            if name == "DeepSources":
                arg, j2 = read_group(s, j)
                key = arg.strip()
                out.append("\n\\DEEPSOURCES{%s}\n" % key)
                out.append("\n" + self.expand_file("course/refs/ch%s.tex" % key) + "\n")
                i = j2
                continue
            if name == "BookSources":
                arg, j2 = read_group(s, j)
                key = arg.strip()
                out.append("\n\\BookSources{%s}\n" % key)
                out.append("\n" + self.expand_file("studies/refs/ch%s.tex" % key) + "\n")
                i = j2
                continue
            # ---------- definitions ----------
            if name in DEF_CMDS:
                p = skip_ws(s, j)
                if p < n and s[p] == "*":
                    p += 1
                p = skip_ws(s, p)
                if p < n and s[p] == "{":
                    nm, p = read_group(s, p)
                    nm = nm.strip()
                elif p < n and s[p] == B:
                    nm2, p = ctrlseq(s, p)
                    nm = "\\" + nm2
                else:
                    nm = ""
                nargs = 0
                default = None
                opt, p2 = read_optional(s, p)
                if opt is not None:
                    try:
                        nargs = int(opt.strip())
                    except ValueError:
                        nargs = 0
                    p = p2
                    opt2, p3 = read_optional(s, p)
                    if opt2 is not None:
                        default = opt2
                        p = p3
                body, p = read_group(s, p)
                nm_clean = nm.lstrip("\\")
                if nm_clean.startswith("ch"):
                    self.macros[nm_clean] = (nargs, default, body)
                i = p
                continue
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
                i = p
                continue
            if name in ("def", "edef", "gdef", "xdef"):
                p = skip_ws(s, j)
                if p < n and s[p] == B:
                    nm2, p = ctrlseq(s, p)
                    params = ""
                    while p < n and s[p] != "{":
                        params += s[p]
                        p += 1
                    body, p = read_group(s, p)
                    if nm2.startswith("ch"):
                        nargs = len(re.findall(r"#\d", params))
                        self.macros[nm2] = (nargs, None, body)
                    else:
                        out.append(s[i:p])
                    i = p
                    continue
            if name in ("newenvironment", "renewenvironment"):
                p = skip_ws(s, j)
                env, p = read_group(s, p)
                env = env.strip()
                nargs = 0
                default = None
                opt, p2 = read_optional(s, p)
                if opt is not None:
                    try:
                        nargs = int(opt.strip())
                    except ValueError:
                        nargs = 0
                    p = p2
                    opt2, p3 = read_optional(s, p)
                    if opt2 is not None:
                        default = opt2
                        p = p3
                beg, p = read_group(s, p)
                end, p = read_group(s, p)
                if env.startswith("ch"):
                    self.envs[env] = (nargs, default, beg, end)
                i = p
                continue
            if name == "newtheorem":
                p = skip_ws(s, j)
                starred = False
                if p < n and s[p] == "*":
                    starred = True
                    p += 1
                p = skip_ws(s, p)
                env, p = read_group(s, p)
                title, p = read_group(s, p)
                opt, p2 = read_optional(s, p)
                self.theorems[env.strip()] = (title.strip(), not starred, (opt or "").strip())
                i = p2
                continue
            if name in ("newfontfamily", "newCJKfontfamily"):
                p = skip_ws(s, j)
                if p < n and s[p] == B:
                    nm2, p = ctrlseq(s, p)
                opt, p2 = read_optional(s, p)
                if opt is not None:
                    p = p2
                _, p = read_group(s, p)
                opt, p2 = read_optional(s, p)
                if opt is not None:
                    p = p2
                i = p
                continue
            if name.startswith("cs_new") or name.startswith("cs_set"):
                p = skip_ws(s, j)
                if p < n and s[p] == B:
                    nm2, p = ctrlseq(s, p)
                _, p = read_group(s, p)
                # drop trailing specs up to newline are rare; keep simple
                i = p
                continue
            if name in ("csuse",):
                arg, j2 = read_group(s, j)
                out.append("")
                i = j2
                continue
            if name == "definecolor":
                _, p = read_group(s, j)
                _, p = read_group(s, p)
                _, p = read_group(s, p)
                i = p
                continue
            if name == "DeclareMathOperator":
                p = skip_ws(s, j)
                if p < n and s[p] == "*":
                    p += 1
                _, p = read_group(s, p)
                _, p = read_group(s, p)
                i = p
                continue
            if name in DROP_WITH_ARGS:
                p = j
                for _k in range(DROP_WITH_ARGS[name]):
                    opt, p2 = read_optional(s, p)
                    if opt is not None:
                        p = p2
                    _, p = read_group(s, p)
                if name == "tikzset" and self.in_tikz == 0:
                    self.tikz_defs.append(s[i:p])
                    i = p
                    continue
                if name == "tikzset":
                    out.append(s[i:p])
                    i = p
                    continue
            if name == "usetikzlibrary":
                _, p = read_group(s, j)
                self.tikz_defs.append(s[i:p])
                i = p
                continue
            if name in DROP_NOARG:
                i = j
                continue
            # ---------- built-in conditionals ----------
            if name == "ifstrequal":
                a, p = read_group(s, j)
                b, p = read_group(s, p)
                t, p = read_group(s, p)
                f, p = read_group(s, p)
                self.stats["ifs"] += 1
                out.append(self.expand_text(t if a.strip() == b.strip() else f))
                i = p
                continue
            if name == "ifboolexpr":
                expr, p = read_group(s, j)
                t, p = read_group(s, p)
                f, p = read_group(s, p)
                vals = []
                for a, b in re.findall(r"\\ifstrequal\{([^{}]*)\}\{([^{}]*)\}", expr):
                    vals.append(a.strip() == b.strip())
                if " or " in expr or expr.count("or") > 0:
                    res = any(vals) if vals else False
                elif "and" in expr:
                    res = all(vals) if vals else False
                else:
                    res = vals[0] if vals else False
                out.append(self.expand_text(t if res else f))
                i = p
                continue
            if name in ("ifcsdef", "ifcsundef"):
                _, p = read_group(s, j)
                t, p = read_group(s, p)
                f, p = read_group(s, p)
                res = False if name == "ifcsdef" else True
                # known: font hooks exist for a handful of ch20 codes; they only tweak fonts
                out.append(self.expand_text(t if res else f) if name == "ifcsdef" else self.expand_text(f))
                i = p
                continue
            if name == "IfFileExists":
                fn, p = read_group(s, j)
                t, p = read_group(s, p)
                f, p = read_group(s, p)
                fn = fn.strip()
                ok = os.path.exists(os.path.join(self.root, fn)) or os.path.exists(os.path.join(self.root, fn + ".tex"))
                out.append(self.expand_text(t if ok else f))
                i = p
                continue
            if name == "numexpr":
                k = s.find("\\relax", j)
                end = (k + len("\\relax")) if k >= 0 else n
                expr = s[j:k] if k >= 0 else s[j:n]
                val = None if self.in_tikz else eval_numexpr(expr)
                if val is None:
                    # TikZ 图里的 \numexpr 常引用 \foreach 的循环变量，只有 TeX 能求值；
                    # 原样保留，交给 xelatex 渲染。
                    out.append(s[i:end])
                else:
                    out.append(str(val))
                i = end
                continue
            if name == "detokenize":
                arg, j2 = read_group(s, j)
                out.append(arg)
                i = j2
                continue
            if name in ("csname",):
                k = s.find("\\endcsname", j)
                i = (k + len("\\endcsname")) if k >= 0 else n
                continue
            if name == "verb":
                # \verb|...|
                if j < n:
                    d = s[j]
                    k = s.find(d, j + 1)
                    if k < 0:
                        k = n
                    out.append(s[j:k + 1])
                    i = k + 1
                    continue
            # ---------- environment begin/end ----------
            if name == "begin":
                env, j2 = read_group(s, j)
                env = env.strip()
                if env in VERBATIM_ENVS:
                    # verbatim: copy up to matching \end{env} untouched
                    endmark = "\\end{" + env + "}"
                    k = s.find(endmark, j2)
                    if k < 0:
                        k = n
                    out.append(s[i:k + len(endmark)] if k < n else s[i:])
                    i = (k + len(endmark)) if k < n else n
                    continue
                if env == "tikzpicture":
                    self.in_tikz += 1
                    out.append("\\begin{tikzpicture}")
                    i = j2
                    continue
                if env in self.envs:
                    nargs, default, beg, end = self.envs[env]
                    p = j2
                    args = []
                    if nargs:
                        opt, p2 = read_optional(s, p)
                        if default is not None:
                            args.append(default if opt is None else opt)
                            p = p2 if opt is not None else p
                        for _k in range(nargs - (1 if default is not None else 0)):
                            a, p = read_group(s, p)
                            args.append(a)
                    body = subst_args(beg, args)
                    out.append(self.expand_text(body))
                    self.env_stack.append((env, end))
                    i = p
                    continue
                out.append("\\begin{" + env + "}")
                i = j2
                continue
            if name == "end":
                env, j2 = read_group(s, j)
                env = env.strip()
                if env == "tikzpicture":
                    if self.in_tikz > 0:
                        self.in_tikz -= 1
                    out.append("\\end{tikzpicture}")
                    i = j2
                    continue
                if self.env_stack and self.env_stack[-1][0] == env and env in self.envs:
                    _, endbody = self.env_stack.pop()
                    out.append(self.expand_text(endbody))
                elif env in self.envs:
                    # stray end
                    pass
                else:
                    out.append("\\end{" + env + "}")
                i = j2
                continue
            # ---------- user macros ----------
            if name in self.macros:
                nargs, default, body = self.macros[name]
                p = j
                args = []
                if nargs:
                    if default is not None:
                        opt, p2 = read_optional(s, p)
                        if opt is not None:
                            args.append(opt)
                            p = p2
                        else:
                            args.append(default)
                        for _k in range(nargs - 1):
                            a, p = read_group(s, p)
                            args.append(a)
                    else:
                        for _k in range(nargs):
                            a, p = read_group(s, p)
                            args.append(a)
                sub = subst_args(body, args)
                out.append(self.expand_text(sub))
                i = p
                continue
            # ---------- default: keep ----------
            out.append("\\" + name)
            i = j
        return "".join(out)


def subst_args(body, args):
    if not args:
        return body
    def rep(m):
        k = int(m.group(1))
        return args[k - 1] if 1 <= k <= len(args) else m.group(0)
    # protect ## -> # temporarily
    body2 = body.replace("##", "\x00")
    body2 = re.sub(r"#([1-9])", rep, body2)
    return body2.replace("\x00", "#")


def eval_numexpr(expr):
    expr = expr.strip()
    if not re.fullmatch(r"[0-9+\-*/() \t]+", expr):
        return None
    try:
        return int(eval(expr, {"__builtins__": {}}, {}))
    except Exception:
        return None
