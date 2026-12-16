"""Small LaTeX scanning helpers shared by the D2L LaTeX -> Markdown pipeline."""
import re


def strip_comments(s: str) -> str:
    r"""Remove TeX comments (unescaped % to end of line) while keeping line structure.

    A percent sign inside the verbatim argument of \path, \url, \nolinkurl,
    \lmcode, \verb or the URL argument of \href is literal text in TeX and does
    not start a comment.
    """
    out = []
    i = 0
    n = len(s)
    verbatim = ("path", "url", "nolinkurl", "lmcode")
    while i < n:
        c = s[i]
        if c == "\\":
            name, j = ctrlseq(s, i)
            if name == "verb":
                k = j
                if k < n:
                    d = s[k]
                    e = s.find(d, k + 1)
                    if e < 0:
                        e = n - 1
                    out.append(s[i:e + 1])
                    i = e + 1
                    continue
            if name in verbatim or name == "href":
                out.append(s[i:j])
                i = j
                k = i
                while k < n and s[k] in " \t\r\n":
                    k += 1
                if k < n and s[k] == "{":
                    depth = 0
                    e = k
                    while e < n:
                        if s[e] == "{":
                            depth += 1
                        elif s[e] == "}":
                            depth -= 1
                            if depth == 0:
                                e += 1
                                break
                        e += 1
                    out.append(s[i:e])
                    i = e
                continue
            out.append(s[i:j])
            i = j
            continue
        if c == "%":
            k = s.find("\n", i)
            if k < 0:
                break
            i = k
            continue
        out.append(c)
        i += 1
    return "".join(out)


def ctrlseq(s: str, i: int):
    """s[i] == backslash. Return (name, nextpos). Control symbols are returned as-is."""
    j = i + 1
    n = len(s)
    if j >= n:
        return ("", j)
    if s[j].isalpha() or s[j] == "@":
        k = j
        while k < n and (s[k].isalpha() or s[k] == "@"):
            k += 1
        return (s[j:k], k)
    return (s[j], j + 1)


def skip_ws(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i] in " \t\r\n":
        i += 1
    return i


def read_group(s: str, i: int, skip_spaces: bool = True):
    """Read one TeX argument starting at i. Returns (text, newpos)."""
    n = len(s)
    if skip_spaces:
        i = skip_ws(s, i)
    if i >= n:
        return ("", i)
    if s[i] == "{":
        depth = 0
        j = i
        buf = []
        while j < n:
            c = s[j]
            if c == "\\" and j + 1 < n:
                nm, nj = ctrlseq(s, j)
                buf.append(s[j:nj])
                j = nj
                continue
            if c == "{":
                depth += 1
                if depth == 1:
                    j += 1
                    continue
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return ("".join(buf), j + 1)
            buf.append(c)
            j += 1
        return ("".join(buf), j)
    if s[i] == "\\":
        nm, j = ctrlseq(s, i)
        return ("\\" + nm, j)
    return (s[i], i + 1)


def read_optional(s: str, i: int):
    """Read optional [..] argument if present at i (after spaces). Returns (text or None, newpos)."""
    j = skip_ws(s, i)
    if j < len(s) and s[j] == "[":
        depth = 0
        k = j + 1
        buf = []
        while k < len(s):
            c = s[k]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == "]" and depth <= 0:
                return ("".join(buf), k + 1)
            buf.append(c)
            k += 1
        return ("".join(buf), k)
    return (None, i)


def skip_balanced(s: str, i: int) -> int:
    """Skip one argument group (or token) starting at i; return new position."""
    _, j = read_group(s, i)
    return j


def find_env_end(s: str, start: int, name: str):
    r"""Given s[start:] begins the body after \begin{name}, find matching \end{name}.
    Returns (body, pos_after_end)."""
    pat = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
    depth = 1
    pos = start
    while True:
        m = pat.search(s, pos)
        if not m:
            return (s[start:], len(s))
        if m.group(1) == "begin":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return (s[start:m.start()], m.end())
        pos = m.end()
