# -*- coding: utf-8 -*-
r"""GitHub-flavoured Markdown fixes for the generated book.

Two problems are repaired here after the LaTeX -> Markdown conversion:

1. Inline math delimiters.  GitHub only recognises an opening dollar sign when
   it is preceded by start-of-line, ASCII space/tab, "(" or an inline Markdown /
   HTML node boundary.  Chinese text is written without spaces, so most Chinese
   inline math ($x$ directly next to a CJK character) stayed literal on GitHub.
   Ordinary spans get ASCII spaces on the required side; spans inside links or
   emphasis (where spaces cannot help) and tightly attached ASCII notation
   (H$_2$O, top-$k$, $\mu$P) use GitHub's code-math syntax
   ($ + backtick + TeX + backtick + $), which preserves adjacency.

2. Figure / table blocks that LaTeX placed in the middle of a sentence (the
   "float on the page" layout of the printed book).  The block is moved after
   the sentence continuation and the two text fragments are joined again.

3. TeX macros rejected by GitHub's client-side math renderer (\operatorname,
   \phantom, \DeclareMathOperator, ...).  They are rewritten to equivalent
   \mathop{\mathrm{...}} / \hspace constructs inside math regions.
"""

import bisect
import collections
import re
import unicodedata

BT = chr(96)
_ASCII_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_" + BT + "{|}~")
_TERMINAL = set("。．.!！?？:：;；…\"”’」』）)]】□■")
_ANCHOR_RE = re.compile(r'^([ \t]*)<a id="(fig|tab|alg)-[^"]+"></a>\s*$')
_CAPTION_RE = re.compile(r'^\*\*(图|表|算法)\s')
_READ_RE = re.compile(r'^\*\*读图\*\*')
_LINK_RE = re.compile(r'(!?)\[([^\[\]\n]*)\]\(([^()\n]*)\)')


def _is_ws(ch):
    return ch.isspace() or unicodedata.category(ch) == "Zs"


def _is_punct(ch):
    return ch in _ASCII_PUNCT or unicodedata.category(ch)[0] in ("P", "S")


def _is_escaped(s, i):
    k = i - 1
    cnt = 0
    while k >= 0 and s[k] == "\\":
        cnt += 1
        k -= 1
    return cnt % 2 == 1


_PARA_SEP_RE = re.compile(r'\n[ \t]*\n')
_MATH_WORD_RE = re.compile(r'(?<!\\)(?:select|begin)', re.I)


def _para_end(s, i):
    m = _PARA_SEP_RE.search(s, i)
    return m.start() if m else len(s)


def _break_math_words(x):
    # GitHub drops an inline math span whose source contains "select" or
    # "begin"; an empty group breaks the literal word without changing the
    # rendered output.
    return _MATH_WORD_RE.sub(lambda m: m.group(0)[:2] + '{}' + m.group(0)[2:], x)


def _mark(mask, a, b, n):
    for k in range(a, min(b, n)):
        mask[k] = 1


def _scan_regions(s):
    """Return (mask, code_math, inline_code, links).

    mask marks regions that must not be parsed as inline math: fenced code,
    existing code-math, inline code, HTML tags/comments, display math, link
    targets and whole images.
    """
    n = len(s)
    mask = bytearray(n)

    # fenced code blocks
    lines = s.split("\n")
    offs = []
    o = 0
    for ln in lines:
        offs.append(o)
        o += len(ln) + 1
    fence = None
    for idx, ln in enumerate(lines):
        st = ln.lstrip()
        start = offs[idx]
        if fence is None:
            m = re.match(r'^(\x60{3,}|~{3,})', st)
            if m:
                fence = m.group(1)
                _mark(mask, start, start + len(ln), n)
        else:
            _mark(mask, start, start + len(ln), n)
            if re.match(r'^' + re.escape(fence[0]) + r'{' + str(len(fence)) + r',}\s*$', st):
                fence = None

    # GitHub code math: $ + backtick-run + content + backtick-run + $
    code_math = []
    i = 0
    while i < n:
        if s[i] == "$" and not mask[i] and i + 1 < n and s[i + 1] == BT:
            j = i + 1
            while j < n and s[j] == BT:
                j += 1
            run = j - (i + 1)
            k = j
            pe = _para_end(s, i)
            found = -1
            while k < pe:
                if s[k] == BT:
                    q = k
                    while q < n and s[q] == BT:
                        q += 1
                    if q - k == run and q < n and s[q] == "$":
                        found = q
                        break
                    k = q
                else:
                    k += 1
            if found >= 0:
                code_math.append((i, found + 1))
                _mark(mask, i, found + 1, n)
                i = found + 1
                continue
        i += 1

    # inline code spans (not part of code math)
    inline_code = []
    i = 0
    while i < n:
        if s[i] == BT and not mask[i]:
            j = i
            while j < n and s[j] == BT and not mask[j]:
                j += 1
            run = j - i
            k = j
            pe = _para_end(s, i)
            found = -1
            while k < pe:
                if s[k] == BT and not mask[k]:
                    q = k
                    while q < n and s[q] == BT and not mask[q]:
                        q += 1
                    if q - k == run:
                        found = q
                        break
                    k = q
                else:
                    k += 1
            if found >= 0:
                inline_code.append((i, found))
                _mark(mask, i, found, n)
                i = found
                continue
        i += 1

    # HTML comments and tags (only real tag names: "$x<y$..." must stay math)
    for m in re.finditer(
            r'<!--.*?-->|</?(?:a|abbr|b|blockquote|br|caption|cite|code|col|colgroup|'
            r'dd|del|details|dfn|div|dl|dt|em|figcaption|figure|h[1-6]|hr|i|img|'
            r'input|ins|kbd|li|mark|ol|p|pre|q|rp|rt|ruby|s|samp|section|small|'
            r'span|strong|sub|summary|sup|table|tbody|td|tfoot|th|thead|time|tr|'
            r'u|ul|var|video|wbr)(?=[\s/>])[^>\n]*>', s, re.S):
        _mark(mask, m.start(), m.end(), n)

    # display math
    i = 0
    while i < n - 1:
        if s[i] == "$" and s[i + 1] == "$" and not mask[i]:
            j = i + 2
            found = -1
            while j < n - 1:
                if s[j] == "$" and s[j + 1] == "$" and not mask[j]:
                    found = j
                    break
                j += 1
            if found >= 0:
                _mark(mask, i, found + 2, n)
                i = found + 2
                continue
        i += 1

    # links and images
    links = []
    for m in _LINK_RE.finditer(s):
        if mask[m.start()]:
            continue
        bang = bool(m.group(1))
        if bang:
            _mark(mask, m.start(), m.end(), n)
        else:
            _mark(mask, m.start(3) - 1, m.end(3) + 1, n)
            links.append(dict(start=m.start(), end=m.end(),
                              tstart=m.start(2), tend=m.end(2)))
    return mask, code_math, inline_code, links


def _paragraph_ranges(s):
    out = []
    start = 0
    for m in re.finditer(r'\n[ \t]*\n', s):
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(s)))
    return out


def _emphasis_spans(s, mask):
    """Return (em_ranges, strong_ranges, opener_ends).

    A small CommonMark-style delimiter pairing for * / _ runs.  Only used to
    find math inside emphasis and to recognise opening delimiters directly
    before a math span.
    """
    em = []
    strong = []
    opener_ends = set()
    matched_pos = set()
    for pa, pb in _paragraph_ranges(s):
        runs = []
        i = pa
        while i < pb:
            if s[i] in "*_" and not mask[i] and not _is_escaped(s, i):
                j = i
                while j < pb and s[j] == s[i] and not mask[j]:
                    j += 1
                before = s[i - 1] if i > pa else "\n"
                after = s[j] if j < pb else "\n"
                wsb, wsa = _is_ws(before), _is_ws(after)
                pbefore, pafter = _is_punct(before), _is_punct(after)
                left = (not wsa) and ((not pafter) or (wsb or pbefore))
                right = (not wsb) and ((not pbefore) or (wsa or pafter))
                if s[i] == "_":
                    can_open = left and ((not right) or pbefore)
                    can_close = right and ((not left) or pafter)
                    left, right = can_open, can_close
                runs.append(dict(pos=i, end=j, ch=s[i], length=j - i,
                                 left=left, right=right))
                i = j
            else:
                i += 1

        stack = []
        for r in runs:
            length = r["length"]
            if r["right"] and stack:
                k = len(stack) - 1
                while k >= 0 and length > 0:
                    op = stack[k]
                    if op["ch"] != r["ch"] or op["length"] <= 0:
                        k -= 1
                        continue
                    if (op["left"] and op["right"]) and (op["length"] + length) % 3 == 0 \
                            and (op["length"] % 3 == 0 or length % 3 == 0):
                        k -= 1
                        continue
                    use = 2 if (op["length"] >= 2 and length >= 2) else 1
                    if use == 2:
                        strong.append((op["pos"], r["pos"] + use))
                    else:
                        em.append((op["pos"], r["pos"] + use))
                    opener_ends.add(op["end"])
                    for q in range(op["pos"], op["end"]):
                        matched_pos.add(q)
                    for q in range(r["pos"], r["pos"] + use):
                        matched_pos.add(q)
                    op["length"] -= use
                    length -= use
                    if op["length"] <= 0:
                        del stack[k]
                        k -= 1
                r["length"] = length
                if length <= 0:
                    continue
            if r["left"] and length > 0:
                r["length"] = length
                stack.append(r)
    return em, strong, opener_ends, matched_pos


def _code_math(content):
    mx = 0
    cur = 0
    for ch in content:
        if ch == BT:
            cur += 1
            if cur > mx:
                mx = cur
        else:
            cur = 0
    fence = BT * (mx + 1)
    return "$" + fence + content + fence + "$"


def _contains_matched(sorted_pos, a, b):
    i = bisect.bisect_left(sorted_pos, a)
    return i < len(sorted_pos) and sorted_pos[i] < b


def _inline_spans(s, mask):
    n = len(s)
    spans = []
    for pa, pb in _paragraph_ranges(s):
        i = pa
        while i < pb:
            if s[i] != "$" or mask[i] or _is_escaped(s, i):
                i += 1
                continue
            if i + 1 < n and s[i + 1] == "$":
                i += 1
                continue
            j = i + 1
            found = -1
            while j < pb:
                if s[j] == "$" and not mask[j] and not _is_escaped(s, j):
                    found = j
                    break
                j += 1
            if found <= i + 1:
                i += 1
                continue
            content = s[i + 1:found]
            if not content.strip():
                i += 1
                continue
            spans.append((i, found + 1))
            i = found + 1
    return spans


def _fix_inline_math_once(text, stats=None):
    if stats is None:
        stats = collections.Counter()
    s = re.sub(
        r'<em\b[^>]*>(.*?)</em>',
        lambda m: ('<i>' + m.group(1) + '</i>')
        if '$' in m.group(1) else m.group(0),
        text, flags=re.S)
    if s != text:
        stats['em_tag_to_i'] += 1
    n = len(s)
    mask, code_math, inline_code, links = _scan_regions(s)
    spans = _inline_spans(s, mask)
    # Emulate GitHub's order: CommonMark emphasis runs before math is
    # recognised, so _ and * inside math can pair (with each other or across
    # spans) and destroy the $...$ delimiters.  Any math span that lies in an
    # emphasis range, or contains a delimiter consumed by emphasis pairing,
    # is moved to code-math syntax where backticks protect it.
    em_ranges, strong_ranges, opener_ends, matched_pos = _emphasis_spans(s, mask)
    em_md = [(x, y) for (x, y) in em_ranges
             if 0 < x < y <= n and s[x] in "*_" and s[y - 1] == s[x]]
    em_by_end = {}
    for x, y in em_md:
        # y is one past the closing delimiter; a math span ending right
        # before that delimiter has its exclusive end at y - 1
        em_by_end.setdefault(y - 1, []).append((x, y))
    em_converted = set()
    raw_em = [(m.start(1), m.end(1))
              for m in re.finditer(r'<(?:em|b)\b[^>]*>(.*?)</(?:em|b)>', s, re.S)]
    em_ranges = em_ranges + raw_em
    matched_sorted = sorted(matched_pos)
    if stats is None:
        stats = collections.Counter()

    # A math span immediately before an emphasis closer (* or _) stops
    # rendering, so turn that emphasis span into an HTML <i> pair.  Both
    # plain and code math can sit right before the closer.
    edits = []
    em_converted = set()

    def _maybe_em_fix(a, b):
        for x, y in em_by_end.get(b, ()):
            if (x, y) in em_converted:
                continue
            if ((x == 0 or s[x - 1] != s[x])
                    and (x + 1 >= n or s[x + 1] != s[x])
                    and (y - 2 < 0 or s[y - 2] != s[y - 1])
                    and (y >= n or s[y] != s[y - 1])):
                edits.append((x, x + 1, "<i>"))
                edits.append((y - 1, y, "</i>"))
                em_converted.add((x, y))
                stats["em_to_i"] += 1

    for a, b in code_math:
        _maybe_em_fix(a, b)

    for a, b in spans:
            content = s[a + 1:b - 1]
            prev = s[a - 1] if a > 0 else ""
            nxt = s[b] if b < n else ""
            in_link = any(l["tstart"] <= a < l["tend"] for l in links)
            in_em = any(x <= a < y for x, y in em_ranges)
            md_conflict = _contains_matched(matched_sorted, a, b)

            _maybe_em_fix(a, b)

            fixed_content = content.replace("\n", " ")
            if fixed_content != content:
                stats["newline_join"] += 1
            stripped = fixed_content.strip()
            if stripped != fixed_content:
                stats["content_trim"] += 1
                fixed_content = stripped
            tsel = _break_math_words(fixed_content)
            if tsel != fixed_content:
                stats["math_word_break"] += 1
                fixed_content = tsel

            ls = s.rfind("\n", 0, a) + 1
            le = s.find("\n", a)
            if le < 0:
                le = n
            in_table = s[ls:le].lstrip().startswith("|")
            if in_table and "|" in fixed_content:
                fixed_content = fixed_content.replace("\\|", "\\Vert")
                fixed_content = re.sub(r'(?<!\\)\|', lambda m: "\\vert", fixed_content)
                stats["table_pipe"] += 1

            code_mode = False
            kind = "space"
            if re.search(r'\[[^\[\]\n]*\]\([^()\n]*\)', fixed_content):
                # "[text](dest)" inside math is parsed as a Markdown link
                # before math; code math protects the brackets.
                code_mode = True
                kind = "code_linklike"
            elif in_link:
                code_mode = True
                kind = "code_link"
            elif in_em:
                code_mode = True
                kind = "code_em"
            elif md_conflict:
                code_mode = True
                kind = "code_md_conflict"
            elif "\\$" in fixed_content:
                # GitHub's inline math scanner treats \$ as an escaped
                # delimiter and drops the span; code math keeps it.
                code_mode = True
                kind = "code_dollar"
            elif re.search(r'\\begin\s*\{', fixed_content):
                # GitHub's inline-math scanner drops inline environments such
                # as \begin{pmatrix}; code math renders them.
                code_mode = True
                kind = "code_quirk"
            elif nxt and nxt.isascii() and (nxt.isalnum() or nxt == "_"):
                code_mode = True
                kind = "code_close_alnum"
            elif prev and prev.isascii() and (prev.isalnum() or prev in "-+@/"):
                code_mode = True
                kind = "code_tight_prev"

            if code_mode:
                new = _code_math(fixed_content)
                # GitHub's math scanner oddly refuses code-math directly after
                # a lowercase "a" or "b" (Beta$x$, ab$x$); a space fixes it.
                if prev in "ab":
                    new = " " + new
                    stats["code_ab_space"] += 1
                edits.append((a, b, new))
                stats[kind] += 1
                continue

            # normal $...$ with the spaces GitHub requires
            need_before = True
            if prev in ("", "\n", " ", "\t", "("):
                need_before = False
            elif prev in "*_" and a in opener_ends:
                need_before = False
            elif prev == ">":
                # skip a leading space only right after an opening <strong>/<i>
                m = re.search(r'<(strong|i)\b[^>]*>$', s[max(0, a - 80):a])
                if m:
                    need_before = False
            need_after = False
            if need_before and nxt and ("\u3400" <= nxt <= "\u9fff" or "\U00020000" <= nxt <= "\U0002ffff"):
                need_after = True
            body = "$" + fixed_content + "$"
            if need_before or need_after:
                body = (" " if need_before else "") + body + (" " if need_after else "")
                if need_before and need_after:
                    stats["space_both"] += 1
                elif need_before:
                    stats["space_before"] += 1
                else:
                    stats["space_after"] += 1
            if body != s[a:b]:
                edits.append((a, b, body))

    for a, b, new in sorted(edits, reverse=True):
        s = s[:a] + new + s[b:]
    return s


def fix_inline_math(text, stats=None):
    """Apply inline-math fixes until the text stops changing.

    Converting one span to code math masks its ``_``/``*`` characters and can
    change how the remaining spans pair with emphasis delimiters, so a single
    pass is not always a fixed point.
    """
    if stats is None:
        stats = collections.Counter()
    for _ in range(20):
        new = _fix_inline_math_once(text, stats)
        if new == text:
            break
        text = new
    return text


# ----------------------------------------------------------------------
# footnotes that contain math (GitHub does not run its math pass inside
# GFM footnote definitions, so they become numbered notes instead)
# ----------------------------------------------------------------------
_FN_DEF_RE = re.compile(r'^\[\^([^\]\n]+)\]:[ \t]*(.*)$')
_FN_REF_RE = re.compile(r'\[\^([^\]\n]+)\]')


def _fence_flags(lines):
    flags = []
    fence = None
    for ln in lines:
        st = ln.lstrip()
        m = re.match(r'^(`{3,}|~{3,})', st)
        if fence is None:
            if m:
                fence = m.group(1)
                flags.append(True)
            else:
                flags.append(False)
        else:
            flags.append(True)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                    and st.strip() == m.group(1):
                fence = None
    return flags


def fix_footnotes(text, stats=None):
    if stats is None:
        stats = collections.Counter()
    lines = text.split("\n")
    fenced = _fence_flags(lines)
    defs = {}
    for i, ln in enumerate(lines):
        if fenced[i]:
            continue
        m = _FN_DEF_RE.match(ln)
        if m:
            defs[m.group(1)] = i
    if not defs:
        return text
    if not any("$" in lines[i] for i in defs.values()):
        return text
    seen = set()
    for i, ln in enumerate(lines):
        if fenced[i] or i in defs.values():
            continue
        if "[^" not in ln:
            continue
        def repl(m):
            label = m.group(1)
            if label not in defs:
                return m.group(0)
            if label in seen:
                return '<sup><a href="#fn-%s">%s</a></sup>' % (label, label)
            seen.add(label)
            return ('<sup><a href="#fn-%s" id="fnref-%s">%s</a></sup>'
                    % (label, label, label))
        lines[i] = _FN_REF_RE.sub(repl, ln)
    for label, i in defs.items():
        body = _FN_DEF_RE.match(lines[i]).group(2)
        lines[i] = '<a id="fn-%s"></a>**[%s]** %s' % (label, label, body)
        stats["footnote_math"] += 1
    return "\n".join(lines)


# ----------------------------------------------------------------------
# float blocks that split a sentence
# ----------------------------------------------------------------------
def _mid_sentence(line):
    t = line.rstrip()
    ts = t.strip()
    if not ts:
        return False
    if ts.startswith(("$$", "\x60\x60\x60", "~~~", "#", "|", "<a id=", "<div", "</", "![")):
        return False
    if ts.endswith("|") or ts.endswith("$$"):
        return False
    if re.search(r'(\\blacksquare|\\square|□|■)\s*\$?\s*$', t):
        return False
    return t[-1] not in _TERMINAL


def _display_end(lines, j):
    n = len(lines)
    k = j
    while k < n and not lines[k].strip():
        k += 1
    if k >= n:
        return None
    if re.match(r'^\s*<a id="eq-[^"]+"></a>\s*$', lines[k]):
        k += 1
        while k < n and not lines[k].strip():
            k += 1
        if k >= n:
            return None
    if lines[k].strip() == "$$":
        k += 1
        while k < n and lines[k].strip() != "$$":
            k += 1
        return k if k < n else None
    st = lines[k].strip()
    if st.startswith("$$") and st.endswith("$$") and len(st) > 4:
        return k
    return None


def _parse_float(lines, i):
    m = _ANCHOR_RE.match(lines[i].rstrip("\n"))
    if not m:
        return None
    indent = m.group(1)
    n = len(lines)
    j = i
    last = i
    saw_float = False
    while j < n:
        raw = lines[j]
        if not raw.strip():
            j += 1
            continue
        st = raw.lstrip()
        if re.match(r'^<a id="[^"]+"></a>$', st):
            if st.startswith('<a id="eq-'):
                break
            j += 1
            last = j - 1
            continue
        if st.startswith("![") or st.startswith("<img"):
            saw_float = True
            j += 1
            last = j - 1
            continue
        if _CAPTION_RE.match(st) or _READ_RE.match(st):
            saw_float = True
            j += 1
            last = j - 1
            continue
        if st.startswith("|") or st.startswith("<table") or st.startswith("</table"):
            saw_float = True
            j += 1
            last = j - 1
            continue
        break
    if not saw_float:
        return None
    while last > i and not lines[last].strip():
        last -= 1
    return i, last + 1, indent


def fix_split_floats(text, stats=None):
    trailing_nl = text.endswith("\n")
    lines = text.split("\n")
    if trailing_nl:
        lines = lines[:-1]
    if stats is None:
        stats = collections.Counter()

    cands = []
    for i, ln in enumerate(lines):
        if not _ANCHOR_RE.match(ln.rstrip("\n")) or i == 0:
            continue
        p = i - 1
        while p >= 0 and not lines[p].strip():
            p -= 1
        if p < 0 or not _mid_sentence(lines[p]):
            continue
        cands.append((i, p))

    for i, p in reversed(cands):
        parsed = _parse_float(lines, i)
        if not parsed:
            stats["skip_unparsed"] += 1
            continue
        bstart, bend, indent = parsed
        j = bend
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines):
            stats["skip_eof"] += 1
            continue

        disps = []
        k = j
        while True:
            de = _display_end(lines, k)
            if de is None:
                break
            disps.append((k, de))
            k = de + 1
            while k < len(lines) and not lines[k].strip():
                k += 1
        cont = k
        if cont >= len(lines):
            stats["skip_nocont"] += 1
            continue
        cst = lines[cont].lstrip()
        if cst.startswith(("\x60\x60\x60", "#", "![", "<a id", "$$")):
            stats["skip_weird_cont"] += 1
            continue

        blk = []
        for t in lines[bstart:bend]:
            if not t.strip():
                blk.append("")
            elif indent and not t.startswith(indent):
                blk.append(indent + t.lstrip())
            else:
                blk.append(t)

        if not disps:
            cend = cont
            while cend + 1 < len(lines) and lines[cend + 1].strip():
                cend += 1
            prev_t = lines[p].rstrip()
            parts = [lines[q].strip() for q in range(cont, cend + 1)]
            cont_t = parts[0]
            for extra in parts[1:]:
                if cont_t and extra and cont_t[-1].isascii() and cont_t[-1].isalnum() \
                        and extra[0].isascii() and extra[0].isalnum():
                    cont_t += " " + extra
                else:
                    cont_t += extra
            if (prev_t.endswith("$") and not prev_t.endswith("$$")
                    and cont_t.startswith("$") and not cont_t.startswith("$$")):
                # the figure split one inline formula in two
                merged = prev_t[:-1] + cont_t[1:]
            elif (prev_t and cont_t and prev_t[-1].isascii() and prev_t[-1].isalnum()
                  and cont_t[0].isascii() and cont_t[0].isalnum()):
                merged = prev_t + " " + cont_t
            else:
                merged = prev_t + cont_t
            # keep any display formula attached to the merged paragraph
            ins_end = cend
            while True:
                tail = lines[ins_end].rstrip()
                if tail and tail[-1] not in ".!?。！？":
                    de = _display_end(lines, ins_end + 1)
                    if de is not None:
                        ins_end = de
                        continue
                break
            disp_part = lines[cend + 1:ins_end + 1]
            new = disp_part + ["", *blk]
            after = lines[ins_end + 1] if ins_end + 1 < len(lines) else None
            if after is not None and after.strip():
                new.append("")
            lines[p] = merged
            lines[p + 1:ins_end + 1] = new
            stats["merged"] += 1
        else:
            marker = bool(re.match(r'^\*\*(证明|证)\.\*\*', lines[cont].strip()))
            if marker:
                # insert the float right after the display formula, before 证明
                ins_end = disps[-1][1]
            else:
                cend = cont
                while cend + 1 < len(lines) and lines[cend + 1].strip():
                    cend += 1
                ins_end = cend
                while True:
                    tail = lines[ins_end].rstrip()
                    if tail and tail[-1] in "：:，,、":
                        de = _display_end(lines, ins_end + 1)
                        if de is not None:
                            ins_end = de
                            continue
                    break
            dstart = disps[0][0]
            if p + 2 <= dstart - 1:
                del lines[p + 2:dstart]
                shift = dstart - (p + 2)
                ins_end -= shift
            if p + 1 >= len(lines) or lines[p + 1].strip():
                lines.insert(p + 1, "")
                ins_end += 1
            new = ["", *blk]
            after = lines[ins_end + 1] if ins_end + 1 < len(lines) else None
            if after is not None and after.strip():
                new.append("")
            lines[ins_end + 1:ins_end + 1] = new
            stats["display_moved"] += 1

    out = "\n".join(lines) + ("\n" if trailing_nl else "")
    return out


_FENCE_OPEN_RE = re.compile(r'^([ \t]*)(\x60{3,}|~{3,})(.*)$')
_FENCE_CLOSE_RE = re.compile(r'^([ \t]*)(\x60{3,}|~{3,})\s*$')


def fix_list_code_fences(text, stats=None):
    """Indent code fences that sit inside a list item.

    The converter resolves block placeholders after Pandoc has indented the
    placeholder line, so an opening fence inside a list gets the list
    indentation while the code lines and closing fence stay at column 0.
    GitHub ends the list at that closing fence and treats the following
    indented paragraphs or display formulas as an indented code block.
    """
    if stats is None:
        stats = collections.Counter()
    lines = text.split("\n")
    n = len(lines)
    i = 0
    while i < n:
        m = _FENCE_OPEN_RE.match(lines[i])
        if not m:
            i += 1
            continue
        ind = len(m.group(1))
        fence = m.group(2)
        j = i + 1
        while j < n:
            mc = _FENCE_CLOSE_RE.match(lines[j])
            if mc and mc.group(2)[0] == fence[0] and len(mc.group(2)) >= len(fence):
                break
            j += 1
        if j >= n:
            break
        if ind > 0:
            cind = len(_FENCE_CLOSE_RE.match(lines[j]).group(1))
            body_ind = [len(ln) - len(ln.lstrip(" "))
                        for ln in lines[i + 1:j] if ln.strip()]
            min_body = min(body_ind) if body_ind else ind
            if cind < ind or min_body < ind:
                pad = " " * ind
                for k in range(i + 1, j):
                    if lines[k].strip():
                        lines[k] = pad + lines[k]
                lines[j] = pad + lines[j].lstrip(" ")
                stats["list_code_indent"] += 1
        i = j + 1
    return "\n".join(lines)


def fix_list_display_math(text, stats=None):
    """Avoid GitHub's list + inline-math vs display-math conflict.

    When a list contains any inline math, GitHub stops rendering indented
    $$...$$ blocks in that list.  Such blocks are rewritten as a paragraph
    holding the formula in inline code-math syntax inside the same list item.
    """
    if stats is None:
        stats = collections.Counter()
    lines = text.split("\n")
    n = len(lines)
    fenced = _fence_flags(lines)
    list_re = re.compile(r'^(\s*)(?:\d+\.|[-*+])\s')

    # First repair display blocks left at column 0 inside a list item.  The
    # converter emits $$ blocks unindented; inside a list such a block ends
    # the list, so the display formula is pulled out and the following
    # indented list text becomes an indented code block (GitHub shows the
    # "<a id>" and the inline math as literal code).  Rewrite the block as a
    # code-math paragraph at the item's content column, which GitHub renders
    # inside a list even when the item contains other inline math.
    orphans = []
    q = 0
    while q < n:
        if fenced[q] or lines[q].strip() != "$$":
            q += 1
            continue
        r = q + 1
        while r < n and (fenced[r] or lines[r].strip() != "$$"):
            r += 1
        if r >= n:
            break
        if lines[q][:1] not in (" ", "\t"):
            p = q - 1
            while p >= 0 and not lines[p].strip():
                p -= 1
            if p >= 0 and not fenced[p]:
                pt = lines[p].strip()
                ind = len(lines[p]) - len(lines[p].lstrip(" "))
                if ind > 0 and pt.startswith("<a id=") and pt.endswith("</a>"):
                    orphans.append((p, q, r, ind))
        q = r + 1
    # Repair top to bottom: a nested item may contain several such blocks, and
    # converting an earlier one to an indented paragraph lets the walk-back
    # for the next block reach the actual list marker.
    shift = 0
    for p, q, r, indent in orphans:
        cq, cr = q - shift, r - shift
        content = " ".join(t.strip() for t in lines[cq + 1:cr] if t.strip())
        if not content:
            continue
        lines[cq:cr + 1] = [" " * indent + _code_math(content)]
        shift += r - q
        stats["list_display_orphan"] += 1
    if orphans:
        n = len(lines)

    ranges = []
    i = 0
    while i < n:
        if fenced[i]:
            i += 1
            continue
        m = list_re.match(lines[i])
        if m and len(m.group(1).expandtabs()) <= 3:
            j = i + 1
            prev_blank = False
            while j < n:
                ln = lines[j]
                if not ln.strip():
                    prev_blank = True
                    j += 1
                    continue
                if fenced[j]:
                    prev_blank = False
                    j += 1
                    continue
                ind = len(ln) - len(ln.lstrip(" "))
                if ind > 0 or list_re.match(ln):
                    prev_blank = False
                    j += 1
                    continue
                if not prev_blank:
                    # lazy continuation line inside the list item (e.g. the
                    # body of an indented display formula)
                    j += 1
                    continue
                break
            ranges.append((i, j))
            i = j if j > i else i + 1
            continue
        i += 1

    for la, lb in reversed(ranges):
        blocks = []
        k = la
        while k < lb:
            st = lines[k].strip()
            if not fenced[k] and st.startswith("$$"):
                if len(st) > 4 and st.endswith("$$"):
                    blocks.append((k, k))
                    k += 1
                    continue
                m2 = k + 1
                while m2 < lb and lines[m2].strip() != "$$":
                    m2 += 1
                if m2 < lb:
                    blocks.append((k, m2))
                    k = m2 + 1
                    continue
            k += 1
        if not blocks:
            continue
        in_block = set()
        for a, b in blocks:
            for q in range(a, b + 1):
                in_block.add(q)
        has_inline = False
        for q in range(la, lb):
            if q in in_block or fenced[q]:
                continue
            if "$" in lines[q]:
                has_inline = True
                break
        if not has_inline:
            continue
        for a, b in reversed(blocks):
            indent = lines[a][:len(lines[a]) - len(lines[a].lstrip(" "))]
            if a == b:
                st = lines[a].strip()
                content = st[2:-2].strip()
            else:
                parts = [lines[q].strip() for q in range(a + 1, b) if lines[q].strip()]
                content = " ".join(parts)
            if not content:
                continue
            lines[a:b + 1] = [indent + _code_math(content)]
            stats["list_display_inline"] += 1
    return "\n".join(lines)


def fix_display_math_blocks(text, stats=None):
    """Keep the body of every $$...$$ block from being parsed as Markdown.

    GitHub turns a $$ paragraph into display math only if CommonMark leaves it
    as one paragraph.  Lines inside the body such as `` =`` (setext heading)
    or ``+ x`` (list item) split the paragraph before the math pass runs, so
    the formula stays raw.  Indenting every body line four spaces past the
    opening fence keeps it a plain paragraph continuation.
    """
    if stats is None:
        stats = collections.Counter()
    lines = text.split("\n")
    n = len(lines)
    fenced = _fence_flags(lines)
    i = 0
    while i < n:
        if fenced[i] or lines[i].strip() != "$$":
            i += 1
            continue
        j = i + 1
        while j < n and (fenced[j] or lines[j].strip() != "$$"):
            j += 1
        if j >= n:
            break
        indent = lines[i][:len(lines[i]) - len(lines[i].lstrip(" "))]
        want = indent + "    "
        changed = False
        for k in range(i + 1, j):
            if not lines[k].strip():
                continue
            t = lines[k].strip()
            t2 = _break_math_words(t)
            if t2 != t:
                stats["math_word_break"] += 1
                t = t2
            t2 = re.sub(
                r'\[([^\[\]\n]*)\]\(([^()\n]*)\)',
                lambda m: '\\lbrack ' + m.group(1) + '\\rbrack(' + m.group(2) + ')',
                t)
            if t2 != t:
                stats["display_linklike"] += 1
                t = t2
            t2 = re.sub(r'\x60\x60([^\x60\n]*)\x27\x27',
                        lambda m: '\u201c' + m.group(1) + '\u201d', t)
            if t2 != t:
                stats["display_quotes"] += 1
                t = t2
            nl = want + t
            if nl != lines[k]:
                lines[k] = nl
                changed = True
        if changed:
            stats["display_indent"] += 1
        i = j + 1
    return "\n".join(lines)


# ----------------------------------------------------------------------
# macros rejected by GitHub's client-side MathJax (math-renderer)
# ----------------------------------------------------------------------
# The GitHub page renderer refuses a whole formula when its source contains
# any of these control sequences (it renders "The following macros are not
# allowed: ...").  Redefine them with ordinary TeX/MathJax primitives:
#   \operatorname{arg}  -> \mathop{\mathrm{arg}}        (same operator spacing)
#   \operatorname*{arg} -> \mathop{\mathrm{arg}}\limits (limits under, as intended)
#   \phantom{-}         -> \hspace{0.777em}             (width of a math minus)
# The GitHub markdown API does not report this error, so the check is done
# on the source with the same substring rules as the client script.
_OPERATORNAME_RE = re.compile(r'\\operatorname(\*)?\s*\{([^{}]*)\}')
_PHANTOM_RE = re.compile(r'\\phantom\s*\{([^{}]*)\}')
# \bm is from the LaTeX bm package and is undefined in both GitHub's
# client-side MathJax and the MkDocs MathJax 3 setup (renders red \bm).
# \boldsymbol is AMS and gives the same bold-italic math symbol.
_BM_RE = re.compile(r'(?<!\\)((?:\\\\)*)\\bm(?![A-Za-z])')
# table_pipe rewrites "|g|" to "\\vertg\\vert"; a control word must not
# run into a following letter (TeX would look for the undefined macro
# \\vertg), so insert a space after \\vert / \\Vert before letters.
_VERT_WORD_RE = re.compile(r'(?<!\\)\\(Vert|vert)(?=[A-Za-z])')


def _replace_operatorname(m):
    star = m.group(1)
    arg = m.group(2)
    out = '\\mathop{\\mathrm{' + arg + '}}'
    if star:
        out += '\\limits'
    return out


def _replace_phantom(m):
    arg = m.group(1)
    if arg == '-':
        return '\\hspace{0.777em}'
    # The book only uses \phantom{-}; keep a safe invisible spacer otherwise.
    return '\\hspace{0.777em}'


def _replace_math_macros(s, stats):
    out = _OPERATORNAME_RE.sub(_replace_operatorname, s)
    n_op = len(_OPERATORNAME_RE.findall(s))
    if n_op:
        stats['math_operatorname'] += n_op
    n_star = sum(1 for m in _OPERATORNAME_RE.finditer(s) if m.group(1))
    if n_star:
        stats['math_operatorname_star'] += n_star
    n_ph = len(_PHANTOM_RE.findall(out))
    if n_ph:
        out = _PHANTOM_RE.sub(_replace_phantom, out)
        stats['math_phantom'] += n_ph
    n_bm = len(_BM_RE.findall(out))
    if n_bm:
        out = _BM_RE.sub(lambda m: m.group(1) + r'\boldsymbol', out)
        stats['math_bm'] += n_bm
    n_vb = len(_VERT_WORD_RE.findall(out))
    if n_vb:
        out = _VERT_WORD_RE.sub(lambda m: '\\' + m.group(1) + ' ', out)
        stats['math_vert_word_break'] += n_vb
    return out


def _math_spans_typed(s):
    """Return (display, inline, code_math) spans of math constructs in *s*."""
    n = len(s)
    # Fenced code lines are never math.
    skip = bytearray(n)
    lines = s.split('\n')
    fenced = _fence_flags(lines)
    off = 0
    for idx, ln in enumerate(lines):
        if fenced[idx]:
            _mark(skip, off, off + len(ln), n)
        off += len(ln) + 1

    mask, code_math, inline_code, _links = _scan_regions(s)
    for a, b in inline_code:
        _mark(skip, a, b, n)
    for a, b in code_math:
        _mark(skip, a, b, n)

    display = []
    # display math $$...$$
    i = 0
    while i < n - 1:
        if not skip[i] and s[i] == '$' and s[i + 1] == '$':
            j = i + 2
            found = -1
            while j < n - 1:
                if not skip[j] and s[j] == '$' and s[j + 1] == '$':
                    found = j
                    break
                j += 1
            if found >= 0:
                display.append((i, found + 2))
                i = found + 2
                continue
        i += 1
    inline = _inline_spans(s, mask)
    return display, inline, code_math


def _math_region_spans(s):
    """Spans of every math construct in *s* (display, inline and code math)."""
    display, inline, code_math = _math_spans_typed(s)
    spans = display + inline + code_math
    spans.sort()
    return spans


def fix_math_macros(text, stats=None):
    if stats is None:
        stats = collections.Counter()
    spans = _math_region_spans(text)
    for a, b in reversed(spans):
        old = text[a:b]
        new = _replace_math_macros(old, stats)
        if new != old:
            text = text[:a] + new + text[b:]
    return text


# ----------------------------------------------------------------------
# \tag inside \begin{aligned} (MathJax: "\tag not allowed in aligned")
# ----------------------------------------------------------------------
_ALIGNED_TOK_RE = re.compile(
    r'\\(begin|end)\s*\{aligned\}|\\tag\*?\s*\{[^{}]*\}')


def _move_aligned_tags(seg):
    r"""Fix \tag placement in aligned environments.

    A single \tag inside aligned is moved to just after \end{aligned}.
    When an aligned block carries two or more tags (one per equation row, as
    produced from LaTeX align with several \label), moving them all after
    the environment makes MathJax raise "Multiple \tag"; such a block is
    turned into an align environment instead, where each row keeps its tag.
    """
    stack = []
    envs = []
    for m in _ALIGNED_TOK_RE.finditer(seg):
        tok = m.group(0)
        if tok.startswith('\\begin'):
            node = {'bs': m.start(), 'be': m.end(), 'es': None, 'ee': None,
                    'tags': []}
            stack.append(node)
            envs.append(node)
        elif tok.startswith('\\end'):
            if stack:
                node = stack.pop()
                node['es'] = m.start()
                node['ee'] = m.end()
        elif stack:
            stack[-1]['tags'].append((m.start(), m.end(), tok))
    edits = []
    moved = 0
    to_align = 0
    for node in envs:
        if node['es'] is None:
            continue
        nt = len(node['tags'])
        if nt >= 2:
            edits.append((node['bs'], node['be'], '\\begin{align}'))
            edits.append((node['es'], node['ee'], '\\end{align}'))
            to_align += 1
        elif nt == 1:
            ts, te, tok = node['tags'][0]
            rs = ts
            while rs > node['be'] and seg[rs - 1] in ' \t':
                rs -= 1
            edits.append((rs, te, ''))
            edits.append((node['ee'], node['ee'], ' ' + tok))
            moved += 1
    if not edits:
        return seg, 0, 0
    edits.sort(key=lambda x: x[0], reverse=True)
    for s0, e0, new in edits:
        seg = seg[:s0] + new + seg[e0:]
    return seg, moved, to_align


def fix_aligned_tags(text, stats=None):
    if stats is None:
        stats = collections.Counter()
    spans = _math_region_spans(text)
    for a, b in reversed(spans):
        old = text[a:b]
        new, n, k = _move_aligned_tags(old)
        if n:
            stats['aligned_tag_moved'] += n
        if k:
            stats['aligned_tags_to_align'] += k
        if new != old:
            text = text[:a] + new + text[b:]
    return text


# ----------------------------------------------------------------------
# legacy aligned blocks followed by several \tag{...} (Multiple \tag)
# ----------------------------------------------------------------------
# Earlier output moved every tag of a multi-row equation after
# \end{aligned}, producing "Multiple \tag" on GitHub.  Turn such a block
# into an align environment and put each tag back on its own row.  Most
# formulas have one tag per row; the few where one tag covers several rows
# are listed here by tag label -> 0-based row index.
_MULTI_TAG_ROW_OVERRIDES = {
    '4A.12': 1, '4A.13': 3,
    '24.14': 0, '24.15': 2,
}


def _find_env_end(seg, pos, name):
    r"""Return the start of the \end{name} matching an already opened env."""
    depth = 1
    tok_re = re.compile(r'\\(begin|end)\s*\{' + re.escape(name) + r'\}')
    while True:
        m = tok_re.search(seg, pos)
        if not m:
            return None
        if m.group(1) == 'begin':
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return m.start()
        pos = m.end()


def _fix_one_multi_aligned(seg, stats):
    m = re.search(r'\\begin\{aligned\}', seg)
    if not m:
        return seg
    end_start = _find_env_end(seg, m.end(), 'aligned')
    if end_start is None:
        return seg
    end_tok = re.compile(r'\\end\{aligned\}').match(seg, end_start)
    end_end = end_tok.end()
    tags = []
    i = end_end
    while True:
        j = i
        while j < len(seg) and seg[j] in ' \t\r\n':
            j += 1
        tag_m = re.match(r'\\tag\*?\s*\{[^{}]*\}', seg[j:])
        if not tag_m:
            break
        tags.append(tag_m.group(0))
        i = j + tag_m.end()
    if len(tags) < 2:
        return seg
    content = seg[m.end():end_start]
    lines = content.splitlines(keepends=True)
    # top-level rows: lines ending in \ outside nested environments
    rows = []
    depth = 0
    row_start = 0
    for idx, line in enumerate(lines):
        depth += len(re.findall(r'\\begin\s*\{', line))
        depth -= len(re.findall(r'\\end\s*\{', line))
        s = line.rstrip('\r\n')
        if depth == 0 and s.rstrip().endswith('\\\\'):
            rows.append((idx, True))
            row_start = idx + 1
    last_idx = None
    for idx in range(len(lines) - 1, row_start - 1, -1):
        if lines[idx].strip():
            last_idx = idx
            break
    if last_idx is not None:
        rows.append((last_idx, False))
    labels = [re.search(r'\{([^{}]*)\}', t).group(1) for t in tags]
    if len(tags) == len(rows):
        row_for = list(range(len(tags)))
    else:
        row_for = [_MULTI_TAG_ROW_OVERRIDES.get(lbl) for lbl in labels]
        if (any(x is None for x in row_for)
                or len(set(row_for)) != len(row_for)
                or any(x >= len(rows) for x in row_for)):
            return seg
    for tag_text, row_idx in zip(tags, row_for):
        li, has_break = rows[row_idx]
        line = lines[li]
        body = line.rstrip('\r\n')
        nl = line[len(body):]
        if has_break:
            base = body.rstrip()[:-2].rstrip()
            lines[li] = base + ' ' + tag_text + '\\\\' + nl
        else:
            lines[li] = body.rstrip() + ' ' + tag_text + nl
    new_content = ''.join(lines)
    out = (seg[:m.start()] + '\\begin{align}' + new_content
           + '\\end{align}' + seg[i:])
    stats['multi_aligned_tag_to_align'] += 1
    return out


def fix_multi_aligned_tags(text, stats=None):
    if stats is None:
        stats = collections.Counter()
    spans = _math_region_spans(text)
    for a, b in reversed(spans):
        old = text[a:b]
        new = old
        for _ in range(4):
            nxt = _fix_one_multi_aligned(new, stats)
            if nxt == new:
                break
            new = nxt
        if new != old:
            text = text[:a] + new + text[b:]
    return text


# ----------------------------------------------------------------------
# aligned/align whose first content starts with "[" (MathJax optional arg)
# ----------------------------------------------------------------------
def _fix_aligned_leading_brackets_in(seg, stats):
    edits = []
    for m in re.finditer(r'\\begin\{(aligned|align)(\*?)\}', seg):
        name = m.group(1) + m.group(2)
        end_start = _find_env_end(seg, m.end(), name)
        if end_start is None:
            continue
        content = seg[m.end():end_start]
        if re.match(r'\s*\[', content) and ']' not in content:
            edits.append(m.end())
    if not edits:
        return seg
    for pos in sorted(edits, reverse=True):
        seg = seg[:pos] + '{}' + seg[pos:]
        stats['aligned_leading_bracket'] += 1
    return seg


def fix_aligned_leading_bracket(text, stats=None):
    if stats is None:
        stats = collections.Counter()
    spans = _math_region_spans(text)
    for a, b in reversed(spans):
        old = text[a:b]
        new = _fix_aligned_leading_brackets_in(old, stats)
        if new != old:
            text = text[:a] + new + text[b:]
    return text


# ----------------------------------------------------------------------
# matrix row break "\\" followed by a "{...}" group (CommonMark eats it)
# ----------------------------------------------------------------------
_MATRIX_ENVS = {
    'pmatrix', 'bmatrix', 'Bmatrix', 'vmatrix', 'Vmatrix',
    'matrix', 'smallmatrix', 'cases', 'array', 'subarray',
}


def _fix_matrix_rowbreak_brace_in(seg, stats):
    stack = []
    regions = []
    for m in re.finditer(r'\\(begin|end)\s*\{([A-Za-z*]+)\}', seg):
        if m.group(1) == 'begin':
            stack.append((m.group(2), m.end()))
        elif stack and stack[-1][0] == m.group(2):
            name, cstart = stack.pop()
            if name in _MATRIX_ENVS:
                regions.append((cstart, m.start()))
    if not regions:
        return seg
    edits = []
    for a, b in regions:
        i = a
        while i < b:
            if seg[i] != '\\':
                i += 1
                continue
            j = i
            while j < b and seg[j] == '\\':
                j += 1
            k = j - i
            if k == 2 and j < b and seg[j] == '{':
                # A row break "\\" followed by a braced cell.  A literal
                # "\{" also appears as two backslashes in the escaped file,
                # so require the brace group to be a whole cell: the token
                # before it ends a cell and the group closes into a row end,
                # alignment mark or environment end.
                p0 = i - 1
                while p0 >= a and seg[p0] in ' \t\r\n':
                    p0 -= 1
                prev_ok = p0 < a or seg[p0] in '}]&'
                prev_ok = prev_ok or (seg[p0] == '\\' and p0 > a and seg[p0 - 1] == '\\')
                depth = 1
                p = j + 1
                close = None
                while p < b and depth:
                    c = seg[p]
                    if c == '\\':
                        q = p
                        while q < b and seg[q] == '\\':
                            q += 1
                        if q < b and seg[q] in '{}':
                            p = q + 1
                            continue
                        p = q
                        continue
                    if c == '{':
                        depth += 1
                    elif c == '}':
                        depth -= 1
                        if depth == 0:
                            close = p
                            break
                    p += 1
                if close is not None and prev_ok:
                    q = close + 1
                    while q < b and seg[q] in ' \t\r\n':
                        q += 1
                    rest = seg[q:q + 8]
                    next_ok = (q >= b or rest.startswith('\\\\')
                               or rest.startswith('&')
                               or rest.startswith('\\end')
                               or rest.startswith('\\cr')
                               or rest.startswith('\\hline'))
                    if next_ok:
                        edits.append(i + 2)
            i = j if j > i else i + 1
    if not edits:
        return seg
    for pos in sorted(edits, reverse=True):
        seg = seg[:pos] + '\n    ' + seg[pos:]
        stats['matrix_rowbreak_brace'] += 1
    return seg


def fix_matrix_rowbreak_brace(text, stats=None):
    if stats is None:
        stats = collections.Counter()
    spans = _math_region_spans(text)
    for a, b in reversed(spans):
        old = text[a:b]
        new = _fix_matrix_rowbreak_brace_in(old, stats)
        if new != old:
            text = text[:a] + new + text[b:]
    return text


# ----------------------------------------------------------------------
# inline math whose \text{...} contains nested $...$
# ----------------------------------------------------------------------
def fix_inline_text_dollars(text, stats=None):
    """Rewrite inline math with $...$ inside \\text{...}.

    GitHub's inline math scanner (and MkDocs' arithmatex) stops at the nested
    $, splitting one formula into two broken fragments.  Rewrite
    \\text{...$X$...} as \\text{...}X\\text{...} so the whole formula stays
    a single inline math span on both renderers.
    """
    if stats is None:
        stats = collections.Counter()
    mask, code_math, inline_code, _links = _scan_regions(text)
    protected = sorted(code_math + inline_code)
    starts = [a for a, _b in protected]
    pat = re.compile(
        r'(?<!\$)\$([^$\n]*?\\text\{[^{}$\n]*\$[^{}$\n]*\$[^{}$\n]*\}[^$\n]*?)\$(?!\$)')
    inner_re = re.compile(
        r'\\text\{([^{}$\n]*)\$([^{}$\n]+)\$([^{}$\n]*)\}')

    def repl_seg(m):
        def tr(mm):
            return ('\\text{' + mm.group(1) + '}' + mm.group(2)
                    + '\\text{' + mm.group(3) + '}')
        return '$' + inner_re.sub(tr, m.group(1)) + '$'

    edits = []
    for m in pat.finditer(text):
        if _contains_matched(starts, m.start(), m.end()):
            continue
        new = repl_seg(m)
        if new != m.group(0):
            edits.append((m.start(), m.end(), new))
            stats['inline_text_dollar'] += 1
    for a, b, new in reversed(edits):
        text = text[:a] + new + text[b:]
    return text


# ----------------------------------------------------------------------
# protect TeX punctuation / asterisks from the CommonMark layer
# ----------------------------------------------------------------------
# GitHub parses Markdown escapes and emphasis inside inline/display math
# before MathJax sees the TeX.  A single "\," becomes ",", "\{" becomes
# "{", "\|" becomes "|", "\%" becomes "%", and two "*" pair into
# emphasis (turning "\pi^*" into "\pi^_").  Doubling the backslash in
# front of CommonMark punctuation (except a line-break "\\") and
# escaping bare "*" makes the TeX survive unchanged.  Code-math spans are
# protected by backticks and are intentionally left alone.
_MD_PUNCT = set('!"#$%&' + chr(39) + '()+,-./:;<=>?@[]^_' + chr(96) + '{|}~')
_MD_PUNCT_CLASS = '[' + ''.join(re.escape(c) for c in sorted(_MD_PUNCT)) + ']'
_BS_PUNCT_RE = re.compile(r'(\\+)(' + _MD_PUNCT_CLASS + ')')
_STAR_RE = re.compile(r'(?<!\\)\*')
_ROW2_RE = re.compile(r'(?<!\\)\\\\(?!\\)(?=[A-Za-z0-9 +.()&-])')
_ROW3_RE = re.compile(r'(?<!\\)\\\\(\\[A-Za-z])')


def _escape_math_for_github(seg, stats):
    def bs_repl(m):
        run = m.group(1)
        ch = m.group(2)
        n = len(run)
        if ch == '[':
            if n in (1, 2):
                stats['math_backslash_escape'] += 1
                return run * 2 + ch
            return m.group(0)
        if ch == '_':
            # keep an odd backslash run so the emphasis scanner (and
            # CommonMark) sees the underscore as escaped
            if n == 1:
                stats['math_backslash_escape'] += 1
                return run * 3 + ch
            return m.group(0)
        if n == 1:
            stats['math_backslash_escape'] += 1
            return run * 2 + ch
        return m.group(0)

    def row2_repl(m):
        stats['math_row_break_escape'] += 1
        return '\\\\\\\\'

    def row3_repl(m):
        stats['math_row_break_escape'] += 1
        return '\\\\\\\\ ' + m.group(1)

    seg = _ROW2_RE.sub(row2_repl, seg)
    seg = _ROW3_RE.sub(row3_repl, seg)
    out = _BS_PUNCT_RE.sub(bs_repl, seg)

    def star_repl(m):
        stats['math_star_escape'] += 1
        return '\\' + '*'

    return _STAR_RE.sub(star_repl, out)


def fix_math_escapes(text, stats=None):
    if stats is None:
        stats = collections.Counter()
    display, inline, _code = _math_spans_typed(text)
    spans = sorted(display + inline)
    for a, b in reversed(spans):
        old = text[a:b]
        new = _escape_math_for_github(old, stats)
        if new != old:
            text = text[:a] + new + text[b:]
    return text


_TEXT_MODE_CMDS = {
    'text', 'texttt', 'textrm', 'textbf', 'textit', 'textsf', 'textnormal',
    'mbox', 'textup', 'textsl', 'textsc',
}


def _replace_lt_in_math(seg, stats):
    """Rewrite raw "<" in one math span.

    Outside text-mode commands it becomes \\lt (TeX relation, works in math
    mode).  Inside \\text{...}/\\texttt{...} it becomes \\textless, because
    MathJax rejects \\lt in text mode.
    """
    out = []
    stack = []  # True for a brace group opened in text mode
    i = 0
    n = len(seg)
    while i < n:
        c = seg[i]
        if c == '\\':
            j = i + 1
            while j < n and seg[j].isalpha():
                j += 1
            if j > i + 1:
                cmd = seg[i + 1:j]
                out.append(seg[i:j])
                i = j
                if cmd in _TEXT_MODE_CMDS:
                    k = i
                    while k < n and seg[k] in ' \t':
                        out.append(seg[k])
                        k += 1
                    if k < n and seg[k] == '{':
                        out.append('{')
                        stack.append(True)
                        i = k + 1
                    else:
                        i = k
                continue
            # control symbol such as \\ or \,
            out.append(seg[i:i + 2])
            i += 2
            continue
        if c == '{':
            stack.append(False)
            out.append(c)
            i += 1
            continue
        if c == '}':
            if stack:
                stack.pop()
            out.append(c)
            i += 1
            continue
        if c == '<':
            stats['math_lt'] += 1
            if any(stack):
                out.append('\\textless ')
            else:
                nxt = seg[i + 1:i + 2]
                if nxt and nxt.isascii() and nxt.isalpha():
                    out.append('\\lt ')
                else:
                    out.append('\\lt')
            i += 1
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def fix_math_less_than(text, stats=None):
    """Replace raw "<" in math so DOMPurify cannot read it as an HTML tag.

    GitHub's client sanitizes the formula text with DOMPurify before MathJax
    sees it; "<" followed by a letter (e.g. i<j) starts an HTML tag and the
    rest of the formula is dropped.
    """
    if stats is None:
        stats = collections.Counter()
    spans = _math_region_spans(text)
    for a, b in reversed(spans):
        old = text[a:b]
        if '<' not in old:
            continue
        new = _replace_lt_in_math(old, stats)
        if new != old:
            text = text[:a] + new + text[b:]
    return text


_FLOAT_ANCHOR_RE = re.compile(r'^([ \t]+)<a id="(?:fig|tbl)-[^"]+"></a>\s*$')


def fix_indented_float_blocks(text, stats=None):
    """Keep an image/caption float inside its list item.

    When a float lives in an indented list item, the converter keeps the
    anchor indented but may leave the following image and caption at column
    0.  That ends the list early; a later indented list item then turns into
    an indented code block (its inline math is shown literally).  Re-indent
    the image and the caption to the anchor's indentation.
    """
    if stats is None:
        stats = collections.Counter()
    lines = text.split("\n")
    n = len(lines)
    fixed = 0
    i = 0
    while i < n:
        m = _FLOAT_ANCHOR_RE.match(lines[i])
        if not m:
            i += 1
            continue
        indent = m.group(1)
        j = i + 1
        while j < n and not lines[j].strip():
            j += 1
        if j >= n or not lines[j].lstrip().startswith("![") or lines[j].startswith(indent):
            i += 1
            continue
        lines[j] = indent + lines[j].lstrip()
        fixed += 1
        k = j + 1
        while k < n and not lines[k].strip():
            k += 1
        if k < n and lines[k].lstrip().startswith(("**图", "**表")) and not lines[k].startswith(indent):
            lines[k] = indent + lines[k].lstrip()
            fixed += 1
        i = j + 1
    if fixed:
        stats["indented_float_indent"] += fixed
    return "\n".join(lines)


def fix_markdown(text, stats=None):
    if stats is None:
        stats = collections.Counter()
    text = fix_footnotes(text, stats)
    text = fix_split_floats(text, stats)
    text = fix_indented_float_blocks(text, stats)
    text = fix_list_code_fences(text, stats)
    text = fix_list_display_math(text, stats)
    text = fix_display_math_blocks(text, stats)
    text = fix_inline_text_dollars(text, stats)
    text = fix_inline_math(text, stats)
    text = fix_math_macros(text, stats)
    text = fix_aligned_tags(text, stats)
    text = fix_multi_aligned_tags(text, stats)
    text = fix_math_escapes(text, stats)
    text = fix_aligned_leading_bracket(text, stats)
    text = fix_matrix_rowbreak_brace(text, stats)
    text = fix_math_less_than(text, stats)
    return text
