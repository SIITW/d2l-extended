# -*- coding: utf-8 -*-
"""Repair CommonMark emphasis that fails the CJK punctuation flanking rule.

CommonMark decides whether a run of asterisks can open or close emphasis from
the characters immediately around it.  When bold text ends with Chinese
punctuation and is directly followed by a CJK character (**形状：**在), the
closing run is not right-flanking and the asterisks are rendered literally.
The same happens for an opening run that is directly followed by punctuation
(for example a math span) after a CJK character (为**$L$-光滑的**).

The fix keeps the source readable:

* closing run: move the final punctuation mark behind the closing run when that
  is safe (**形状：**在 becomes **形状**：在); paired brackets/quotes fall back
  to inline HTML so the bold extent stays balanced;
* opening run: wrap the span in <strong> / <em> so the delimiter no longer
  depends on the flanking rule.

Fenced code, inline code, math, raw HTML, links and escaped asterisks are left
untouched.
"""

import re
import unicodedata

_ASCII_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_\x60{|}~")
_CLOSERS = set("）］】》」』”’〕〉〗〙〛)]}")
_CLOSER_TAGS = {2: "strong", 3: "strong", 1: "em"}


def _is_ws(ch):
    return ch.isspace() or unicodedata.category(ch) == "Zs"


def _is_punct(ch):
    return ch in _ASCII_PUNCT or unicodedata.category(ch)[0] in ("P", "S")


def _mask_regions(s):
    n = len(s)
    mask = bytearray(n)
    lines = s.split("\n")
    offs = []
    o = 0
    for ln in lines:
        offs.append(o)
        o += len(ln) + 1
    fence = None
    for idx, ln in enumerate(lines):
        st = ln.lstrip()
        if fence is None:
            m = re.match(r"^(\x60{3,}|~{3,})", st)
            if m:
                fence = m.group(1)
                a = offs[idx]
                for k in range(a, min(a + len(ln), n)):
                    mask[k] = 1
        else:
            a = offs[idx]
            for k in range(a, min(a + len(ln), n)):
                mask[k] = 1
            if re.match(r"^" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*$", st):
                fence = None

    def mark(a, b):
        for k in range(a, min(b, n)):
            mask[k] = 1

    for m in re.finditer(r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)", s, re.S):
        mark(m.start(), m.end())
    for m in re.finditer(r"(\x60+)([^\x60\n]|(?<=\x60)\x60(?!\x60))*?\1", s):
        mark(m.start(), m.end())
    for m in re.finditer(r"(?<!\$)\$(?!\$)(?:\\.|[^$\n\\])+?\$(?!\$)", s):
        mark(m.start(), m.end())
    for m in re.finditer(r"<!--.*?-->|<[^>\n]+>", s, re.S):
        mark(m.start(), m.end())
    for m in re.finditer(r"!?\[[^\]\n]*\]\([^)\n]*\)|!?\[[^\]\n]*\]\[[^\]\n]*\]", s):
        mark(m.start(), m.end())
    for m in re.finditer(r"\\\*", s):
        mark(m.start(), m.end())
    return mask


def _get_runs(text, mask):
    n = len(text)
    runs = []
    i = 0
    while i < n:
        if text[i] == "*" and not mask[i]:
            j = i
            while j < n and text[j] == "*" and not mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    out = []
    for a, b in runs:
        before = text[a - 1] if a > 0 else "\n"
        after = text[b] if b < n else "\n"
        wsb = _is_ws(before)
        wsa = _is_ws(after)
        pb = _is_punct(before)
        pa = _is_punct(after)
        left = (not wsa) and ((not pa) or (wsb or pb))
        right = (not wsb) and ((not pb) or (wsa or pa))
        out.append((a, b, b - a, before, after, left, right))
    return out


def _blocks_of(text):
    lines = text.split("\n")
    offs = []
    o = 0
    for ln in lines:
        offs.append(o)
        o += len(ln) + 1
    blocks = []
    cur_start = None
    fence = None

    def flush(end):
        nonlocal cur_start
        if cur_start is not None:
            blocks.append((cur_start, end))
            cur_start = None

    for idx, ln in enumerate(lines):
        st = ln.lstrip()
        if fence is None and re.match(r"^(\x60{3,}|~{3,})", st):
            flush(offs[idx])
            fence = re.match(r"^(\x60{3,}|~{3,})", st).group(1)
            continue
        if fence is not None:
            if re.match(r"^" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*$", st):
                fence = None
            continue
        if ln.strip() == "":
            flush(offs[idx])
            continue
        if st.startswith("|"):
            flush(offs[idx])
            blocks.append((offs[idx], offs[idx] + len(ln)))
            continue
        if cur_start is None:
            cur_start = offs[idx]
    flush(len(text))
    return blocks


def fix_cjk_emphasis(text):
    """Return *text* with emphasis markers that break on CJK punctuation fixed."""
    mask = _mask_regions(text)
    runs = _get_runs(text, mask)
    repls = []
    for a, b in _blocks_of(text):
        pruns = [r for r in runs if a <= r[0] < b]
        for L in (1, 2, 3):
            sub = [r for r in pruns if r[2] == L]
            for k in range(0, len(sub) - 1, 2):
                op, cl = sub[k], sub[k + 1]
                if op[5] and cl[6]:
                    continue
                oa, ob = op[0], op[1]
                ca, cb = cl[0], cl[1]
                content = text[ob:ca]
                tag = _CLOSER_TAGS.get(L)
                m = "*" * L
                if not op[5]:
                    if tag is None:
                        continue
                    new = "<%s>%s</%s>" % (tag, content, tag)
                else:
                    last = content[-1] if content else ""
                    last_off = ca - 1
                    ok_move = (
                        bool(last)
                        and _is_punct(last)
                        and not mask[last_off]
                        and last not in _CLOSERS
                        and len(content) > 1
                        and not content[-2].isspace()
                    )
                    if ok_move:
                        new = m + content[:-1] + m + last
                    elif tag is not None:
                        new = "<%s>%s</%s>" % (tag, content, tag)
                    else:
                        continue
                repls.append((oa, cb, new))
    for start, end, new in sorted(repls, reverse=True):
        text = text[:start] + new + text[end:]
    return text
