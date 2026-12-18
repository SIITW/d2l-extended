"""Minimal BibTeX reader and formatter for the D2L Markdown build."""
import os
import re

ACCENTS = [
    ("\\'a", "á"), ("\\'e", "é"), ("\\'i", "í"), ("\\'o", "ó"), ("\\'u", "ú"), ("\\'y", "ý"),
    ("\\'c", "ć"), ("\\'n", "ń"), ("\\'s", "ś"), ("\\'\\i", "í"),
    ('\\"a', "ä"), ('\\"o', "ö"), ('\\"u', "ü"), ('\\"e', "ë"), ('\\"i', "ï"), ('\\"y', "ÿ"),
    (chr(92) + chr(96) + "a", "à"), (chr(92) + chr(96) + "e", "è"), (chr(92) + chr(96) + "i", "ì"), (chr(92) + chr(96) + "o", "ò"), (chr(92) + chr(96) + "u", "ù"),
    ("\\^a", "â"), ("\\^e", "ê"), ("\\^i", "î"), ("\\^o", "ô"), ("\\^u", "û"),
    ("\\~n", "ñ"), ("\\~a", "ã"), ("\\~o", "õ"), ("\\c{c}", "ç"), ("\\c c", "ç"),
    ("\\v{s}", "š"), ("\\v{c}", "č"), ("\\v{z}", "ž"), ("\\v{r}", "ř"),
    ("\\l", "ł"), ("\\L", "Ł"), ("\\o", "ø"), ("\\O", "Ø"), ("\\ss", "ß"), ("\\ae", "æ"), ("\\AE", "Æ"),
]


GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ",
    "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ",
    "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}

MATH_SYMS = (("\\cdot", "·"), ("\\times", "×"), ("\\le", "≤"), ("\\ge", "≥"), ("\\ne", "≠"),
             ("\\to", "→"), ("\\approx", "≈"), ("\\infty", "∞"), ("\\pm", "±"), ("\\ldots", "…"),
             ("\\cdots", "⋯"), ("\\dots", "…"), ("\\sum", "∑"), ("\\prod", "∏"), ("\\int", "∫"),
             ("\\partial", "∂"), ("\\nabla", "∇"), ("\\sim", "∼"), ("\\in", "∈"), ("\\mid", "|"),
             ("\\| ", "‖"), ("\\|", "‖"))


def math_to_text(s):
    """Turn the simple inline math found in BibTeX titles into Unicode text."""
    t = s.replace("\\\\", "\\")
    t = t.replace("{", "").replace("}", "")
    for k, v in MATH_SYMS:
        t = t.replace(k, v)
    def g(m):
        return GREEK.get(m.group(1), "")
    t = re.sub(r"\\([A-Za-z]+)", g, t)
    t = t.replace("^", "").replace("_", "").replace("\\", "")
    return t


def latex_to_text(s):
    if not s:
        return ""
    s = s.replace("~", " ")
    s = re.sub(r"\$([^$]*)\$", lambda m: math_to_text(m.group(1)), s)
    s = s.replace("---", "—").replace("--", "–")
    for k, v in ACCENTS:
        s = s.replace(k, v)
    s = s.replace("\\&", "&").replace("\\%", "%").replace("\\_", "_").replace("\\#", "#").replace("\\$", "$")
    s = re.sub(r"\\url\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\href\{([^{}]*)\}\{([^{}]*)\}", r"\2 (\1)", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\\([a-zA-Z]+)\s*", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_bib_text(text):
    out = {}
    i = 0
    n = len(text)
    while True:
        m = re.search(r"@(\w+)\s*\{", text[i:])
        if not m:
            break
        etype = m.group(1).lower()
        start = i + m.end()
        j = start
        while j < n and text[j] not in ",}":
            j += 1
        key = text[start:j].strip()
        depth = 1
        k = j
        if k < n and text[k] == ",":
            k += 1
        body_start = k
        while k < n and depth > 0:
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        body = text[body_start:k]
        i = k + 1
        if etype in ("comment", "preamble", "string"):
            continue
        fields = {}
        p = 0
        bl = len(body)
        while p < bl:
            fm = re.match(r"\s*([A-Za-z_]+)\s*=\s*", body[p:])
            if not fm:
                c = body.find(",", p)
                if c < 0:
                    break
                p = c + 1
                continue
            fname = fm.group(1).lower()
            p += fm.end()
            if p < bl and body[p] == "{":
                d = 0
                q = p
                while q < bl:
                    if body[q] == "{":
                        d += 1
                    elif body[q] == "}":
                        d -= 1
                        if d == 0:
                            break
                    q += 1
                val = body[p + 1:q]
                p = q + 1
            elif p < bl and body[p] == '"':
                q = p + 1
                while q < bl and body[q] != '"':
                    if body[q] == "\\":
                        q += 1
                    q += 1
                val = body[p + 1:q]
                p = q + 1
            else:
                q = p
                while q < bl and body[q] not in ",\n":
                    q += 1
                val = body[p:q]
                p = q
            fields[fname] = " ".join(val.split())
            c = body.find(",", p)
            if c < 0:
                break
            p = c + 1
        if key:
            out[key] = {"type": etype, "key": key, "fields": fields}
    return out


def load_bibs(root):
    db = {}
    for dp, dn, fn in os.walk(root):
        if "/figures" in dp or "/build" in dp:
            dn[:] = []
            continue
        for f in fn:
            if f.endswith(".bib"):
                try:
                    txt = open(os.path.join(dp, f), encoding="utf-8", errors="replace").read()
                except Exception:
                    continue
                try:
                    for k, v in parse_bib_text(txt).items():
                        if k not in db:
                            db[k] = v
                except Exception:
                    pass
    return db


def split_authors(author):
    parts = re.split(r"\s+and\s+", author.strip())
    out = []
    for a in parts:
        a = a.strip().strip("{}")
        if not a:
            continue
        if "," in a:
            last, first = a.split(",", 1)
            out.append((latex_to_text(last.strip()), latex_to_text(first.strip())))
        else:
            toks = a.split()
            out.append((latex_to_text(toks[-1]), latex_to_text(" ".join(toks[:-1]))))
    return out


def literal_author(raw):
    """Return the display-ready name of a brace-wrapped author field.

    Entries such as `author = {{Chechik et al.}}` or `{{OpenAI}}` already
    contain the name exactly as it should be printed; parsing them as
    "Last, First" yields the bogus label "al." instead of "Chechik et al.".
    """
    m = re.match(r"^\{(.*)\}$", raw.strip(), re.S)
    if not m:
        return ""
    return latex_to_text(m.group(1)).strip()


def cite_entry(entry):
    f = entry["fields"]
    raw_author = f.get("author", "") or f.get("editor", "")
    auth = split_authors(raw_author)
    year = latex_to_text(f.get("year", "n.d."))
    literal = literal_author(raw_author)
    if literal:
        who = literal
    elif not auth:
        who = latex_to_text(f.get("title", entry["key"]))[:28]
        return "%s %s" % (who, year)
    elif len(auth) == 1:
        who = auth[0][0]
    elif len(auth) == 2:
        who = "%s and %s" % (auth[0][0], auth[1][0])
    else:
        who = "%s et al." % auth[0][0]
    return "%s %s" % (who, year)


def format_reference(entry):
    f = entry["fields"]
    raw_author = f.get("author", "") or f.get("editor", "")
    auth = split_authors(raw_author)
    literal = literal_author(raw_author)
    names = []
    if literal:
        names.append(literal.rstrip("."))
    else:
        for last, first in auth:
            inits = " ".join(pt[0] + "." for pt in re.split(r"[\s\-]+", first) if pt and pt[0].isalpha())
            names.append(("%s, %s" % (last, inits)).strip(", "))
    if names:
        if len(names) > 1:
            author_s = ", ".join(names[:-1]) + ", and " + names[-1]
        else:
            author_s = names[0]
    else:
        author_s = ""
    title = latex_to_text(f.get("title", "")).strip()
    year = latex_to_text(f.get("year", "")).strip()
    venue = ""
    for k in ("journal", "booktitle", "journaltitle", "publisher", "institution", "school"):
        if f.get(k):
            venue = latex_to_text(f[k])
            break
    vol = latex_to_text(f.get("volume", ""))
    num = latex_to_text(f.get("number", ""))
    pages = latex_to_text(f.get("pages", "")).replace("–", "-")
    url = f.get("url", "").strip("{} ")
    if not url:
        doi = f.get("doi", "").strip()
        if doi:
            url = "https://doi.org/" + latex_to_text(doi)
    if not url:
        ep = f.get("eprint", "").strip()
        if ep:
            url = "https://arxiv.org/abs/" + ep
    m = re.search(r"\\url\{([^{}]*)\}", f.get("howpublished", "") + " " + f.get("note", ""))
    if not url and m:
        url = m.group(1)
    bits = []
    if author_s:
        bits.append(author_s + ".")
    if year:
        bits.append(year + ".")
    if title:
        bits.append("*" + title + "*.")
    v = venue
    if vol:
        v += (", " if v else "") + vol
        if num:
            v += "(%s)" % num
    if pages:
        v += (", " if v else "") + pages
    if v:
        bits.append(v + ".")
    s = " ".join(bits)
    if url:
        s += " [" + url + "](" + url + ")"
    return s
