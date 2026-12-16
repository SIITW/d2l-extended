"""Render every TikZ picture of the book into a standalone SVG file."""

import hashlib
import os
import re
import subprocess


SVG_DECL = '<?xml version="1.0" encoding="UTF-8"?>'


def fix_svg_decl(text):
    r"""Return *text* with its XML declaration normalized.

    The coordinate rounding below rewrites every d+.d+ token, which used to
    turn the declaration's version="1.0" into version="1".  Browsers (and
    xmllint) reject that declaration, so the declaration is handled separately.
    """
    text = text.lstrip("\ufeff \t\r\n")
    m = re.match(r"<\?xml[^?]*\?>\s*", text)
    if m:
        text = text[m.end():]
    return SVG_DECL + text


def optimize_svg(text):
    """Normalize the XML declaration, drop comments and round coordinates."""
    text = fix_svg_decl(text)
    text = text[len(SVG_DECL):]
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<metadata>.*?</metadata>", "", text, flags=re.S)
    text = re.sub(r"<sodipodi:namedview.*?/>", "", text, flags=re.S)

    def rnum(m):
        v = float(m.group(0))
        s = ("%.2f" % v).rstrip("0").rstrip(".")
        if not s or s == "-0":
            s = "0"
        return s

    text = re.sub(r"-?\d+\.\d+", rnum, text)
    text = re.sub(r">\s+<", "><", text)
    return SVG_DECL + text.strip() + "\n"


class TikzRenderer(object):
    def __init__(self, latex_root, repo_root, work_dir, out_rel="assets/tikz"):
        self.latex_root = os.path.abspath(latex_root)
        self.repo_root = os.path.abspath(repo_root)
        self.work_dir = os.path.abspath(work_dir)
        self.out_rel = out_rel.strip("/")
        self._preamble = None
        self.failed = {}
        self.use_cache = True   # reuse SVGs already present in the output tree

    # ------------------------------------------------------------------
    def preamble(self):
        """Everything from main.tex before \begin{document}, plus the preview package."""
        if self._preamble is None:
            main = os.path.join(self.latex_root, "main.tex")
            txt = open(main, encoding="utf-8", errors="replace").read()
            i = txt.find("\\begin{document}")
            head = txt[:i] if i > 0 else txt
            head = head.replace("\\begin{document}", "")
            self._preamble = (head
                              + "\n\\usepackage[active,tightpage]{preview}\n"
                              + "\\setlength\\PreviewBorder{3pt}\n")
        return self._preamble

    # ------------------------------------------------------------------
    def _compile(self, drv_path, out_dir, timeout=900, halt=False):
        cmd = ["xelatex", "-no-shell-escape", "-interaction=nonstopmode"]
        if halt:
            cmd.append("-halt-on-error")
        cmd += ["-output-directory=" + out_dir, drv_path]
        try:
            p = subprocess.run(cmd, cwd=self.latex_root, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=timeout)
            return p.returncode, p.stdout.decode("utf-8", "replace")
        except Exception as exc:
            return 1, repr(exc)

    @staticmethod
    def _pages(pdf):
        try:
            p = subprocess.run(["pdfinfo", pdf], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL)
            for line in p.stdout.decode("utf-8", "replace").splitlines():
                if line.startswith("Pages:"):
                    return int(line.split(":", 1)[1].strip())
        except Exception:
            pass
        return 0

    def _write_driver(self, path, items, extra=""):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.preamble())
            if extra:
                f.write("\n" + extra + "\n")
            f.write("\\begin{document}\n")
            for _h, code in items:
                f.write("\\begin{preview}\n")
                f.write(code)
                f.write("\n\\end{preview}\n")
            f.write("\\end{document}\n")

    # ------------------------------------------------------------------
    def render_chapter(self, ch, items, extra=""):
        """items: list of (hash, tikz code).

        Returns ({hash: repo-relative svg path}, {hash: log}).
        """
        result = {}
        failed = {}
        if not items:
            return result, failed
        if self.use_cache:
            todo = []
            for h, code in items:
                rel0 = "%s/ch%02d/%s.svg" % (self.out_rel, ch, h)
                dest0 = os.path.join(self.repo_root, rel0)
                if os.path.isfile(dest0) and os.path.getsize(dest0) > 200:
                    result[h] = rel0
                else:
                    todo.append((h, code))
            items = todo
            if not items:
                return result, failed
        work = os.path.join(self.work_dir, "ch%02d" % ch)
        os.makedirs(work, exist_ok=True)
        drv = os.path.join(work, "tikz.tex")
        self._write_driver(drv, items, extra)
        rc, log = self._compile(drv, work)
        pdf = os.path.join(work, "tikz.pdf")
        pages = self._pages(pdf) if os.path.isfile(pdf) else 0
        broken = bool(re.search(r"(?m)^! ", log))
        if rc == 0 and pages == len(items) and not broken:
            for idx, (h, _code) in enumerate(items, start=1):
                svg = self._page_to_svg(pdf, idx, work, ch, h)
                if svg:
                    result[h] = svg
            return result, failed
        # chapter level compile failed -> retry every picture on its own
        for h, code in items:
            one = os.path.join(work, "one")
            os.makedirs(one, exist_ok=True)
            d2 = os.path.join(one, "tikz.tex")
            self._write_driver(d2, [(h, code)], extra)
            rc2, log2 = self._compile(d2, one, halt=True)
            pdf2 = os.path.join(one, "tikz.pdf")
            if rc2 == 0 and os.path.isfile(pdf2) and self._pages(pdf2) == 1:
                svg = self._page_to_svg(pdf2, 1, one, ch, h)
                if svg:
                    result[h] = svg
                    continue
            failed[h] = (log2 or log)[-1500:]
            self.failed[h] = failed[h]
        return result, failed

    # ------------------------------------------------------------------
    def _page_to_svg(self, pdf, page, work, ch, h):
        out = os.path.join(work, "page-%d.svg" % page)
        try:
            subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), pdf, out],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception:
            return None
        if not os.path.isfile(out):
            return None
        try:
            text = open(out, encoding="utf-8", errors="replace").read()
        except Exception:
            return None
        text = optimize_svg(text)
        rel = "%s/ch%02d/%s.svg" % (self.out_rel, ch, h)
        dest = os.path.join(self.repo_root, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            os.remove(out)
        except Exception:
            pass
        return rel


def tikz_hash(code):
    return hashlib.sha1(code.encode("utf-8")).hexdigest()[:12]
