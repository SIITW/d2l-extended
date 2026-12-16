"""Run-wide shared state for the LaTeX -> Markdown conversion."""

import collections
import os


class Site(object):
    def __init__(self, latex_root, repo_root):
        self.latex_root = os.path.abspath(latex_root)
        self.repo_root = os.path.abspath(repo_root)
        self.labels = {}          # label key -> {"num":..., "file": repo-relative path}
        self.bib = {}             # bib key -> bib entry
        self.deep_names = {}      # deep topic key -> display name
        self.tikz = {}            # tikz hash -> repo-relative svg path
        self.tikz_failed = set()
        self.assets = {}          # includegraphics name -> repo-relative webp path
        self.asset_manager = None # AssetManager instance (set by the driver script)
        self.counts = collections.Counter()
        self.warnings = collections.Counter()
        self.warning_detail = collections.defaultdict(list)
        self.unresolved_prefix = collections.Counter()
        self._code_cache = {}
        self._code_index = None

    # ------------------------------------------------------------------
    def asset_for(self, name, ch):
        if self.asset_manager is None:
            return None
        return self.asset_manager.asset_for(name, ch)

    def warn(self, kind, msg):
        self.warnings[kind] += 1
        det = self.warning_detail[kind]
        if len(det) < 80:
            det.append(str(msg))
        if kind == "unresolved-ref":
            parts = str(msg).split(":")
            head = parts[0]
            if head == "sec" and len(parts) > 1 and not parts[1][:1].isdigit():
                head = "sec:" + parts[1]
            self.unresolved_prefix[head + ":"] += 1

    def bump(self, key, n=1):
        self.counts[key] += n

    # ------------------------------------------------------------------
    def _index_code(self):
        if self._code_index is None:
            idx = {}
            for sub in ("code", "chapters", "labs"):
                base = os.path.join(self.latex_root, sub)
                if not os.path.isdir(base):
                    continue
                for dp, dn, fns in os.walk(base):
                    for f in fns:
                        idx.setdefault(f, os.path.join(dp, f))
            self._code_index = idx
        return self._code_index

    def read_text(self, rel):
        """Read a source file referenced by a code listing (relative to the LaTeX root)."""
        if rel in self._code_cache:
            return self._code_cache[rel]
        text = None
        p = os.path.join(self.latex_root, rel)
        if os.path.isfile(p):
            try:
                text = open(p, encoding="utf-8", errors="replace").read()
            except Exception:
                text = None
        if text is None:
            base = os.path.basename(rel)
            cand = self._index_code().get(base)
            if cand:
                try:
                    text = open(cand, encoding="utf-8", errors="replace").read()
                except Exception:
                    text = None
        self._code_cache[rel] = text
        return text
