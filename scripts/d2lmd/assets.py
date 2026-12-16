"""Resolve \\includegraphics targets and publish them as WebP under assets/figures/."""

import hashlib
import os
import re
import shutil
import subprocess

try:
    from PIL import Image
except Exception:      # pragma: no cover
    Image = None


class AssetManager(object):
    def __init__(self, latex_root, repo_root, out_rel="assets/figures"):
        self.latex_root = os.path.abspath(latex_root)
        self.repo_root = os.path.abspath(repo_root)
        self.out_rel = out_rel.strip("/")
        self.by_source = {}     # absolute source path -> repo-relative webp path
        self.by_name = {}       # includegraphics name  -> repo-relative webp path
        self.missing = []       # names that could not be located in the LaTeX tree
        self.failed = []        # (source, error) pairs
        self.use_cache = True   # reuse WebP files already present in the output tree

    # ------------------------------------------------------------------
    def resolve(self, name):
        """Map an \\includegraphics argument onto a real file in the LaTeX tree."""
        name = (name or "").strip()
        if not name or "#" in name:
            return None
        base, ext = os.path.splitext(name)
        cands = [name]
        if ext.lower() in (".png", ".pdf", ".jpg", ".jpeg", ".webp"):
            cands += [base + ".png", base + ".pdf"]
        else:
            cands += [name + e for e in (".png", ".pdf", ".jpg", ".jpeg")]
        for c in cands:
            p = os.path.join(self.latex_root, c)
            if os.path.isfile(p):
                return p
        return None

    def target_rel(self, src):
        """Repository-relative destination for a converted figure."""
        rel = os.path.relpath(src, self.latex_root)
        parts = rel.split(os.sep)
        if parts and parts[0] in ("figures", "graphics", "cover"):
            parts = parts[1:]
        stem = os.path.splitext(parts[-1])[0]
        stem = re.sub(r"[^0-9A-Za-z._-]+", "-", stem).strip("-")
        h = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:4]
        parts[-1] = "%s-%s.webp" % (stem, h)
        return "/".join([self.out_rel] + parts)

    # ------------------------------------------------------------------
    def convert(self, src):
        """Convert one source image to WebP; returns the repo-relative path or None."""
        if src in self.by_source:
            return self.by_source[src]
        if Image is None:
            self.failed.append((src, "Pillow unavailable"))
            return None
        rel = self.target_rel(src)
        dest = os.path.join(self.repo_root, rel)
        if self.use_cache and os.path.isfile(dest) and os.path.getsize(dest) > 0:
            self.by_source[src] = rel
            return rel
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = None
        try:
            if src.lower().endswith(".pdf"):
                prefix = dest[:-5]
                subprocess.run(
                    ["pdftocairo", "-png", "-r", "200", "-f", "1", "-l", "1", "-singlefile", src, prefix],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                tmp = prefix + ".png"
            else:
                tmp = dest[:-5] + ".src"
                shutil.copyfile(src, tmp)
            im = Image.open(tmp)
            if im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGBA")
            im.save(dest, "WEBP", quality=88, method=6)
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
        except Exception as exc:
            self.failed.append((src, repr(exc)))
            try:
                if tmp and os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass
            return None
        self.by_source[src] = rel
        return rel

    # ------------------------------------------------------------------
    def publish(self, names):
        """Convert every referenced image; returns the number of files written."""
        done = set()
        for n in names:
            src = self.resolve(n)
            if src is None:
                if n not in self.missing:
                    self.missing.append(n)
                continue
            rel = self.convert(src)
            if rel:
                self.by_name[n] = rel
                base = os.path.splitext(n)[0]
                self.by_name.setdefault(base, rel)
                done.add(src)
        return len(done)

    def asset_for(self, name, ch):
        """Look up (or convert on demand) the asset for an \\includegraphics name."""
        key = (name or "").strip()
        rel = self.by_name.get(key)
        if rel:
            return rel
        src = self.resolve(key)
        if src is None:
            return None
        rel = self.convert(src)
        if rel:
            self.by_name[key] = rel
        return rel
