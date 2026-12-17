<div align="center">

# Dive into Deep Learning: Extended Edition

### 动手学深度学习：拓展与前沿

Unofficial Chinese Expanded Edition · PyTorch · Based on the 2nd Edition

**21 Parts · 87 Chapters · 807 Sections · 9,203 Pages**

[📖 Read Online](https://siitw.github.io/d2l-extended/)　|　[📥 PDF Download](#releases-and-downloads)　|　[📚 Full Contents](docs/contents.md)　|　[🐛 Report Errata](.github/ISSUE_TEMPLATE/erratum.yml)　|　[中文](README.md)

</div>

![Dive into Deep Learning: Extended Edition — banner](assets/banner/banner.png)

<p align="center"><sub>Unofficial Chinese expanded edition · Adapted from smolix/d2l-neu and Dive into Deep Learning, 2nd edition · Textbook license: CC BY-SA 4.0 · v1.0.0</sub></p>

### About This Book

This book is a Chinese translation, reorganization and expansion of *Dive into Deep Learning* (2nd edition, PyTorch branch, English draft dated 2026.11.26) by Alexander J. Smola. Chapters 21 and 22 are translated from the development draft in the author's repository smolix/d2l-neu.

Starting from linear regression and automatic differentiation, it moves progressively into large language models, generative AI, agents, world models, embodied intelligence and scientific machine learning.

> **Unofficial edition:** This is not an official publication of D2L.ai, the original authors or the course team. The expanded content is the editor's responsibility and has not been reviewed or endorsed by the original authors or the D2L course team (see `latex/textbook/guide.tex` and `latex/course/front.tex`).

### Features

- 📐 **Mathematical foundations** — linear algebra, probability and statistics, optimization and information theory; 15 mathematical topics are placed where classification, initialization, tokenization, optimization, attention, generation and retrieval are first discussed systematically.
- 🧠 **Modern architectures** — Transformers, MoE, state-space models and recurrent Transformers.
- 🚀 **Large-model systems** — distributed training, model compression, efficient inference and serving.
- 🤖 **Agents** — tool use, long-term memory, multi-agent collaboration and self-improvement.
- 🌍 **Frontier research** — world models, autoregressive diffusion, embodied intelligence and multimodal learning.
- 🧬 **AI for science** — AlphaFold, molecular representation learning, neural operators and weather prediction.

### Scope

| Item | Count |
|---|---:|
| Parts | 21 |
| Chapters | 87 |
| Sections | 807 |
| Pages | 9,203 |
| Numbered equations | 4,161 |
| Figures | 2,026 |
| Tables | 559 |
| Mathematical topics | 15 |

> Measurement notes (all figures were measured, not copied from the proposal):
> - **Parts / chapters / sections / topics** were counted from the `latex/` sources and checked entry by entry against `latex/course/metadata/sections.tsv`: 21 `\CoursePart`, 87 `\CourseStart` (87 `\chapter{{...}}`), and 807 sections = 682 body `\section{{...}}` + 125 `\subsection{{...}}` inside the 15 mathematical topics.
> - **Pages**: total page count of the Chinese PDF as reported by `pdfinfo` (9,203).
> - **Figures / tables**: deduplicated numbered captions extracted from the PDF. 2,026 figures; 559 distinct table numbers (560 caption-like lines, one of which is a body-text reference to Table 7.1).
> - **Numbered equations**: distinct equation numbers at the right margin of the PDF, 4,161.

### Releases and Downloads

Release `v1.0.0` is prepared for GitHub Releases following section 4 of the project plan. **Nothing has been pushed or published yet**; the Releases URL is a placeholder to be filled in after publishing.

| File | Content | Size |
|---|---|---:|
| `D2L-Extended-v1.0.0-zh.pdf` | Chinese PDF (9,203 pages) | 151.3 MiB |
| `D2L-Extended-v1.0.0-LaTeX.zip` | Full LaTeX project archive (11,219 files) | 197.4 MiB |
| `SHA256SUMS` | SHA-256 checksums for both files | — |

Local copies live in `releases/v1.0.0/` and are excluded from Git via `.gitignore`. Verify with:

```bash
cd releases/v1.0.0 && shasum -a 256 -c SHA256SUMS
```

### Online Reading

**Online edition (MkDocs Material + GitHub Pages)**: <https://siitw.github.io/d2l-extended/> — 21 parts / 87 chapters / 807 sections navigation, full-text search, light/dark themes, MathJax math rendering, code highlighting, TikZ SVG and WebP figures, and previous/next chapter navigation.

The Markdown sources remain readable directly on GitHub:

- [docs/index.md](docs/index.md) — documentation entry point and phase status;
- [docs/contents.md](docs/contents.md) — complete table of contents generated from the LaTeX sources (21 parts / 87 chapters / 807 sections).

### Repository Layout

```text
d2l-extended/
├── README.md / README.en.md
├── LICENSE / NOTICE.md / CITATION.cff
├── CONTRIBUTING.md / CHANGELOG.md / .gitignore
├── docs/          # index.md, contents.md (online reading entry)
├── latex/         # full LaTeX project (11,219 files, text unchanged)
├── assets/        # banner/, cover/, figures/
├── code/ notebooks/ references/ scripts/   # placeholders
├── releases/      # local v1.0.0 release assets (not tracked by Git)
└── .github/       # issue template, PR template, workflows placeholder
```

### Building the LaTeX Project

`latex/` is the complete project unpacked from the delivery archive (`main.tex` is the single entry point). Use a short path without TeX-special characters:

```bash
cd latex
bash tools/build.sh full     # writes build/main.pdf (XeLaTeX + Biber + cross-reference checks)
```

Requires Linux, TeX Live 2026, Biber, Python 3.12 and Bash; no network, GPU, external datasets or model files are needed (see `latex/README.md`).

### Attribution and License

**Unofficial Chinese expanded edition.** Attribution below follows the actual LaTeX sources (cover, title page, front matter and PDF metadata):

| Role | Attribution (as in the sources) |
|---|---|
| Original author | Alexander J. Smola |
| First-edition authors | Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola |
| Chinese translation, editing and expansion | Xianyu Wang & Chatgpt6.3 Astra |
| AI-assisted drafting and proofreading | Chatgpt6.3 Astra (cover, title page, PDF metadata); Codex (front-matter statement) |
| Upstream project | smolix/d2l-neu (Chapters 21–22 translated from its e1227f2 revision) |
| Textbook license | CC BY-SA 4.0 |

Notes:

- The cover (`latex/cover/cover.tex`) and `latex/main.tex` credit "中文译编与拓展 / Xianyu Wang & Chatgpt6.3 Astra"; PDF metadata reads "Alexander J. Smola 原著，Xianyu Wang & Chatgpt6.3 Astra 中文译编与拓展".
- The front-matter statement (`latex/course/front.tex`) and `latex/textbook/guide.tex` state that the added chapters, mathematical topics and supplementary notes were written by **Codex**; `latex/source-version.tex` credits "中文译编 Codex".
- The string "ChatGPT" alone does not appear in the sources. The proposal's table said "AI 辅助译写与校对: ChatGPT"; this repository records what the sources actually say.
- The upstream license copy shipped in the project is `latex/metadata/upstream-d2l-neu-LICENSE.txt` (full CC BY-SA 4.0 text, the source of this repository's `LICENSE`).

See [NOTICE.md](NOTICE.md) for the modification statement and [LICENSE](LICENSE) for the full license.

**Open item:** the licensing of third-party material — original-book figures/PDF, figures from papers, fonts, code snippets and the kexue.fm articles referenced by the mathematical topics — is not automatically covered by the upstream CC BY-SA 4.0 license and still requires separate verification before public release. This has **not** been completed in this round.
