<div align="center">

# Dive into Deep Learning: Extended Edition

### 动手学深度学习：拓展与前沿

Unofficial Chinese Expanded Edition · PyTorch · Based on the 2nd Edition

**21 Parts · 87 Chapters · 807 Sections · 9,203 Pages**

[📖 Read Online](https://siitw.github.io/d2l-extended/)　|　[📥 PDF Download](https://github.com/SIITW/d2l-extended/releases)　|　[📚 Full Contents](docs/contents.md)　|　[🇬🇧 English Edition](docs/en/index.md)　|　[🧭 Learning Paths](docs/learning-paths.md)　|　[🐛 Report Errata](https://github.com/SIITW/d2l-extended/issues/new?template=erratum.yml)　|　[中文](README.md)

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

Release `v1.0.0` is available from [GitHub Releases](https://github.com/SIITW/d2l-extended/releases). The original LaTeX sources are not tracked in Git; only generated Markdown, figures, notebooks, study guides and scripts are published here.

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

### English Edition, Notebooks and Study Guides (Phase 4)

- **English Edition** — [docs/en/index.md](docs/en/index.md): 402 pages converted from the upstream **English** reading edition in `smolix/d2l-neu` (7 release parts + the staging Language Models development draft), with an English table of contents and English references. It mirrors upstream English material and **does not** translate the Chinese-only added chapters.
- **Notebooks** — [notebooks/README.md](notebooks/README.md): one `.ipynb` per chapter (87 notebooks, 4,920 code cells, 12,066 Markdown cells), extracted automatically from the Chinese Markdown. They have **not been executed**; 958 code cells are context-dependent fragments that do not parse standalone. Generated by `scripts/build_notebooks.py` and checked by `scripts/check_notebooks.py`.
- **Learning paths by research direction** — [docs/learning-paths.md](docs/learning-paths.md): 7 routes (LLM stack, vision & multimodal, RL/world models/embodied AI, LLM systems, mathematics, AI for science, trust & maintenance) with Mermaid stage diagrams.
- **Knowledge graph and prerequisites** — [docs/knowledge-graph.md](docs/knowledge-graph.md): 87 chapters, 201 recommended prerequisite edges, plus per-chapter prerequisite/successor tables; machine-readable data in [references/knowledge-graph.json](references/knowledge-graph.json).
- **Architecture figure index** — [docs/architecture-index.md](docs/architecture-index.md): keyword-selected index of TikZ architecture/structure/pipeline figures.
- **Classic papers by chapter** — [docs/classic-papers.md](docs/classic-papers.md): 613 classic papers and representative works mapped to all 87 chapters; data in [references/classic-papers.json](references/classic-papers.json).
- **Math cheatsheet** — [docs/math-cheatsheet.md](docs/math-cheatsheet.md): formulas for linear algebra, calculus/autodiff, optimization, probability, information theory and deep learning.
- **Per-chapter download** — [docs/downloads.md](docs/downloads.md): run `python3 scripts/export_chapter.py --chapter N` (or `--all`) to pack a chapter's Markdown and referenced assets into `dist/chapters/d2l-extended-chapterNN.zip` (archives are git-ignored).
- **Community errata and version record** — [docs/errata.md](docs/errata.md): how to report errata, workflow, known conversion limitations (e.g. 830 degraded cross-references, 347 dropped page markers) and version history.
- **Chinese/English switching**: the site navigation has a 导读与工具 (study guides) group and an English Edition group; the English home links back to the Chinese edition and vice versa.

### Repository Layout

```text
d2l-extended/
├── README.md / README.en.md
├── LICENSE / NOTICE.md / CITATION.cff
├── CONTRIBUTING.md / CHANGELOG.md / .gitignore / mkdocs.yml / requirements.txt
├── docs/          # Chinese Markdown, study guides, en/ (English edition)
├── assets/        # banner/, cover/, figures/, tikz/, en/img/
├── notebooks/     # 87 chapter notebooks (generated, not executed) + README.md + index.json
├── references/    # knowledge-graph.json, learning-paths.json, classic-papers.json
├── scripts/       # conversion, English/notebook/guide builders, chapter exporter, MkDocs hooks
├── releases/      # local v1.0.0 release assets (not tracked by Git)
└── .github/       # issue templates, PR template, GitHub Pages workflow
```

### Building the LaTeX Project

The original LaTeX project is distributed through GitHub Releases (`D2L-Extended-v1.0.0-LaTeX.zip`) and is not tracked in Git. Unpack it and use a short path without TeX-special characters:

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

### Contributing

Report errata via the [erratum issue template](https://github.com/SIITW/d2l-extended/issues/new?template=erratum.yml); see [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/errata.md](docs/errata.md). The original LaTeX sources are not distributed in this repository; `docs/` holds the publicly maintained Markdown edition, with generators and checks under `scripts/`.
