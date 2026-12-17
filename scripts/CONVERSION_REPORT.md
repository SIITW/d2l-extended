## 2026-12-17 公开仓库后处理说明

本报告的规模与降级统计对应原始转换输出；公开仓库在此之后做了下列后处理（均已在 `docs/` 与生成脚本中落实）：

- 篇—章归属按交付工程 `course/part*.tex` 与 `course/order/ch*.tex` 重排（62/87 章移动，映射见 `scripts/part-map.json` 与 `scripts/legacy_paths.json`）。
- 5 处 `longtable` 退化为 LaTeX 源文本 → 按交付工程表格转为 GFM 管道表。
- `\allowbreak` 拆断的 30 处行内代码标识符 → 合并；26-05 的 gym.make 示例恢复为 Python 代码块。
- 纯文本转义残留（`\%`、`\&`、变音符、续行反斜杠、「图内：」）→ 清理（「图内：」统一为 `**图内**：`）。
- 被标为 `text` 的 211 个 Python 代码块 → 改标 `python`（`scripts/d2lmd/convert.py` 的 `guess_lang` 同步改进），`notebooks/` 重新抽取。
- 站点数学片段中的双反斜杠转义在 MkDocs 构建钩子内还原，不改动用于 GitHub GFM 的 Markdown 双写。

# 第二阶段转换报告

本文件由 `scripts/convert_latex_to_md.py` 自动生成，记录本次 LaTeX → Markdown 转换的规模与所有未转换 / 降级项。

## 规模

| 项目 | 数量 |
|---|---:|
| 篇 | 21 |
| 章 | 87 |
| 单元（Markdown 文件） | 1178 |
| 章首页 README | 87 |
| 正文节 | 682 |
| 数学专题 / 专题节 | 15 / 125 |
| 习题 / 习题解答 | 40 / 40 |
| 参考文献单元 | 54 |
| 专题文献单元 | 79 |
| TikZ 图 | 1459 / 1459 |
| 原书插图（WebP） | 1119 |
| Markdown 总字节 | 26,975,078 |

## 未转换 / 降级清单

| 类型 | 数量 | 说明 |
|---|---:|---|
| sourcepage-dropped | 347 | 原书物理页 / 印刷页页码标记（LaTeX 源中的页码命令）在 Markdown 版无对应页码，已丢弃。 |
| unresolved-ref | 830 | 交叉引用的 label 在解析结果中找不到，已降级为纯文本。 |

### unresolved-ref 按类别分布

| 前缀 | 次数 | 说明 |
|---|---:|---|
| `sec:code:` | 631 | 指向前言「代码」一节（`sec:code`）；该节不属于 87 章正文，链接文字（「代码」「代码节」等）保留为纯文本。 |
| `version:` | 121 | 指向版本记录（`studies/versions.tex`）的条目；不在 87 章正文范围内。 |
| `route:` | 54 | 篇标题锚点（21 篇的篇首页），Markdown 目录未使用该锚点。 |
| `bx:` | 19 | 教材（`textbook/guide.tex`）纹带例题的标签，未纳入 87 章正文。 |
| `bibsource:` | 3 | 文献来源标签（`bibsource:` 前缀），不在 87 章正文内。 |
| `ch:` | 2 | 前言中的章标签（`ch:notation`、`ch:installation` 等），不在 87 章正文内。 |

### sourcepage-dropped


### unresolved-ref

- `sec:code`
- `ch:notation`
- `bx:stripe-start`
- `bx:stripe:3A`
- `version:V45`
- `version:V19`
- `version:V20`
- `version:V33`
- `version:V50`
- `version:V32`
- `version:V31`
- `version:V46`
- `bx:stripe:19A`
- `ch:installation`
- `version:V03`
- `version:V04`
- `version:V18`
- `version:V43`
- `version:V47`
- `version:V49`
- `route:6`
- `route:7`
- `version:V35`
- `version:V37`
- `version:V09`
- `version:V40`
- `route:11`
- `version:V38`
- `version:V39`
- `version:V08`
- `version:V10`
- `route:13`
- `version:V53`
- `version:V54`
- `bx:case-start`
- `bx:bridge:project`
- `version:V21`
- `version:V22`
- `version:V23`
- `route:14`

## GitHub Markdown 兼容修复

转换写盘前自动运行 `d2lmd.githubmd.fix_markdown`，修复 GitHub GFM 渲染问题：

| 修复项 | 次数 |
|---|---:|
| **浮动体截断修复（合计）** | **50** |
| 被图/表浮动体截断的句子重新拼接（直接续写）（`merged`） | 39 |
| 跨显示公式的浮动体移到续写段之后（`display_moved`） | 11 |
| 行内数学前补 ASCII 空格（中文/标点紧邻）（`space_before`） | 24063 |
| 行内数学前后补 ASCII 空格（`space_both`） | 20233 |
| 链接文本内行内数学改用代码数学（`code_link`） | 7 |
| 强调范围内的行内数学改用代码数学（`code_em`） | 1169 |
| 会参与 Markdown 强调配对的行内数学改用代码数学（`code_md_conflict`） | 699 |
| 含 \begin 环境的行内数学改用代码数学（`code_quirk`） | 119 |
| 闭合后紧接 ASCII 字母/数字的行内数学改用代码数学（`code_close_alnum`） | 83 |
| 紧贴 ASCII 记号的行内数学改用代码数学（`code_tight_prev`） | 155 |
| 含 [..](..) 链接样式的行内数学改用代码数学（`code_linklike`） | 4 |
| 含 \$ 的行内数学改用代码数学（`code_dollar`） | 2 |
| 代码数学前为 a/b 时补空格（`code_ab_space`） | 10 |
| 跨行行内数学合并为单行（`newline_join`） | 5 |
| 表格行内数学中的竖线改为 \vert/\Vert（`table_pipe`） | 29 |
| \vert/\Vert 后紧跟字母时补空格，避免粘成未定义宏（`math_vert_word_break`） | 23 |
| 列表内含行内数学时，缩进块级公式改为行内代码数学（`list_display_inline`） | 342 |
| 列表项内浮动体的图片与图注补齐缩进，避免后续列表项变成缩进代码块（`indented_float_indent`） | 8 |
| 列表项内掉到行首的 $$ 块改回列表缩进的代码数学，避免正文变成缩进代码块（`list_display_orphan`） | 145 |
| 列表项内代码块的内容与结束围栏补上列表缩进，避免列表提前结束（`list_code_indent`） | 7 |
| 块级 $$ 公式内容缩进 4 空格以避开 Markdown 块级语法（`display_indent`） | 10429 |
| 块级公式内链接样式方括号改为 \lbrack/\rbrack（`display_linklike`） | 14 |
| 块级公式内的 LaTeX 反引号引号改为 Unicode 引号（`display_quotes`） | 2 |
| 数学内含 select/begin 关键字时插入空组（`math_word_break`） | 4 |
| 含数学的脚注定义改为编号注释段落（`footnote_math`） | 33 |
| 行内数学紧邻强调闭合符时改为 <i>（`em_to_i`） | 5 |
| <em> 内含数学时改为 <i>（`em_tag_to_i`） | 1 |
| GitHub 禁用的 \operatorname 改为 \mathop{\mathrm{..}}（含带 * 计数）（`math_operatorname`） | 3185 |
| 带 * 的 \operatorname* 补 \limits 以保留上下限位置（`math_operatorname_star`） | 46 |
| GitHub 禁用的 \phantom{-} 改为等宽隐形空白 \hspace{0.777em}（`math_phantom`） | 3 |
| 两个 MathJax 都不支持的 \bm 改为 \boldsymbol（保持粗体数学符号）（`math_bm`） | 2885 |
| aligned 环境内的 \tag 移到 \end{aligned} 之后（否则 MathJax 报错）（`aligned_tag_moved`） | 2129 |
| 同一 aligned 内含多个 \tag 时改为 align，保留各行标签（避免 Multiple \tag）（`aligned_tags_to_align`） | 16 |
| 旧写法 aligned 外挂多个 \tag 改为 align，并把标签放回对应行（`multi_aligned_tag_to_align`） | 16 |
| aligned/align 首行以 [ 开头且没有匹配的 ] 时在环境名后补 {}，避免被 MathJax 当成可选参数报错（`aligned_leading_bracket`） | 5 |
| 矩阵/分段环境中行分隔符后紧跟 { 组时把 { 移到下一行，避免 CommonMark 把行分隔符转义成 {（`matrix_rowbreak_brace`） | 1 |
| 行内数学的 \text{...} 内嵌 $...$ 时改写为 \text{...}X\text{...}，避免被行内扫描拆成两段（`inline_text_dollar`） | 1 |
| 数学中 \|、\{、\}、\, 等反斜杠标点命令加倍，避免被 CommonMark 吞掉（`math_backslash_escape`） | 16088 |
| 数学换行 \\ 后紧接字母/数字/符号时加倍，避免 GitHub 吞掉换行或粘成未定义宏（`math_row_break_escape`） | 929 |
| 数学中裸 * 转义为 \*，避免被 Markdown 配对成强调（`math_star_escape`） | 1209 |
| 数学中的 < 改为 \lt（文本模式用 \textless），避免 GitHub 客户端当作 HTML 标签吞掉公式（`math_lt`） | 2666 |

## 质量校验

| 项目 | 结果 |
|---|---:|
| TikZ SVG 通过 XML 解析 | 1459 / 1459 |
| Markdown 图片引用目标缺失 | 0 / 2562 |
