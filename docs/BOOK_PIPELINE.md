# 书籍 OCR、LaTeX 编排与预训练/RL 数据管线

本管线处理用户本地数学书 PDF：优先提取文字层，扫描书使用 macOS Vision OCR，然后进行章节/习题结构解析、LaTeX 编排、预训练语料构造和 RL 题目集分离。

## 1. 合法来源检索

9 本书均未在可访问的作者、高校、出版社官方渠道中找到开放许可的非图片 PDF 或原生 LaTeX 全书。公开资源主要是样章、勘误、书目信息或商业电子书；受控借阅和未授权扫描件没有被采用。

逐本链接与证据见 [合法源审计](../runs/books/LEGAL_SOURCE_AUDIT.md)，权利说明见 [SOURCE_RIGHTS](../runs/books/SOURCE_RIGHTS.md)。

## 2. 处理流程

```text
本地 PDF
  → PDF 文字层 / Vision OCR（页码、坐标、置信度）
  → 行重组、页眉页脚清理
  → 目录识别、章节/小节/习题/混合习题节解析
  → 正文 LaTeX + 公式候选标记
  → 正文 chunk 与题目 JSONL 分离
  → 题训 13-gram 重叠审计
  → RL train/test 划分与近重复泄漏移除
  → byte token packing + 报告 + 校验和
```

### OCR

- 工具：[pdf_ocr.swift](../tools/pdf_ocr.swift)，使用 PDFKit 渲染、Vision `VNRecognizeTextRequest`。
- 输出 JSONL 保留页码、文字框坐标和置信度，不只保存纯文本。
- 扫描书使用 `zh-Hans,en-US`，220 DPI。
- Vision 不是数学公式 OCR；公式中的上下标、分式、积分号和希腊字母可能错误，输出保留 `OCR_FORMULA_REVIEW_REQUIRED` 标记。

### 结构解析

- 英文：`Chapter 1.`、`1.1`、`Exercises`、`Problems`、`1.`/`2.11.` 题号。
- 中文：`第一章`、`第一讲`、`§1.1`、`习题一`、`思考题`、`进一步事实、习题与注记`。
- 目录页通过 `目录/CONTENTS`、点线和标题密度顺序识别，避免把目录当成正文。
- `进一步事实、习题与注记` 作为混合节处理：编号条目进入题目集，其余说明文字保留在正文，但整节标记为需要复核。

### LaTeX

- 每本书生成 `runs/books/latex/<book>.tex`。
- 使用 XeLaTeX、fontspec、xeCJK、unicode-math 和 STIX Two Math。
- 普通文本做 LaTeX 转义；明确公式候选进入 `gathered` 环境，可疑文本退回 verbatim/quote。
- 生成源码用于语料组织与人工复核，不保证还原原书版式。

## 3. 输出

| 路径 | 内容 |
|---|---|
| `runs/books/inventory.json` | 文件哈希、页数、文字层、图像对象、PDF 元数据 |
| `runs/books/ocr/` | Vision OCR 原始坐标与置信度 |
| `runs/books/pages/` | 清洗后的逐页文本 |
| `runs/books/latex/*.tex` | 分章节 LaTeX |
| `runs/books/latex/*.problems.jsonl` | 单书题目候选 |
| `runs/books/dataset/pretrain_corpus.jsonl` | 预训练正文 chunk |
| `runs/books/dataset/pretrain.bin` | 无损 byte token 数组 |
| `runs/books/dataset/rl/train.jsonl` | RL 训练题（只有题干） |
| `runs/books/dataset/rl/test.jsonl` | RL 测试题（只有题干） |
| `runs/books/dataset/report.json` | 总量、分书统计、重叠审计与限制 |

题目记录包含 `book`、`chapter`、`section`、`number`、`prompt_latex`、`source_pages`、`source_sha256`、`split`、`needs_review`，并明确 `answer_included=false`、`excluded_from_pretraining=true`。

## 4. 运行

```bash
# 编译 OCR 工具
swiftc -O tools/pdf_ocr.swift -o tools/pdf_ocr

# 扫描书 OCR（按实际文件名运行）
tools/pdf_ocr input.pdf runs/books/ocr/book.jsonl --dpi 220 --lang zh-Hans,en-US

# 文字层 PDF → 逐页文本；OCR JSONL → 逐页文本
python3 -m book_pipeline.pdf_sources

# LaTeX 与题目候选
python3 -m book_pipeline.structure

# 预训练语料、RL 划分、packing
python3 -m book_pipeline.dataset

# 测试
python3 -m pytest tests/test_book_pipeline.py
```

## 5. RL 使用前的必要步骤

1. **人工校验题目**：OCR 错字、公式缺失、题号断裂、提示与正文混合都需要检查。
2. **补答案或验证器**：当前只有题干。数学证明题需要人工判分、形式化证明或模型评分；计算题可接 SymPy/数值执行器。
3. **按章分组划分**：当前按题目哈希划分并做 13-gram 泄漏过滤；更严格设置应按章节或题目簇分组。
4. **难度与去污染**：排除与常见 benchmark 完全重复的题目，记录题目来源与版本。
5. **版权审核**：本地处理不改变版权状态，训练或再分发前需确认许可。

## 6. 已知限制

- Vision OCR 对数学公式、表格和复杂版式不可靠。
- 章节/习题解析是启发式，可能漏掉无编号题或把注记并入题干。
- LaTeX 编译成功只代表语法结构可编译，不代表公式内容正确。
- byte tokenizer 适合无损存储与管线验证，不代表 GPT-2 等 BPE token 数。
- 所有书籍均为用户本地版权作品；未找到开放公开全文源。
