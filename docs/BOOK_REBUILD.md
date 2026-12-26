# 从原书重建正文与题库

本地入口为 `book_pipeline.rebuild`。原始 Step 输出在 `runs/books`，本次导出在 `runs/books-v2`。运行时必须选择全新目录，保留此前快照。处理范围为 [版本表](../book_pipeline/editions.py) 里的 9 本本地数学教材，PDF 页码从文件第一页起算。没有联网下载、调用外部模型或上传原书。

## 使用哪份数据

| 文件 | 内容和限制 |
|---|---|
| [visual_corpus.jsonl](../runs/books-v2/dataset/visual_corpus.jsonl) | 88 段逐页核对的正文，适合先检查公式和试跑训练。包括中文书和 Rudin 英文《实分析与复分析》。 |
| [pretrain_corpus.jsonl](../runs/books-v2/dataset/pretrain_corpus.jsonl) | 585 段，含上述 88 段及 497 段文字层筛选的英文片段。后者保留 needs_review，可能有上下文依赖、连字和断词问题。两套正文不可简单相加。 |
| [train.jsonl](../runs/books-v2/dataset/rl/train.jsonl)、[test.jsonl](../runs/books-v2/dataset/rl/test.jsonl) | 182 条训练题和 37 条测试题。只有题干，部分题目自带提示。缺少参考答案、奖励函数和解题轨迹。 |
| [problems_all.jsonl](../runs/books-v2/dataset/rl/problems_all.jsonl) | 上述两份的并集。按 family_id 统计已知中英译题和同源题，共 201 组。按组统计仍可能漏掉跨书语义近似题。 |
| [待核题目](../runs/books-v2/review/pending.jsonl) | 1,863 条候选，含 32 条原图读过但存在疑义、依赖前文或重复等情况的记录。可能含讲解、错切和残缺题号。另有 4 条被覆盖的片段保存在 displaced.jsonl。 |
| [待核页](../runs/books-v2/review/body.jsonl) | 2,270 个可回看页面，含已选取部分英文段落的页面。原始版面和 OCR 噪声仍在，禁止直接混入训练。 |

`visual.bin` 和 `pretrain.bin` 分别对应两份正文。每个 UTF-8 字节按小端 uint16 保存，每条记录追加 EOS 256，末尾补齐 2,048。字节计数不等于大模型分词器的 token 数。章节标题、来源、页码和题号保存在 JSONL，二进制文件只含正文。

## 清洗与切分

1. 检查 PDF 和原始 OCR 框的 SHA-256。文字层书籍从 PDF 提取版面，扫描书从 Vision 坐标重组逐行文本。只有忽略空白后原字符流一致，才重新采用先前校对页。原始抽取在 raw，复核上下文在 pages。旧候选、原书和局部转录的校验和保存在 inputs.json。
2. 各版本使用章起页、习题首尾页和附录范围。混合节及疑似题页不会整页进入正文。人工划定的原图段落可来自同一页的正文部分。Stein 两册额外根据 PDF 粗体字形、字号、印刷题号复原题目顺序。
3. 题目从已核对的转录入选。此前 Step 的其他题干与新发现的编号项保留在待核队列。题干统一为 LaTeX，部分题干补全本节定义、共用任务指令或移去泄露构造的提示。source_verified 表示核对过书页，不保证命题本身为真。原图和已知原书勘误应优先于模型判断。
4. 按整本书分组划分题库。测试题来自 Stein《傅里叶分析》、廖良文《复分析基础》和张恭庆《变分学讲义》。Rudin 中英《数学分析原理》均在训练侧。题目分组与正文用途独立，同书讲解可进入正文。没有将这一划分用作严格的全书留出实验。
5. 取题目规范化后连续 13 字符的集合，按题目自身集合大小计算正文包含率，达到 50% 排除正文段。训练、测试两侧双向比对，达到 65% 的测试题转待核。分组、原记录 ID 以及分片与总表一致性单独检查。短题、改写和不同语言仍需结合题意确认。
6. [独立审计](../runs/books-v2/validation/summary.json)复核来源、计数、两套二进制、近重复与划分。[原有三组跨集记录的去向](../runs/books-v2/audit/proofs.json)包括旧 ID 和重建 ID。周书第 44 页第 9–14 题和 §1.4 分开保存，第 73、75、76 页的习题已从正文剔除。第 30 页思考题第 2 题最内层为交集。第 74 页第 16 题补回闭包横线。

## 复现与扩充

需 Python 3.11+、PyMuPDF、pypdf、现有 Step 的 ocr、review/backup、pages 和 latex 候选、相同版本的本地 PDF。可用 BOOK_PDF_DIR 指定原书目录。本地转录在 `book_pipeline/verified/*.json` 和 `book_pipeline/stein_checked.json`，已加入 Git 忽略规则。新机器仅复制代码无法重建，需单独保留上述本地文件。书籍材料仅供本地使用。

```bash
conda run -n agent python -m book_pipeline.rebuild --out runs/books-next
conda run -n agent python -m book_pipeline.proof --root runs/books-next
conda run -n agent python -m pytest -o addopts='' -q
```

重新抓取文字层可省略 --cache。仅改转录时，加入 `--cache runs/books-v2` 可校验并复用文字层。校样需在输出目录的 latex 下对 questions.tex、body.tex 各运行两次 `xelatex -no-shell-escape -halt-on-error`。只编译本地可信的转录。旧版 `book_pipeline.dataset` 仍按历史规则工作，生成新版请用上面的重建命令。

抽查未入选记录时，混合审核的 prepare 支持 --pending。用 --id 可回查单条，默认不联网。

```bash
conda run -n agent python -m book_pipeline.harness prepare \
  --root runs/books-v2 --pending --book zhou_shibian --kind problem \
  --limit 3 --out runs/books/review-next
```

原题有歧义时保留 review_reasons。对输入的补录以版本、PDF 页码、节名及原题号定位，同页新的一组题目可以从 1 重新编号。补录后重新构建、校验和核对原页。不得将存在争议的整页视觉转录直接写入题目集。
