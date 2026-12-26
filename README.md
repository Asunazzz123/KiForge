# KiForge

KiForge 用于构建语言模型预训练语料和数学题库。它保留文档来源、过滤原因和数据划分信息，方便从导出结果回查原始材料。

| 任务 | 入口 | 主要产物 |
| --- | --- | --- |
| 清洗网页、文本和归档数据 | [pretrain_pipeline](pretrain_pipeline/) | 分训练、验证、测试集的 JSONL、定长序列和质量报告 |
| 从数学教材重建正文与习题 | [book_pipeline](book_pipeline/) | 带书目和页码的正文、按书划分的题库、待核记录 |
| 对照原页复核转录 | [book_pipeline.harness](book_pipeline/harness/) | 页面裁图、审核记录和争议复核结果 |

## 快速开始

使用 Python 3.11 或更高版本，在仓库根目录执行以下命令。离线示例只依赖标准库，直接读取仓库中的 [JSONL](examples/raw.jsonl) 和 [HTML](examples/html/)。

```bash
python -m pretrain_pipeline validate-config --config configs/demo.toml
python -m pretrain_pipeline build --config configs/demo.toml
```

示例读取 14 条记录，最终保留 5 条训练记录、2 条验证记录和 2 条测试记录。打开 `runs/demo/REPORT.md` 查看各阶段数量，再对照 `runs/demo/samples/` 中的保留样本和拒绝原因检查过滤效果。

默认拒绝覆盖已有目录。再次运行时可用 `--output runs/demo-2` 指定新目录。显式使用 `--overwrite` 时，管线先在临时目录完成构建，再备份旧目录并替换。

## 通用语料管线

[构建入口](pretrain_pipeline/pipeline.py) 按以下顺序处理文档。

1. **读取与抽取**。读取本地文件、JSONL、URL 列表或 WARC/WET 归档。解析 HTML 时提取正文，并保留 KaTeX 中的 TeX 源码。
2. **清洗与过滤**。先移除完全重复的文档和跨文档重复行，再规范化文本、遮蔽个人信息，按语言、质量和内容规则筛选。清洗后再次做文档精确去重。
3. **划分与去重**。通过稳定哈希划分数据集，在各集合内用 MinHash 和 LSH 查找候选，再用 Jaccard 相似度复核。跨集合检查优先保留训练集，其次是验证集，最后是测试集。
4. **打包与审计**。将文本编码为定长序列，导出样本、分布统计和文件校验值。配置 `evaluation.holdout_files` 后，还会检查语料与指定评测文本的 n-gram 重叠。

### 接入自己的数据

复制 [configs/demo.toml](configs/demo.toml) 到 `configs/local.toml`，保留其他配置，将示例中的两个 `[[sources]]` 块替换为自己的数据源。以下配置读取仓库根目录下的 `data/articles.jsonl`，每行一个 JSON 对象，正文放在 `text` 字段。

```toml
[[sources]]
type = "local_jsonl"
path = "../data/articles.jsonl"
source = "articles"
```

输入路径相对于配置文件所在目录解析，输出路径相对于命令的工作目录解析。首次运行建议限制输入量，抽查拒绝样本后再调整 `[filter]` 和 `[dedup]`。

```bash
python -m pretrain_pipeline build --config configs/local.toml --limit 1000 --output runs/articles
```

抓取网页可参考 [configs/web.toml](configs/web.toml)。以下命令会访问配置中列出的 URL，仅保存原始记录和抓取统计。

```bash
python -m pretrain_pipeline fetch --config configs/web.toml --output runs/raw-web
```

### 输出文件

以下路径均相对于本次构建的输出目录。`<split>` 取值为 `train`、`validation` 或 `test`。

| 路径 | 内容 |
| --- | --- |
| `data/<split>.jsonl.gz` | 清洗后的文本及来源等元数据 |
| `data/<split>.bin`、`data/<split>.json` | 序列数据及对应的编码、长度和填充信息 |
| `samples/*_sample.jsonl`、`samples/rejected.jsonl` | 保留样本、被过滤的文本片段及原因 |
| `REPORT.md`、`report.json` | 构建摘要、各阶段计数、去重和污染检查结果 |
| `config.resolved.json`、`manifest.json` | 本次配置快照、产物大小与 SHA-256 校验值 |

默认编码器将 UTF-8 字节映射为 0–255，使用 256 表示文档结束。若要估算指定模型的训练 token 数，请在 `[packing]` 中设置该模型的 `tokenizer`，并将 `tokenizer_revision` 固定到具体版本。

### 可选依赖

按需安装 [pyproject.toml](pyproject.toml) 中的扩展。安装后可用 `pretrain-data` 代替 `python -m pretrain_pipeline`。

| 安装命令 | 用途 |
| --- | --- |
| `python -m pip install -e '.[warc]'` | 读取 WARC/WET 归档 |
| `python -m pip install -e '.[language]'` | 启用 fastText 分类器，需另行提供模型文件和对应标签 |
| `python -m pip install -e '.[tokenizer]'` | 使用 Transformers 分词器 |

通用管线采用单进程处理，去重时需要在内存中保留文档和索引。默认语言与质量判断使用启发式规则，建议按来源和语言分别抽样检查。

## 数学教材与题库

书籍工具从源码目录运行。它根据[教材版本与页面范围](book_pipeline/editions.py)解析 PDF 文字层或重组 OCR 文本，将正文、习题和待核内容分开保存。导出时按书划分题库，检查同源题跨集重复及题干与正文的重叠。

**重建需要额外材料。** 请先按[原书重建指南](docs/BOOK_REBUILD.md)准备 PyMuPDF、pypdf、匹配版本的 PDF、前次 OCR 与候选记录，以及本地校对文件。仓库未包含完整原书和校对数据。可用 `BOOK_PDF_DIR` 指定原书目录。

```bash
python -m book_pipeline.rebuild --prior runs/books --out runs/books-next
python -m book_pipeline.proof --root runs/books-next
```

重建使用全新输出目录。以 `runs/books-next/` 为例，使用数据前请区分以下产物。

- `dataset/pretrain_corpus.jsonl` 包含已核对正文和仍需复核的片段。`dataset/visual_corpus.jsonl` 是其中对照原页核验过的子集，合并两者会引入重复。
- `dataset/rl/train.jsonl` 和 `dataset/rl/test.jsonl` 提供题干与来源信息，不含参考答案、奖励函数或解题轨迹。题库按书留出，正文仍可能包含同书讲解。
- `review/` 保存待核题目和页面，`audit/summary.json` 记录导出完整性检查结果，`latex/` 保存校样源文件。

需要回查原页时，按[混合审核指南](docs/BOOK_HARNESS.md)离线准备裁图与上下文。审核队列使用 SQLite 保存进度，支持断点续跑和争议复核。启用远程模型前，请确认相关文本和图像允许发送给服务提供方。

更多细节见 [OCR 与候选生成](docs/BOOK_PIPELINE.md) 和 [转录校对与修正](docs/BOOK_REVIEW.md)。

## 开发与测试

安装测试依赖后，可先运行通用管线的端到端测试。书籍和外部工具相关测试的依赖见对应模块文档。

```bash
python -m pip install -e '.[dev]'
python -m pytest tests/test_pipeline_e2e.py
```
