# 预训练数据管线（CS336 工程练习）

一个**零第三方运行时依赖、可复现、可审计**的预训练数据管线：从 URL、HTML/文本、JSONL、WARC/WET 输入，完成抓取、正文抽取、清洗、质量/语言/PII/有害内容过滤、精确与近似去重、数据划分、序列打包和数据健康评估。

> 课程政策提醒：CS336 官方允许 LLM 用于低层编程或高层概念问题，但禁止直接用它完成作业。本项目是独立工程练习/生产模板，不是课程提交件，也不保证符合作业提交政策。若用于作业，请遵守课程当前政策。

## 快速开始

要求 Python 3.11+。默认演示完全离线，不需要安装依赖。

```bash
python3 examples/make_demo.py
python3 -m pretrain_pipeline validate-config --config configs/demo.toml
python3 -m pretrain_pipeline build --config configs/demo.toml
python3 -m pytest                       # 需要 pytest
```

真实网页冒烟测试（会访问 `examples/urls.txt` 中的公开网页）：

```bash
python3 -m pretrain_pipeline build --config configs/web.toml --overwrite
```

安装可选能力：

```bash
python3 -m pip install -e '.[dev,warc,language,tokenizer]'
# WARC/WET: .[warc]；fastText 语言/质量/有害分类: .[language]；真实 BPE: .[tokenizer]
```

可选 fastText 模型在 `[filter]` 中配置；`min_quality_score` 同时是启发式和学习模型统一的保留阈值：

```toml
[filter]
languages = ["en"]
language_model = "models/lid.176.bin"
quality_model = "models/quality.bin"
quality_label = "__label__high_quality"
min_quality_score = 0.5

[[filter.harmful_models]]
path = "models/nsfw.bin"
label = "__label__nsfw"
threshold = 0.5

[[filter.harmful_models]]
path = "models/hate.bin"
label = "__label__hate"
threshold = 0.5
```

模型标签必须与训练时一致；这些分数仍需人工抽样校准。

只抓取、不运行后续过滤：

```bash
python3 -m pretrain_pipeline fetch --config configs/web.toml --output runs/raw-web
```

## 已实现的流程

```text
本地 HTML/文本、JSONL、URL、WARC/WET
  → 编码检测与正文抽取（ShokaX/Hexo 容器、KaTeX TeX 保留）
  → 原始文档精确去重、跨文档精确行去重
  → Unicode/空白规范化、PII 遮蔽
  → 语言识别、Gopher 类规则、质量/有害内容过滤
  → 过滤后精确去重
  → 稳定哈希 train/validation/test 划分
  → MinHash+LSH 近似去重、精确 Jaccard 复核
  → validation/test 对 train 及 test 对 validation 的防泄漏去重
  → JSONL.gz + 无截断 token packing + 数据健康/污染评估
  → 样本审计、报告、配置快照、SHA-256 manifest
```

## 书籍 OCR 与 RL 题目集

当前使用 [原书重建流程](docs/BOOK_REBUILD.md)。查看 [分书统计](runs/books-v2/dataset/REPORT.md)、[题库校样](runs/books-v2/latex/questions.pdf) 和 [原图核对正文](runs/books-v2/latex/body.pdf)。

[DeepSeek Harness 混合审核](docs/BOOK_HARNESS.md) 支持原页裁图、分阶段复核、SQLite 断点续跑和争议仲裁。默认离线准备。

首版书籍管线的 OCR 与课后题分离流程见 [BOOK_PIPELINE.md](docs/BOOK_PIPELINE.md)，实际输出见 [书籍数据报告](runs/books/dataset/REPORT.md)。

## 目录

| 路径 | 作用 |
|---|---|
| [pretrain_pipeline](pretrain_pipeline/) | 管线源码 |
| [configs/demo.toml](configs/demo.toml) | 离线示例配置 |
| [configs/web.toml](configs/web.toml) | 真实网页示例配置 |
| [configs/yuuko.toml](configs/yuuko.toml) | Yuuko.site 文章抓取与清洗配置 |
| [tests](tests/) | 195 项离线回归测试 |
| [docs/CS336_AND_PIPELINE.md](docs/CS336_AND_PIPELINE.md) | 课程要求、知识体系、开源工作与构建要点 |
| [docs/SOURCES.md](docs/SOURCES.md) | 官方资料与引用来源 |
| [docs/BOOK_PIPELINE.md](docs/BOOK_PIPELINE.md) | 书籍 OCR、LaTeX、预训练语料与 RL 题目集 |
| [docs/BOOK_REVIEW.md](docs/BOOK_REVIEW.md) | 分段字符审阅、修正候选与应用审计 |
| [runs/demo/REPORT.md](runs/demo/REPORT.md) | 实际离线运行报告 |

## 输出

每次运行生成一个独立目录；默认拒绝覆盖。显式 `--overwrite` 时先构建临时目录，成功后替换，并保留旧目录备份。

- `data/{train,validation,test}.jsonl.gz`：规范化文本与完整元数据。
- `data/*.bin` + `*.json`：扁平整数 token 数组及 packing 元数据。
- `samples/*_sample.jsonl`：等距抽样的保留样本；`rejected.jsonl`：拒绝样本与原因。
- `report.json` / `REPORT.md`：漏斗、分布、去重、污染审计与局限。
- `config.resolved.json`：解析后的绝对路径与配置。
- `manifest.json`：每个产物的字节数与 SHA-256。

默认 tokenizer 是**无损 UTF-8 字节 ID（0–255）+ EOS（256）**，不是 GPT-2 BPE。若与公开模型的 token 数比较，请在配置中使用真实 tokenizer，并把 `tokenizer_revision` 固定到具体 commit，而不是 `main`。

## 实际演示结果

离线示例输入 14 条记录：原始精确去重后 13 条，质量/语言过滤后 11 条，最终 train/validation/test = **5/2/2**。真实网页冒烟测试成功抓取并保留 CS336 课程页与 Common Crawl 入门页。完整数字见 [demo 报告](runs/demo/report.json) 与 [web 报告](runs/web/report.json)。

Yuuko.site 文章测试：从 8 个列表页发现 76 个唯一文章 URL，全部抓取成功；清洗后保留 **71 篇**（68 篇中文、3 篇英文），5 篇因正文不足 40 字被拒绝。最终 train/validation/test = **57/7/7**，共 270,185 字符。详见 [Yuuko 审计](runs/yuuko/AUDIT.md) 与 [运行报告](runs/yuuko/REPORT.md)。

## 边界

抓取器会验证并固定公网 IP、保留正确 Host/SNI、禁用隐式重定向与环境代理，并在每次重定向后重新检查 robots 与地址。输入按文档预算流式读取，WARC/WET 记录有默认 10 MB 上限。

这是单进程、内存内教学基线，不是万亿 token 生产系统。默认语言/质量判断是透明启发式，不代表事实质量；数据健康指标也不能替代固定模型、固定训练算力下的验证集损失和下游评测。生产环境应换用分片外部排序、trafilatura/Resiliparse、训练并校准 fastText 分类器、固定数据版本与许可来源。详见 [构建要点](docs/CS336_AND_PIPELINE.md#构建要点)。
