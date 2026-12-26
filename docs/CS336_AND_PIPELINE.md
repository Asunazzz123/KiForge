# CS336 课程要求与预训练数据管线知识整理

核对日期：2026-12-12。课程页面当前为 **Stanford CS336 Spring 2026**；Assignment 4 讲义版本 **26.0.1**。课程内容和仓库会更新，实际使用时应重新核对。

## 1. CS336 对数据工作的要求

### 1.1 课程定位

CS336 是“从零构建语言模型”，覆盖数据收集与清洗、Transformer、训练、评估和部署。课程明确强调 Python 与软件工程能力，作业代码量远大于一般 AI 课程。数据相关任务是 **Assignment 4: Data**，不是独立的数据科学选修。

官方材料：

- [课程主页与作业说明](https://cs336.stanford.edu/)
- [Assignment 4 仓库](https://github.com/stanford-cs336/assignment4-data)
- [Assignment 4 讲义 PDF](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf)
- [Lecture 13: Data I](https://github.com/stanford-cs336/lectures/blob/main/lecture_13.py)
- [Lecture 14: Data II](https://github.com/stanford-cs336/lectures/blob/main/lecture_14.py)

### 1.2 作业的完整链路

讲义要求从 Common Crawl 的 WARC/WET 开始，最终训练模型验证数据质量：

1. **观察原始数据**：比较 WARC 与 WET，判断 URL、语言、主题、页面类型和文本质量。
2. **HTML → 正文**：处理非 UTF-8 编码，移除导航、页脚、脚本等噪声；比较自己的抽取与 WET。
3. **语言识别**：返回语言标签与 0–1 置信度；讨论语言分布变化、低资源语言和级联过滤误差。
4. **PII 遮蔽**：邮箱、美国常见电话格式、IPv4；讨论误遮、漏遮和下游影响。
5. **有害内容过滤**：NSFW、toxic speech；讨论分类器训练集偏置、阈值和级联错误。
6. **Gopher 质量规则**：词数 50–100,000、平均词长 3–10、省略号行比例、含字母词比例等。
7. **质量分类器**：用 Wikipedia 正例与 Common Crawl 负例训练 fastText 分类器，输出高低质量标签和分数。
8. **精确行去重**：统计全文行频，移除跨文档重复行。
9. **MinHash + LSH**：n-gram 集合签名、LSH 候选、真实 Jaccard 复核、聚类后保留代表文档。
10. **过滤与检查**：报告每步保留量；检查 5 条保留样本、5 条被过滤/修改样本、5 条被丢弃样本。
11. **分词与序列化**：GPT-2 tokenizer，每篇文档后加 `<|endoftext|>`，整数 ID 保存为 `numpy.uint16`。
12. **训练验证**：固定 GPT-2 小型模型与训练流程，在 Paloma C4 100 domains 验证集上最小化困惑度；不得把验证文本复制进训练集。

关键不是“跑通脚本”，而是建立**处理决策 → 数据变化 → 下游模型效果**的证据链。

### 1.3 本实现与课程任务的对应

| 课程要求 | 本项目实现 | 生产/作业增强 |
|---|---|---|
| WARC/WET 输入 | `warcio` 可选 reader；WET 按纯文本处理 | 分片并行、断点续跑、记录级错误隔离 |
| HTML 抽取 | 标准库块级正文抽取、BOM/meta/UTF-8/cp1252 解码 | trafilatura / Resiliparse，按站点类型评估 |
| 语言识别 | 启发式；可加载 `lid.176.bin` | 176 语言 fastText，抽样校准阈值 |
| PII | 邮箱、电话、有效 IPv4 遮蔽与计数 | Presidio/Spark NLP、语言与区域规则、人工误遮评估 |
| 有害内容 | 可配置多个 fastText 模型、标签和阈值 | 使用课程提供的 Jigsaw 模型；校准并审计级联误差 |
| 质量 | Gopher 类规则 + 可学习 fastText 分数 | Wikipedia/CC 或 DCLM 风格正负例训练 |
| 去重 | 精确文档、精确行、MinHash+LSH、Jaccard 复核 | 外部排序、分片、Bloom filter、子串去重 |
| 防泄漏 | train/val/test 稳定哈希划分；val/test 对 train、test 对 val 去重 | 与 benchmark 做 n-gram/文档级污染审计 |
| 构造 | JSONL.gz + 无截断 packing + EOS + padding 元数据 | 固定 BPE revision、文档隔离 attention mask、memmap |
| 评估 | 漏斗、分布、保留/拒绝样本、n-gram 重叠、checksum | 固定模型与训练预算的验证损失、下游任务 |
| 模型训练 | 不在本项目范围内 | 接入课程训练脚本或内部训练框架 |

**有意保留的差异**：本项目不复制课程训练代码，不包含 Paloma 数据下载，也不声称默认字节 tokenizer 与 GPT-2 token 数可比。

## 2. 预训练数据管线的知识体系

### 2.1 抓取与来源治理

大模型通常不自行爬取整个互联网，而是使用公开快照。Common Crawl 提供：

- **WARC**：原始 HTTP 响应、URL、抓取时间、服务器元数据。
- **WAT**：较高层元数据，例如链接与页面标题。
- **WET**：从 HTML 抽取的纯文本，已经是有损转换。

工程上应先确定目标领域、语言、时间范围、许可/条款和去重粒度，再选择数据源。来源记录至少包括 URL、域名、抓取时间、快照版本、许可证/条款、内容哈希和处理版本。公开可访问不等于可自由训练；robots 是礼貌规范，也不能替代版权/合同分析。

自建抓取需要 URL 发现、去重、 politeness、robots、超时、重定向验证、编码处理、MIME 过滤和失败重试。生产系统通常优先消费成熟快照，而不是维护大规模爬虫。

### 2.2 转换与清洗

HTML 抽取是有损线性化：导航、广告、登录框、脚本应移除，但表格、代码、列表、数学公式和正文顺序需要尽量保留。WET 省去抽取工作，却无法恢复被抽取器误删的内容。

常见清洗包括：

- Unicode 规范化、控制字符、换行和空白处理。
- 语言识别与目标语言过滤。
- 重复导航、模板页、付费墙、登录页、空页面和乱码过滤。
- PII 遮蔽；遮蔽策略要同时考虑漏遮与误遮。
- 有害内容分类；不能把分类器分数当作客观事实。
- 版权、垃圾信息、数据投毒和恶意内容治理。

过滤是级联的：每一步都会改变后续分布。应记录**非互斥原因计数**和**互斥漏斗保留量**，并抽样检查。

### 2.3 质量筛选

质量筛选可分三类：

1. **规则**：Gopher/C4 类启发式。快、透明、易审计，但语言与领域偏差明显。
2. **生成式评分**：KenLM 等 n-gram 语言模型困惑度。偏好“像训练语料”的文本，不等于事实正确。
3. **判别式分类**：fastText、DCLM 风格质量分类器、FineWeb-Edu 风格教育价值分类器。需要定义正负例、验证标签质量和阈值。

DCLM 的经验说明：分类器的参考集决定“好数据”的含义。用指令数据作正例会偏向某种写作风格；用 Wikipedia 作正例会偏向百科文本。应在目标语言、代码、数学、多领域场景分别校准。

### 2.4 去重

- **精确文档去重**：规范化后 SHA-256；镜像站、抓取重复。
- **精确行/段落去重**：移除跨文档重复的菜单、页脚、许可证和模板句。
- **近似文档去重**：文档表示为 n-gram 集合，MinHash 估计 Jaccard，LSH 找候选，再精确计算 Jaccard。
- **子串去重**：后缀数组等，适合发现长段原文复制，但存储与计算成本高。
- **语义去重**：embedding + 聚类，能发现改写冗余，但可能误删合理变体、代码或专业知识。

MinHash 的性质：若 `h` 是随机置换，则 `Pr[min(h(A)) = min(h(B))] = Jaccard(A,B)`。使用 `k` 个签名、`b` 个 band、每 band `r` 个签名时，候选碰撞概率为：

`P(collision | s) = 1 - (1 - s^r)^b`

阈值近似由 `(1/b)^(1/r)` 决定。增加 `r` 提高精度、降低召回；增加 `b` 提高召回、降低精度。LSH 候选必须做精确 Jaccard 复核，不能把碰撞直接当重复。

去重还要考虑训练/验证/测试隔离。只在各 split 内部去重，会让近似副本跨集合泄漏。LSH 本质是概率性的：报告中的 `lsh_miss_probability_at_threshold` 只是阈值处的理论候选遗漏概率，不是“零泄漏”证明；高价值评测集应增加全对比或子串审计。

### 2.5 数据构造与混合

清洗后的文档需要固定 tokenizer、EOS 和序列格式。packing 不应静默截断长文档；若拼接文档，需要文档边界和 attention mask，避免无关文档互相注意。

多来源混合不是简单按原始 token 数比例采样。常见策略包括均匀、比例、幂次混合和 UniMax。设训练总 token 为 `T`、来源 `s` 的 token 数为 `N_s`、目标占比为 `p_s`，该来源的 epoch 数为：

`epochs_s = p_s * T / N_s`

高质量小数据集被过度重复会过拟合。应通过小规模训练比较混合比例，并限制 epoch；小规模最优比例不一定能迁移到大尺度。

### 2.6 评估

必须区分三层评估：

1. **数据健康**：保留率、长度/来源/语言分布、重复率、PII/有害样本、空文本、乱码、域名集中度。
2. **污染与泄漏**：训练集与验证/测试/benchmark 的文档哈希、n-gram containment、子串重叠。
3. **模型效果**：固定架构、tokenizer、优化器、训练 token 数与随机种子，比较验证损失、下游基准和生成样本。

只看“留下了多少 token”会偏好激进或宽松过滤器；只看困惑度也可能被重复数据或 benchmark 泄漏欺骗。课程要求人工查看保留与拒绝样本，正是为了发现指标看不到的系统性错误。

## 3. 相关开源工作

下表中的“角色”比“是否最新”更重要：数据源、工具、成品数据集和基准不能互相替代。

| 项目 | 角色/环节 | 关键机制与价值 | 主要边界 |
|---|---|---|---|
| [Common Crawl](https://commoncrawl.org/get-started) | 数据源/格式 | 开放网页快照，WARC/WAT/WET | 原始网页噪声、重复、PII、许可风险 |
| [CCNet](https://github.com/facebookresearch/cc_net) | 完整经典管线 | 段落去重、fastText 语种、Wikipedia KenLM 质量分桶 | 计算较重；困惑度不等于事实质量 |
| [trafilatura](https://github.com/adbar/trafilatura) | 抓取/正文抽取 | 规则抽取正文与元数据，可离线处理 HTML | 不做跨文档去重或模型质量分类 |
| [Resiliparse](https://resiliparse.chatnoir.eu/) | HTML/编码/抽取 | 鲁棒编码检测与正文抽取，CS336 推荐 | 仍需下游过滤和去重 |
| [DataTrove](https://github.com/huggingface/datatrove) | 管线编排 | reader/extractor/filter/dedup/tokenizer/writer，多执行后端 | 不是一键质量保证；需设计分片与预算 |
| [text-dedup](https://github.com/ChenghaoMou/text-dedup) | 去重工具箱 | MinHash+LSH、SimHash、Bloom、后缀数组子串去重 | 各算法规模与成熟度不同 |
| [deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) | 精确子串去重 | ExactSubstr 输出跨文档重复区间 | 研究代码，内存/磁盘开销高 |
| [SemDeDup](https://github.com/facebookresearch/SemDeDup) | 语义去重 | embedding + K-means + 距离剪枝 | 成本高，可能误删合法变体 |
| [fastText](https://fasttext.cc/docs/en/language-identification.html) | 轻量分类 | 176 语言识别、质量/有害分类器训练 | 学标签分布，不验证事实性 |
| [DCLM / DataComp-LM](https://github.com/mlfoundations/dclm) | 基准+数据配方 | 统一比较数据处理方法；fastText 质量过滤 | 分类器继承参考域偏置 |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | 英文网页成品/配方 | trafilatura、fastText、规则、MinHash、PII | 英文通用为主，代码覆盖有限 |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 教育价值筛选 | 大模型标注→小分类器蒸馏 | 成本与教育域偏置 |
| [Dolma](https://github.com/allenai/dolma) | 混合语料+工具 | 开放 3T token 配方、规则、Bloom 去重 | 默认英语，面向 OLMo 配方 |
| [RedPajama](https://github.com/togethercomputer/RedPajama-Data) | 开放数据配方 | V1 复现 LLaMA 风格，V2 保留质量信号 | 版本/快照/条款不同，不能混为一谈 |
| [SlimPajama](https://huggingface.co/datasets/cerebras/SlimPajama-627B) | 开放成品语料 | RedPajama 的清洗去重子集 | 数据卡当前可访问性需自行核验 |
| [Data-Juicer](https://github.com/datajuicer/data-juicer) | 文本/多模态数据算子 | YAML 组合大量 filter/mapper/dedup，Ray/S3 | 算子多不代表质量好，需样本验证 |
| [OpenDataLab](https://opendatalab.com/) | 数据平台/描述 | 检索、下载、DSDL、文档解析配套 | 不是 datatrove 类编排器 |
| [MinerU](https://github.com/opendatalab/MinerU) | PDF/Office 解析 | 版面与公式感知的文档转 Markdown | 不是通用网页清洗器 |

**选型建议**：

- 英文 Common Crawl：Common Crawl/WARC → trafilatura → DataTrove → fastText/规则 → MinHash。
- 中文或多模态：评估 Data-Juicer，补充中文分词、语言识别、PII 和领域评测。
- PDF/Office：OpenDataLab/MinerU 或 Docling 先解析，再进入统一质量与去重管线。
- 极小规模/教学：本项目零依赖基线即可；不要直接用于生产万亿 token 语料。

## 4. 构建要点

### 4.1 先定义目标，再选择过滤器

明确模型用途、语言、代码/数学比例、目标 token 数、训练预算、允许的许可来源和评测集。没有目标域，“高质量”就无法定义。

### 4.2 每一步都可追溯、可回放

保存输入快照 ID、代码版本、配置哈希、随机种子、tokenizer revision、规则/模型版本和输出内容哈希。不要覆盖旧结果；拒绝输入/输出路径重叠。失败时保留隐藏的临时目录供检查。

### 4.3 小样本驱动，而不是只调总量

每步同时检查保留与拒绝样本；按语言、域名、长度和内容类型分层。阈值变化应做消融，并观察下游验证损失，而不是只追求更高保留率。

### 4.4 去重参数与数据规模匹配

本项目的 128 hashes / 16 bands / 5-gram / 0.8 是教学默认值。生产需根据重复对分布、误删成本和分片方式校准。LSH 只产生候选；必须精确复核，并限制巨大 bucket 的比较成本。

### 4.5 防止级联误差和泄漏

语言误判会让质量分类器收到错误语言；PII 误遮会破坏实体；过度去重会删除小领域知识。训练/验证/测试以及 benchmark 之间都需要污染审计。不要用验证集内容训练过滤器。

### 4.6 数据指标必须接到模型效果

数据健康是必要条件，不是充分条件。最终比较应固定训练流程和预算，报告验证损失、学习曲线、下游任务、生成样本和重复记忆风险。

## 5. 本项目的实际运行与生产化路线

当前实现包含可运行的抓取、过滤、去重、packing 和评估，详见 [README](../README.md)。主要生产化工作：

1. 用 DataTrove 或 Ray 做分片并行与断点续跑。
2. 将内存内 MinHash 改为外部排序分片，增加子串去重。
3. 用 trafilatura/Resiliparse 替换简化 HTML parser，并建立抽取质量测试集。
4. 训练并校准语言、质量、有害内容分类器，保存模型卡与阈值报告。
5. 增加许可/条款来源治理、数据撤销与删除机制。
6. 固定真实 tokenizer revision，添加文档级 attention mask 与 memmap reader。
7. 接入固定模型训练和 held-out benchmark，完成数据消融。
