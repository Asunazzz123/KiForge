# 资料来源

本页列出 2026-12-12 实际读取或核对的官方资料。网页内容会变化；课程作业、模型数据卡和软件功能应以使用时版本为准。

## CS336 官方

- [CS336 Spring 2026 课程主页](https://cs336.stanford.edu/)：课程定位、作业列表、Data I/II 日程、AI 政策。
- [Assignment 4 仓库 README](https://github.com/stanford-cs336/assignment4-data/blob/main/README.md)：数据、环境与提交结构。
- [Assignment 4 讲义 PDF](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf)：本项目的课程要求主依据；本地副本见 `docs/reference/cs336_assignment4_data.pdf`。
- [Lecture 13: Data I](https://github.com/stanford-cs336/lectures/blob/main/lecture_13.py)：来源、版权、CCNet、C4、Gopher、FineWeb、Dolma、DCLM、Nemotron-CC、The Stack。
- [Lecture 14: Data II](https://github.com/stanford-cs336/lectures/blob/main/lecture_14.py)：转换、过滤、MinHash/LSH、数据混合、合成数据。
- [Assignment 4 WET reader](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_data/wet_files.py)：fastText 英语过滤与 Common Crawl WET 读取。
- [Assignment 4 去重测试](https://github.com/stanford-cs336/assignment4-data/blob/main/tests/test_deduplication.py)：精确行去重、MinHash+LSH 的输入输出契约。

## 管线与开源工作

- [Common Crawl Get Started](https://commoncrawl.org/get-started)
- [CCNet](https://github.com/facebookresearch/cc_net) · [论文](https://arxiv.org/abs/1911.00359)
- [trafilatura](https://github.com/adbar/trafilatura) · [文档](https://trafilatura.readthedocs.io/)
- [DataTrove](https://github.com/huggingface/datatrove)
- [text-dedup](https://github.com/ChenghaoMou/text-dedup)
- [Google deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) · [论文](https://arxiv.org/abs/2107.06499)
- [SemDeDup](https://github.com/facebookresearch/SemDeDup) · [论文](https://arxiv.org/abs/2303.09540)
- [fastText 语言识别](https://fasttext.cc/docs/en/language-identification.html)
- [DCLM](https://github.com/mlfoundations/dclm) · [论文](https://arxiv.org/abs/2406.11794)
- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) · [论文](https://arxiv.org/abs/2406.17557)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [Dolma](https://github.com/allenai/dolma) · [论文](https://arxiv.org/abs/2402.00159)
- [RedPajama](https://github.com/togethercomputer/RedPajama-Data)
- [Data-Juicer](https://github.com/datajuicer/data-juicer) · [中文文档](https://datajuicer.github.io/data-juicer/zh_CN/main/index_ZH.html)
- [OpenDataLab](https://opendatalab.com/) · [MinerU](https://github.com/opendatalab/MinerU)

## 本次抓取站点

- [Yuuko.site](https://yuuko.site/)：用户确认其为个人网站并授权直接抓取；robots 与 content signals 快照见 `runs/yuuko/robots.snapshot.txt`，授权说明见 `runs/yuuko/SOURCE_NOTICE.md`。

## 重要说明

- 本项目的 HTML parser、启发式语言/质量分数、MinHash 实现和 HTTP fetcher 是独立教学代码，没有复制课程实现。
- 开源项目的功能描述来自其官方仓库/文档；选型与优缺点分析是工程判断。
- 真实网页冒烟测试仅抓取公开页面用于验证管线，不代表这些页面的内容可自由用于模型训练。
