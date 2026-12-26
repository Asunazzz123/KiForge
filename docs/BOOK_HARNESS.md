# 数学书籍混合审核

入口为 `python -m book_pipeline.harness`，从项目根目录执行。Python 3.11+，准备阶段依赖 PyMuPDF，在线队列依赖 openai。原有 Step 清洗、导出及 `quality_audit` 可独立运行。

## 1. 离线准备

```bash
conda run -n agent python -m book_pipeline.harness prepare \
  --book zhou_shibian --limit 3 --out runs/books/my-review
conda run -n agent python -m book_pipeline.harness workflow \
  --out runs/books/my-review --max-calls 15
```

- 从 `runs/books/dataset` 的 `rl/problems_all.jsonl` 和 `pretrain_corpus.jsonl` 按规则命中数降序取前 N 条。默认 1 条，按全局数量限制。省略 --book 可选择多本书。--kind body、--kind problem 或 --id 用于限定类型或复核个案。高风险样本不能代表总体错误率。
- 每次准备使用新目录。检查数据文件读取前后哈希和 PDF 哈希。按行定位，无法可靠定位时保留整页。保存前后页片段、首尾页文本、原始记录与裁图。准备全量时注意磁盘占用。
- `run.json` 固化配置、数据哈希和代码版本。`queue.sqlite` 保存样本、状态、请求账本和阶段缓存。每本书的 JSON 摘要仅列前 25 条。不要编辑快照或将目录上传到公共仓库。
- `workflow.json` 是 [DeepSeek workflow 工具](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/workflow/tool-workflow/README.zh.md) 的参数对象。默认生成文件到此结束，不联网。

## 2. 启用原生多智能体

需要本机 dsh headless 已配置可用的模型服务。调用方环境还需通过安全渠道设置 BOOK_AUDIT_KEY，官方地址也支持 DEEPSEEK_API_KEY。子进程必须能继承该变量。不要把密钥放进 TOML、脚本、提示词或工作流参数。

```bash
conda run -n agent python -m book_pipeline.harness workflow \
  --out runs/books/my-review --max-calls 15 --launch
```

命令优先找 PATH 上的 dsh，找不到时使用 macOS DeepSeek Harness 桌面版内置 CLI。它通过 stdin 向 headless 提交一次 workflow 调用请求。模型负责发起工具调用，实际执行受本机插件、权限及上下文限制。会使用配置的远端服务处理书籍摘要、选中的正文、截图和审核结果。仅在允许发送这些材料时开启。

1. 每本书一个分析 Agent，并行读取摘要并选择优先类型。多数票决定队列先处理正文或题目，平票优先题目。
2. 执行 Agent 按固定命令启动 Python 队列一次。模型不决定调用上限。
3. 质量监督与争议复核并行读取审计输出，后者最多抽查三条争议及原图。建议写入 headless 最终输出 `orchestrator.log`。原生工作流的回答仅作参考，CLI 另查 SQLite 是否有未完成项。

若只需批量审核，以下命令可直接启动相同队列。两种入口共用缓存和累计请求上限。

```bash
conda run -n agent python -m book_pipeline.harness run \
  --out runs/books/my-review --max-calls 15 --live
conda run -n agent python -m book_pipeline.harness status --out runs/books/my-review
```

## 3. 审计和恢复

Python 按记录并发执行。每条先独立分析文本、检查章节和相邻页、只看截图转录，再对齐文本与转录。前三次请求不共享模型判断。规则命中、类别冲突、读图不清或非 ok 触发第五次仲裁。仲裁的 action 仅供人工处理。默认按 [官方模型名称](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) 配置 Flash 与 V4 Pro，可在准备前修改 [TOML](../configs/book_harness.toml)。

| 状态 | 含义 |
|---|---|
| pending / running | 等待执行或执行中，异常中断后可重新启动 |
| paused | 达到请求上限，增加累计上限后续跑 |
| failed | 失败，按 stage、error、http_status 排查后重跑 |
| agreement | 各路一致且无规则命中，仍需抽检 |
| disputed | 已有仲裁建议，保留隔离，等待复核 |

- `status` 从数据库重建 `summary.json` 和 `audit.jsonl`，同一目录只允许一个执行或导出进程。run 返回 2 表示仍有未完成记录。已完成的两类记录不会重跑。修改工作模型、输入或审核逻辑应重新 prepare。
- 预算按同一目录 Python 模型请求总次数计算，失败、重试、异常退出时尚未完成的预留也计数。重启时使用原命令，预算不足时调高 --max-calls。未收到完整响应的请求可能需要再次发送。dsh 上层模型消耗单独计算，不受该上限约束。
- 统计请求模型、实际返回模型和 token。可为每个请求模型填入每百万 token 输入、输出单价。费用仅按固定单价估算，缺失用量或价格时为 null。不同时间、缓存与真实账单可能有差异。
- 输出仅供审核，保留原文与证据。没有修改训练集、覆盖原 PDF、自动应用仲裁或重新打包的步骤。

## 4. 从原页开始的视觉转录

`pages` 适合扫描书、漏题和错切页。输入只需要 PDF 与对应的 inventory.json，可选用 OCR 坐标。保留 `prepare` 供复核旧样本。两种模式的队列不可混用，升级后原队列仍可通过 status 导出，新版本需另建快照。

```bash
conda run -n agent python -m book_pipeline.harness pages \
  --book zhou_shibian --start 61 --end 62 --out runs/books/reading-61
conda run -n agent python -m book_pipeline.harness run \
  --out runs/books/reading-61 --max-calls 20 --live
```

第一步离线渲染，默认根目录为 runs/books-v2。第二步会把指定书页和裁片发送至已配置服务，也可按前文使用 workflow。每次选择连续 1–6 页，跨页题应在同一窗口。一个窗口是一个 SQLite 任务。窗口外上下文缺失需另建更宽的窗口。预算按整个快照累计，耗尽后用更高的上限重跑，已缓存阶段不再调用。

[模型配置](../configs/book_visual.toml) 使用一个 OpenAI 兼容网关。layout、reader_a、reader_b、arbiter 必须能看图，semantic 只需文本。分别可用 BOOK_AUDIT_LAYOUT、BOOK_AUDIT_READER_A、BOOK_AUDIT_READER_B、BOOK_AUDIT_ARBITER、BOOK_AUDIT_SEMANTIC 覆盖模型名，优先于 BOOK_AUDIT_MODEL。建议配置两个不同视觉模型与独立仲裁模型。默认同模型仅用于试运行。两路请求名相同、返回名相同或缺失时标注 independence_unconfirmed。名称不同也不能保证底层权重不同。

- 每个窗口首先发送 144 DPI 整页，由视觉模型返回按阅读顺序排列的纵向区间。每段可以跨页。利用已有坐标检查遗漏和扩展裁片，模型不会看到旧 OCR 文本。当前使用全宽裁片，双栏或复杂图文排版需复核。
- 每块执行两次隔离的 216 DPI 读图，再做一次语义审核。Python 对比文本、编号、类别、完整性和数学符号。差异、残缺或无法辨认触发一次额外的 360 DPI 原图仲裁。排版差异也可能触发仲裁。仲裁只提供建议。语义模型只看到候选文本。
- audit.jsonl 保存两份转录、差异、版面缺口、仲裁证据与实际模型名。summary.json 的 states 按窗口计数，blocks 按完成的段落计数。body.jsonl、problem.jsonl 仅含双路一致候选，review.jsonl 保留争议。全部 needs_review=true，输出与正式数据集隔离。核准后再纳入本地转录并按 BOOK_REBUILD.md 重建。

## 5. ACP 和 OpenAI 混用

`book_pipeline.harness` 的 prepare 与 pages 共用提供方路由。未配置 provider 时仍走原生 OpenAI SDK Chat Completions。纯 ACP 示例见 [book_acp.toml](../configs/book_acp.toml)，混合示例见 [book_mixed.toml](../configs/book_mixed.toml)。可调整 provider 设置全局默认值，再通过 routes 指定阶段。旧版独立 quality_audit 和 Step 对照实验脚本继续直连 OpenAI 协议。

| provider | 运行入口 | 模型选择 |
|---|---|---|
| openai | base_url 和 key_env | models 中的服务模型名 |
| codex | codex-acp | default 使用客户端当前模型 |
| claude | claude-agent-acp | default 使用 Claude Agent SDK 会话模型 |
| antigravity | agy acp | default 使用 Antigravity CLI 会话模型 |

两个 Node 适配器固定在 tools/acp/package-lock.json。换机器可用 npm ci --prefix tools/acp --ignore-scripts 安装，另需可用的 agy 命令。可执行文件先查 PATH，再查项目 tools/acp/node_modules/.bin。使用客户端已有的认证。Antigravity 在新建会话时报 -32000 时，请在本机终端运行 agy acp --login 并完成登录。不会自动切换到其他服务。

```bash
conda run -n agent python -m book_pipeline.harness probe --session
conda run -n agent python -m book_pipeline.harness pages \
  --config configs/book_acp.toml --book zhou_shibian --start 44 --out runs/books/acp-check
conda run -n agent python -m book_pipeline.harness run \
  --out runs/books/acp-check --live --max-calls 12
```

probe 仅初始化协议，--session 另建空会话查看模型，--provider 可单测一路。prepare 的阶段名为 text、structure、vision、comparison、judge。pages 的阶段名为 layout、reader_a、reader_b、arbiter、semantic。纯 ACP 无需 BOOK_AUDIT_KEY。BOOK_AUDIT_MODEL 仅覆盖 OpenAI 路由，视觉模式的分阶段环境变量仍可覆盖具体模型。指定 ACP 模型时优先通过 session/set_config_option 设置，兼容 session/set_model。使用代理默认模型时若更改了账号或模型，应新建队列以隔离结果缓存。旧快照仍可 status 导出，版本变更后需新建运行目录。

每次调用独立启动进程和临时工作目录，以 JSON-RPC 2.0 经标准输入输出传输。图像直接传入 ACP image 块，未声明视觉能力时拒绝请求。客户端不提供文件、终端或 MCP 服务，拒绝权限申请，收到工具调用即停止。临时工作目录不构成操作系统沙箱，请核对本机客户端权限与远端模型配置。执行 --live 后图片与文本将发送给对应客户端。

summary.json 的 providers 统计各路请求次数。模型名来自会话选择信息，不证明后端实际模型身份。用量仅采用返回的 inputTokens 和 outputTokens，缺少时记 missing_usage。--max-calls 限制 Harness 请求数，无法限制客户端内部请求次数或订阅额度。

### 只调用 Codex

使用 [book_codex.toml](../configs/book_codex.toml) 将全部阶段指向 codex。按需要显式传入本机 Codex 路径和系统 HTTP 代理，以下是本机示例。代理变量只传给 Codex 子进程。若直连可用，可省略代理。使用同一个模型完成两路读图时仍标记 independence_unconfirmed。

```bash
export BOOK_AUDIT_CODEX_PATH="$(command -v codex)"
export BOOK_AUDIT_CODEX_PROXY=http://127.0.0.1:7890
conda run -n agent python -m book_pipeline.harness probe --provider codex --session
conda run -n agent python -m book_pipeline.harness pages --config configs/book_codex.toml \
  --book zhou_shibian --start 30 --out runs/books/codex-next
conda run -n agent python -m book_pipeline.harness run --out runs/books/codex-next --live --max-calls 1
```

最后一条命令只允许一次版面分析。预算暂停时退出码为 2，调高同一目录的累计上限即可继续。若要重复之前的配对实验，以下命令会给 Codex 发送原实验的 11 张图，分 9 个独立会话，只对比整页转录，不走多阶段裁图、审核及仲裁。请保留 runs/step5-paired/plan.json 和对应 PNG，使用新的输出目录。未返回 token 时不填估算值。

```bash
conda run -n agent python -m book_pipeline.codex_compare --out runs/codex-paired-next
```

## 6. 项目级 Skill

[书籍审核技能目录](../book_pipeline/skills/) 随项目维护。Harness 按阶段显式注入正文，不要求各客户端发现全局 Skill。OpenAI 接口使用 system 消息，ACP 将同一份指令作为 session/prompt 的文本块发送。DeepSeek workflow 生成时将三种角色的指令写入 args.skills，执行队列的子代理只负责跑固定命令。输出字段由各阶段的代码约定并校验。

| Skill | 调用阶段或角色 |
|---|---|
| [book-layout](../book_pipeline/skills/book-layout/SKILL.md) | layout、书籍分析 |
| [problem-segmentation](../book_pipeline/skills/problem-segmentation/SKILL.md) | layout、structure、书籍分析 |
| [math-transcription](../book_pipeline/skills/math-transcription/SKILL.md) | reader_a、reader_b、vision |
| [math-verification](../book_pipeline/skills/math-verification/SKILL.md) | semantic、text、comparison |
| [dispute-resolution](../book_pipeline/skills/dispute-resolution/SKILL.md) | arbiter、judge、争议复核 |
| [dataset-audit](../book_pipeline/skills/dataset-audit/SKILL.md) | 质量监督 |

```bash
conda run -n agent python -m book_pipeline.harness skills
conda run -n agent python -m book_pipeline.harness skills --stage reader_a
```

第一条输出路由与文件 SHA-256，第二条预览指定阶段的 Skill 正文。编辑时保留 name 和 description 单行字段。进程启动后缓存已读版本，修改后用新进程、新目录重新 prepare 或 pages。run.json 记录版本，已成功的模型阶段在 audit.jsonl 中标注 skills。旧队列可通过 status 查看。独立的 step_compare、codex_compare 和 quality_audit 不加载这些指令，以便保留原实验对照。
