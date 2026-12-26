# 书籍字符审阅与修正流程

## 1. 分段审阅

每本书由一个独立子代理负责，读取：

- `runs/books/pages/<slug>.jsonl`：逐页文本；
- `runs/books/latex/<slug>.problems.jsonl`：题目候选；
- 原始 PDF：用于渲染核对。

审阅范围包括 OCR 错字、漏字、重字、标点、数学符号、上下标、题号、页眉页脚残留和文字层编码问题。子代理只写修正候选，不直接修改输入。

规范见 [AGENT_INSTRUCTIONS](../runs/books/review/AGENT_INSTRUCTIONS.md)。

## 2. 修正候选

每本书输出 `runs/books/review/<slug>.json`：

```json
{
  "book": "example",
  "reviewed_pages": 100,
  "reviewed_problems": 80,
  "corrections": [
    {
      "target": "page_text",
      "page": 27,
      "original": "错误原串",
      "replacement": "修正后",
      "confidence": 0.95,
      "category": "ocr_math_symbol",
      "evidence": "PDF第27页核对"
    }
  ],
  "uncertain": []
}
```

`target=problem` 时使用 `problem_id` 而不是页码。

## 3. 自动应用条件

只有同时满足以下条件才会自动应用：

- `confidence >= 0.9`；
- `original` 在指定页面或题目中唯一出现；
- 修正不是空操作；
- 题目修正能在重新解析后匹配到同一题号和来源页。

低置信度、歧义和无法定位的候选进入 `application_report.json` 的 `skipped`，不会静默应用。

## 4. 应用与重建

```bash
python3 -m book_pipeline.apply_reviews
python3 -m book_pipeline.structure
python3 -m book_pipeline.dataset
# 重新编译全部 LaTeX
python3 -m book_pipeline.finalize
```

应用前会在 `runs/books/review/backup/` 备份原始页面与题目文件。

## 5. 审计输出

- `heuristic_scan.json`：启发式可疑字符扫描。
- `<slug>.json`：分书修正候选。
- `application_report.json`：实际应用、跳过原因、分类统计。
- `dataset/audit.json`：重建后的完整性检查。
- `FINAL_REPORT.md`：最终汇总。

## 6. 原则

- 不猜公式，不补写原文，不改变作者风格。
- 编译成功不代表公式正确；OCR 数学内容仍需人工复核。
- 结构性问题（题目合并、漏题、无编号题）单独记录，不冒充字符修正。

## 7. 导出后的双路质量检测

在仓库根目录运行。输入为 dataset 下的 pretrain_corpus.jsonl 和 rl/problems_all.jsonl。只写新的审计目录，不修改正在运行的任务、原始数据、切分或打包文件。

```bash
# 全量离线扫描，给风险信号最多的 1 条渲染原图
conda run -n agent python -m book_pipeline.quality_audit --render --limit 1 --out runs/books/check-01

# 指定记录。使用自己的 OpenAI 兼容 Chat Completions 服务，密钥从 BOOK_AUDIT_KEY 读取
conda run -n agent python -m book_pipeline.quality_audit \
  --id zhou_shibian-p4b8a3b25a78c8bbf --out runs/books/check-02 \
  --base-url "$BOOK_API_URL" --text-model "$TEXT_MODEL" --vision-model "$VISION_MODEL"
```

- 可用 --book 限定书籍。--limit 限制渲染和调用模型的记录数，规则扫描仍覆盖所选范围。--id 可单独检查任意未命中项。仅指定 --text-model 和 --base-url 可做纯文本复核。裁图需要 PyMuPDF，模型调用需要 openai。默认不联网，启用模型会将所选文本及相应截图发送至指定服务，版权材料建议使用本地部署。
- 规则扫描查可疑字符、无任务指令、公式开头、正文标题及正文中疑似习题。按信号种数排序。没有指令词的填空题也可能成立，长正文更容易命中。命中率不能当作 OCR 错误率。
- 渲染前核对源文件 SHA-256。每个来源页按原始 OCR 相邻行匹配，保留上下文。缺失坐标或锚点不足时回退整页，crop_y 为 null。裁图可能漏掉未匹配的首尾，跨页或边界有疑问时检查原页。
- 每条最多三次请求。text_check 独立分析题意、完整性和公式合理性。vision 只读图，返回段落类别和转录。comparison 用文本模型对齐候选与转录，核对类别和公式。记录请求模型与服务返回模型名。模型须返回提示中约定的 JSON。请求失败、截断或格式异常保留复核标记。
- summary.json 汇总规则命中和状态。audit.jsonl 按优先级保存证据。unchecked 表示未检出且未复核，manual_review 表示待核，model_agreement 仅表示规则未命中且模型判断一致。任何状态均不自动放行或改写。建议按书籍和数据类型对命中与未命中项分层随机抽检，分别标注转录错误与分类错误，再评估精确率、召回率。
- 第 44 页案例应回到页面级修正 §1.4 边界，核对第 14 题结尾和定义 1.16 的公式，再重新切分、去重和打包。单独替换题干无法修复相邻记录。
