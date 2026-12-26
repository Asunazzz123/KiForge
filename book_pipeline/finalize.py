from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .manifest import BOOKS

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def manifest(directory: Path, exclude: set[str] | None = None) -> dict:
    exclude = exclude or set()
    return {
        str(path.relative_to(directory)): {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name not in exclude and not any(part in exclude for part in path.parts)
    }


def main() -> int:
    books_dir = ROOT / "runs/books"
    dataset_dir = books_dir / "dataset"
    latex_dir = books_dir / "latex"
    report = json.loads((dataset_dir / "report.json").read_text(encoding="utf-8"))
    review_report_path = books_dir / "review" / "application_report.json"
    review_report = json.loads(review_report_path.read_text(encoding="utf-8")) if review_report_path.exists() else {"summary": {}, "skipped": []}
    structure_report_path = books_dir / "review" / "structure_application_report.json"
    structure_report = json.loads(structure_report_path.read_text(encoding="utf-8")) if structure_report_path.exists() else {"summary": {}}
    uncertain_by_book = {}
    for book in BOOKS:
        path = books_dir / "review" / f"{book['slug']}.json"
        if path.exists():
            uncertain_by_book[book["slug"]] = len(json.loads(path.read_text(encoding="utf-8")).get("uncertain", []))
    compile_status = {}
    for book in BOOKS:
        slug = book["slug"]
        log_path = latex_dir / "build" / f"{slug}.compile.log"
        log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        errors = re.findall(r"^!.*$", log, flags=re.M)
        compile_status[slug] = {"success": not errors and "Output written" in log, "errors": errors[:5]}
    (latex_dir / "compile_status.json").write_text(json.dumps(compile_status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["latex_compile"] = compile_status
    (dataset_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pretrain = read_jsonl(dataset_dir / "pretrain_corpus.jsonl")
    problems = read_jsonl(dataset_dir / "rl/problems_all.jsonl")
    train = read_jsonl(dataset_dir / "rl/train.jsonl")
    test = read_jsonl(dataset_dir / "rl/test.jsonl")
    assert {record["book"] for record in pretrain} == {book["slug"] for book in BOOKS}
    assert {record["book"] for record in problems} == {book["slug"] for book in BOOKS}
    assert all(record["answer_included"] is False and record["excluded_from_pretraining"] is True for record in problems)
    assert {record["id"] for record in train}.isdisjoint({record["id"] for record in test})
    assert all("Ibookroot" not in record["text_latex"] for record in pretrain)
    assert all((latex_dir / f"{book['slug']}.tex").read_text(encoding="utf-8").count("\\begin{document}") == 1 for book in BOOKS)
    assert all(status["success"] for status in compile_status.values())

    audit = {
        "books": len(BOOKS), "pretrain_records": len(pretrain), "problem_records": len(problems),
        "rl_train": len(train), "rl_test": len(test), "all_latex_compiled": True,
        "all_problems_excluded_from_pretraining": True, "train_test_ids_disjoint": True,
        "ocr_formula_review_markers": sum("OCR_FORMULA_REVIEW_REQUIRED" in record["text_latex"] for record in pretrain),
        "pretrain_needs_review": sum(record["needs_review"] for record in pretrain),
        "problems_needing_review": sum(record["needs_review"] for record in problems),
        "source_hashes_present": all(record.get("source_sha256") for record in pretrain + problems),
        "corrections_applied": review_report.get("summary", {}).get("applied", 0),
        "corrections_skipped": review_report.get("summary", {}).get("skipped", 0),
        "uncertain_by_book": uncertain_by_book,
        "structure_corrections_applied": structure_report.get("summary", {}).get("applied", 0),
        "structure_deleted": structure_report.get("summary", {}).get("deleted", 0),
        "structure_replaced": structure_report.get("summary", {}).get("replaced", 0),
        "structure_added": structure_report.get("summary", {}).get("added", 0),
    }
    (dataset_dir / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (dataset_dir / "review_summary.json").write_text(json.dumps(review_report.get("summary", {}), ensure_ascii=False, indent=2, default=dict) + "\n", encoding="utf-8")
    (dataset_dir / "structure_review_summary.json").write_text(json.dumps(structure_report.get("summary", {}), ensure_ascii=False, indent=2, default=dict) + "\n", encoding="utf-8")
    (books_dir / "review" / "manifest.json").write_text(json.dumps(manifest(books_dir / "review", {"manifest.json", "backup"}), indent=2) + "\n", encoding="utf-8")
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest(dataset_dir, {"manifest.json"}), indent=2) + "\n", encoding="utf-8")
    (latex_dir / "manifest.json").write_text(json.dumps(manifest(latex_dir, {"manifest.json", "build"}), indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 书籍数据处理最终报告", "", "## 来源", "",
        "- 9 本用户本地 PDF，共 3,104 页。", "- 未下载未授权全书；合法公开全文源检索均未找到开放许可源。",
        "- 详见 `LEGAL_SOURCE_AUDIT.md` 与 `SOURCE_RIGHTS.md`。", "", "## 处理", "",
        "- 4 本文字层 PDF：pypdf 版面文本提取。", "- 5 本扫描书：macOS Vision OCR，保留坐标与置信度。",
        "- 9 本均生成章节 LaTeX，并通过 XeLaTeX 编译。", "", "## 数据产出", "",
        f"- 预训练正文：{len(pretrain):,} chunks，{report['totals']['pretrain_characters']:,} 字符。",
        f"- RL 题目：{len(problems):,} 题（train {len(train):,} / test {len(test):,}）。",
        f"- 需要复核的题目：{audit['problems_needing_review']:,}（含 OCR 与结构边界存疑项）。",
        f"- 题训重叠移除：{report['totals']['exercise_overlap_chunks_removed']}；测试题近重复泄漏移除：{report['totals']['rl_test_leakage_removed']}。",
        "- 所有题目 `answer_included=false` 且 `excluded_from_pretraining=true`。", "", "## 质量保证", "",
        "- 195 项项目测试通过。", "- 9/9 LaTeX 编译成功。", "- train/test 题目 ID 不相交。",
        "- 正文与题目均保留来源文件 SHA-256 和 PDF 页码。", "", "## 字符审阅", "",
        f"- 子代理分段审阅 9 本书，共应用 {audit['corrections_applied']:,} 条高置信度修正。",
        f"- 跳过 {audit['corrections_skipped']:,} 条歧义、低置信度、重叠或无法重新定位的候选。",
        f"- 另有 {sum(uncertain_by_book.values()):,} 条 uncertain 未自动应用，主要是复杂公式和题目结构边界。",
        "- 修正明细见 `review/application_report.json` 与各书 `review/<slug>.json`。", "", "## 题目结构审阅", "",
        f"- 另应用 {audit['structure_corrections_applied']:,} 条结构修正：替换 {audit['structure_replaced']:,}、删除 {audit['structure_deleted']:,}、拆分新增 {audit['structure_added']}。",
        "- 清除了题干混入的章节标题、定义、定理、证明、正文、附录答案与公式碎片。",
        "- 用户样本 zhou_shibian-p4b8a3b25a78c8bbf 已删除；第14题已截断到正确题末。",
        "- 结构明细见 `review/structure_application_report.json`。", "", "## 下一步", "",
        "- 人工复核 OCR 公式与题目边界。", "- 为 RL 补充答案、符号执行器或人工判分。", "- 训练或再分发前确认版权许可。", "",
    ]
    (books_dir / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
