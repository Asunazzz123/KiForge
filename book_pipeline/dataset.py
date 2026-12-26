from __future__ import annotations

import argparse
import array
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from pretrain_pipeline.packing import TokenizerAdapter
from .manifest import BOOKS
from .structure import parse_book

_TOKEN_RE = re.compile(r"\w+|[^\s\w]", re.UNICODE)
_ACTION_RE = re.compile(r"\b(?:prove|show|compute|calculate|determine|find|evaluate|discuss|describe|explain|what|why|how|is|are|does|do|construct|give|let|suppose)\b|证明|计算|求解|求|讨论|说明|判断|构造|是否|为何|如何", re.I)


def _is_problem_prompt(prompt: str) -> bool:
    if re.match(r"^\s*(?:试[问作证用]|[作造]一个|做出)", prompt):
        return True
    if re.match(r"^\s*[十+=＝]", prompt) and re.search(r"(?m)^\s*(?:定义|定理|引理)\s*\d", prompt):
        return False
    words = re.findall(r"[A-Za-z\u4e00-\u9fff]{2,}", prompt)
    return len(words) >= 8 or bool(_ACTION_RE.search(prompt))


def ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    tokens = _TOKEN_RE.findall(text.casefold())
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def chunk_blocks(blocks, max_chars: int = 4000, overlap: int = 200) -> list[dict]:
    chunks = []
    current = []
    current_chars = 0
    chapter = ""
    section = ""
    pages: list[int] = []

    def flush() -> None:
        nonlocal current, current_chars, pages
        if not current:
            return
        text = "\n\n".join(current).strip()
        if len(text) >= 80:
            digest = hashlib.sha256(text.encode()).hexdigest()[:16]
            chunks.append({"id": digest, "chapter": chapter, "section": section, "source_pages": sorted(set(pages)), "text_latex": text})
        current = []
        current_chars = 0
        pages = []

    for block in blocks:
        if block.kind == "chapter":
            flush()
            chapter = block.text
            section = ""
            continue
        if block.kind == "section":
            flush()
            section = block.text
            continue
        if block.kind == "backmatter":
            flush()
            continue
        if current_chars and current_chars + len(block.text) > max_chars:
            flush()
        current.append(block.text)
        current_chars += len(block.text)
        pages.append(block.page)
    flush()
    return chunks


def pack_records(records: list[dict], output: Path, sequence_length: int = 2048) -> dict:
    tokenizer = TokenizerAdapter("bytes", add_eos=True)
    ids = array.array("H")
    for record in records:
        ids.extend(tokenizer.encode(record["text_latex"]))
    before_padding = len(ids)
    padding = (-len(ids)) % sequence_length
    ids.extend([tokenizer.eos_id] * padding)
    if sys.byteorder != "little":
        ids.byteswap()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        ids.tofile(handle)
    metadata = {"format": "flat-uint-array", "dtype": "uint16", "byte_order": "little", "tokenizer": "bytes",
                "eos_id": tokenizer.eos_id, "sequence_length": sequence_length, "sequences": len(ids) // sequence_length,
                "tokens_before_padding": before_padding, "padding_tokens": padding, "documents": len(records)}
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def build(output_dir: Path, pages_dir: Path, latex_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    pretrain = []
    problems = []
    book_reports = []
    inventory_path = pages_dir.parent / "inventory.json"
    inventory = {item["file"]: item for item in json.loads(inventory_path.read_text(encoding="utf-8"))} if inventory_path.exists() else {}
    for book in BOOKS:
        slug = book["slug"]
        structure = parse_book(book, pages_dir / f"{slug}.jsonl")
        chunks = chunk_blocks(structure.body_blocks)
        ocr = book["strategy"] == "ocr"
        source_hash = inventory.get(book["file"], {}).get("sha256")
        for chunk in chunks:
            pretrain.append({
                "id": f"{slug}-{chunk['id']}", "book": slug, "title": book["title"], "language": book["language"],
                "source_file": book["file"], "source_sha256": source_hash, "license_status": "copyrighted_user_local",
                "chapter": chunk["chapter"], "section": chunk["section"], "source_pages": chunk["source_pages"],
                "text_latex": chunk["text_latex"], "source_type": "ocr" if ocr else "pdf_text_layer",
                "needs_review": ocr, "excluded_from_pretraining": False,
            })
        book_problem_path = latex_dir / f"{slug}.problems.jsonl"
        if book_problem_path.exists():
            for line in book_problem_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                problem = json.loads(line)
                prompt = problem["prompt_latex"].strip()
                if len(prompt) < 20 or not _is_problem_prompt(prompt) or re.match(r"^(?:Chapter|第[一二三四五六七八九十0-9]+章|第[一二三四五六七八九十0-9]+讲|\d+\s+Chapter)", prompt, re.I):
                    continue
                problem["source_file"] = book["file"]
                problem["source_sha256"] = source_hash
                problem["license_status"] = "copyrighted_user_local"
                problem["needs_review"] = bool(ocr or "?" in problem["number"] or problem["section"] in structure.stats.get("mixed_exercise_sections", []) or not re.match(r"[A-Za-z\u4e00-\u9fff]", prompt))
                problem["split"] = "train" if int(hashlib.sha256(problem["id"].encode()).hexdigest()[:8], 16) % 5 < 4 else "test"
                problems.append(problem)
        book_reports.append({"book": slug, "title": book["title"], "strategy": book["strategy"], **structure.stats,
                             "pretrain_chunks": len(chunks), "problems": sum(p["book"] == slug for p in problems)})

    # Exact deduplication across books and chunks.
    seen_pretrain = set()
    deduped_pretrain = []
    for record in pretrain:
        key = hashlib.sha256(record["text_latex"].encode()).hexdigest()
        if key not in seen_pretrain:
            seen_pretrain.add(key)
            deduped_pretrain.append(record)
    pretrain_duplicates = len(pretrain) - len(deduped_pretrain)
    pretrain = deduped_pretrain

    # Keep exercise statements out of pretraining via normalized 13-gram containment.
    problem_ngrams_by_book: dict[str, list[tuple[str, set]]] = {}
    for problem in problems:
        problem_ngrams_by_book.setdefault(problem["book"], []).append((problem["id"], ngrams(problem["prompt_latex"])))
    contaminated = []
    clean_pretrain = []
    for record in pretrain:
        body_grams = ngrams(record["text_latex"])
        max_overlap = 0.0
        matched = None
        if body_grams:
            for problem_id, grams in problem_ngrams_by_book.get(record["book"], []):
                overlap = len(body_grams & grams) / len(grams) if grams else 0.0
                if overlap > max_overlap:
                    max_overlap, matched = overlap, problem_id
        if max_overlap >= 0.5:
            contaminated.append({"id": record["id"], "problem_id": matched, "overlap": max_overlap})
        else:
            clean_pretrain.append(record)
    pretrain = clean_pretrain

    # Exact problem dedup, then remove test problems highly contained in train problems.
    unique_problems = []
    seen_problems = set()
    for problem in problems:
        key = re.sub(r"\s+", " ", problem["prompt_latex"].strip().casefold())
        if key not in seen_problems:
            seen_problems.add(key)
            unique_problems.append(problem)
    problem_duplicates = len(problems) - len(unique_problems)
    problems = unique_problems
    train_grams = [ngrams(p["prompt_latex"]) for p in problems if p["split"] == "train"]
    rl_train, rl_test = [], []
    leakage_removed = 0
    for problem in problems:
        if problem["split"] == "train":
            rl_train.append(problem)
            continue
        grams = ngrams(problem["prompt_latex"])
        overlap = max((len(grams & train) / len(grams) for train in train_grams if grams), default=0.0)
        if overlap >= 0.65:
            leakage_removed += 1
        else:
            rl_test.append(problem)

    write_jsonl(output_dir / "pretrain_corpus.jsonl", pretrain)
    for name in ("LEGAL_SOURCE_AUDIT.md", "SOURCE_RIGHTS.md"):
        source = output_dir.parent / name
        if source.exists():
            (output_dir / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    write_jsonl(output_dir / "rl" / "problems_all.jsonl", problems)
    write_jsonl(output_dir / "rl" / "train.jsonl", rl_train)
    write_jsonl(output_dir / "rl" / "test.jsonl", rl_test)
    packing = pack_records(pretrain, output_dir / "pretrain.bin")
    report = {
        "books": book_reports,
        "totals": {
            "pages": sum(b["pages"] for b in book_reports),
            "pretrain_chunks": len(pretrain), "pretrain_characters": sum(len(r["text_latex"]) for r in pretrain),
            "pretrain_duplicates_removed": pretrain_duplicates, "exercise_overlap_chunks_removed": len(contaminated),
            "problems": len(problems), "rl_train": len(rl_train), "rl_test": len(rl_test),
            "problem_duplicates_removed": problem_duplicates, "rl_test_leakage_removed": leakage_removed,
            "ocr_problems_needing_review": sum(p["needs_review"] for p in problems),
        },
        "packing": packing,
        "contaminated_pretrain_examples": contaminated[:50],
        "limitations": [
            "OCR text and mathematical formulas require human review; Vision is not a math OCR model.",
            "Exercise segmentation is heuristic and may merge notes/hints or miss unnumbered problems.",
            "No answers are included; unverified_math problems need symbolic execution, manual grading, or a separate verifier before RL use.",
            "LaTeX compilation validates syntax only; OCR formulas and structural segmentation still require review.",
            "All source books are user-local copyrighted works; no open public full-text source was found.",
        ],
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 书籍预训练语料与 RL 题目集报告", "", "## 总量", "",
             f"- PDF 页数：{report['totals']['pages']}", f"- 预训练语料 chunk：{len(pretrain)}",
             f"- 预训练字符：{report['totals']['pretrain_characters']:,}", f"- 题目：{len(problems)}（train {len(rl_train)} / test {len(rl_test)}）",
             f"- 题训重叠移除：{len(contaminated)}", f"- 题目近重复泄漏移除：{leakage_removed}", "", "## 分书统计", "",
             "| 书 | 策略 | 正文 chunk | 题目 |", "|---|---|---:|---:|"]
    lines += [f"| {b['title']} | {b['strategy']} | {b['pretrain_chunks']} | {b['problems']} |" for b in book_reports]
    lines += ["", "## 重要限制", ""] + [f"- {item}" for item in report["limitations"]]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="runs/books/dataset")
    parser.add_argument("--pages-dir", default="runs/books/pages")
    parser.add_argument("--latex-dir", default="runs/books/latex")
    args = parser.parse_args()
    report = build(Path(args.output_dir), Path(args.pages_dir), Path(args.latex_dir))
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
