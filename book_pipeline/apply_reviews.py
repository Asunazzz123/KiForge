from __future__ import annotations

import argparse
import difflib
import json
import shutil
from collections import Counter
from pathlib import Path

from .manifest import BOOKS
from .structure import parse_book, write_structure

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records), encoding="utf-8")


def validate_review(review: dict, pages: dict[int, str], problems: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    accepted, rejected = [], []
    for correction in review.get("corrections", []):
        original = correction.get("original", "")
        replacement = correction.get("replacement", "")
        confidence = correction.get("confidence", 0)
        target = correction.get("target")
        if not original or original == replacement or confidence < 0.9:
            rejected.append({**correction, "reason": "empty/no-op/low-confidence"})
            continue
        if target == "page_text":
            page = correction.get("page")
            if page not in pages:
                rejected.append({**correction, "reason": "page-not-found"})
                continue
            count = pages[page].count(original)
            occurrence = correction.get("occurrence")
            if count != 1 and occurrence is None:
                rejected.append({**correction, "reason": f"ambiguous-or-missing:{count}"})
                continue
            if occurrence is not None and not 0 <= occurrence < count:
                rejected.append({**correction, "reason": "bad-occurrence"})
                continue
            accepted.append(correction)
        elif target == "problem":
            problem = problems.get(correction.get("problem_id"))
            if problem is None or original not in problem["prompt_latex"]:
                rejected.append({**correction, "reason": "problem-or-original-not-found"})
                continue
            if problem["prompt_latex"].count(original) != 1:
                rejected.append({**correction, "reason": "ambiguous-problem-original"})
                continue
            accepted.append(correction)
        else:
            rejected.append({**correction, "reason": "invalid-target"})
    return accepted, rejected


def filter_overlaps(accepted: list[dict], pages: dict[int, str], problems: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    kept, skipped = [], []
    page_spans: dict[int, list[tuple[int, int]]] = {}
    problem_spans: dict[str, list[tuple[int, int]]] = {}
    ordered = sorted(accepted, key=lambda item: (-item["confidence"], -len(item["original"])))
    for correction in ordered:
        if correction["target"] == "page_text":
            text = pages[correction["page"]]
            occurrence = correction.get("occurrence")
            start = -1
            for _ in range((occurrence or 0) + 1):
                start = text.find(correction["original"], start + 1)
            end = start + len(correction["original"])
            spans = page_spans.setdefault(correction["page"], [])
            if any(max(start, left) < min(end, right) for left, right in spans):
                skipped.append({**correction, "reason": "overlapping-correction"})
                continue
            spans.append((start, end))
        else:
            text = problems[correction["problem_id"]]["prompt_latex"]
            start = text.find(correction["original"])
            end = start + len(correction["original"])
            spans = problem_spans.setdefault(correction["problem_id"], [])
            if any(max(start, left) < min(end, right) for left, right in spans):
                skipped.append({**correction, "reason": "overlapping-correction"})
                continue
            spans.append((start, end))
        kept.append(correction)
    return kept, skipped


def replace_once(text: str, original: str, replacement: str, occurrence: int | None = None) -> str:
    if occurrence is None:
        return text.replace(original, replacement, 1)
    position = -1
    for _ in range(occurrence + 1):
        position = text.index(original, position + 1)
    return text[:position] + replacement + text[position + len(original):]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-dir", default="runs/books/review")
    parser.add_argument("--pages-dir", default="runs/books/pages")
    parser.add_argument("--latex-dir", default="runs/books/latex")
    args = parser.parse_args()
    review_dir, pages_dir, latex_dir = Path(args.review_dir), Path(args.pages_dir), Path(args.latex_dir)
    backup_dir = review_dir / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    report = {"applied": [], "skipped": [], "books": {}}
    old_problems_by_book: dict[str, dict[str, dict]] = {}

    for book in BOOKS:
        slug = book["slug"]
        review_path = review_dir / f"{slug}.json"
        if not review_path.exists():
            report["books"][slug] = {"status": "no-review"}
            continue
        review = json.loads(review_path.read_text(encoding="utf-8"))
        pages_path = pages_dir / f"{slug}.jsonl"
        problems_path = latex_dir / f"{slug}.problems.jsonl"
        page_records = read_jsonl(pages_path)
        problem_records = read_jsonl(problems_path) if problems_path.exists() else []
        pages = {record["pdf_page"]: record["text"] for record in page_records}
        problems = {record["id"]: record for record in problem_records}
        old_problems_by_book[slug] = problems
        accepted, rejected = validate_review(review, pages, problems)
        accepted, overlapping = filter_overlaps(accepted, pages, problems)
        rejected.extend(overlapping)
        report["skipped"].extend({"book": slug, **item} for item in rejected)
        page_corrections = [item for item in accepted if item["target"] == "page_text"]
        problem_corrections = [item for item in accepted if item["target"] == "problem"]
        shutil.copy2(pages_path, backup_dir / pages_path.name)
        if problem_records:
            shutil.copy2(problems_path, backup_dir / problems_path.name)
        for correction in page_corrections:
            page = correction["page"]
            pages[page] = replace_once(pages[page], correction["original"], correction["replacement"], correction.get("occurrence"))
        for record in page_records:
            record["text"] = pages[record["pdf_page"]]
        write_jsonl(pages_path, page_records)
        # Re-parse structure so LaTeX and body chunks reflect corrected page text.
        structure = parse_book(book, pages_path)
        write_structure(structure, latex_dir)
        new_problems = {record["id"]: record for record in read_jsonl(problems_path)}
        applied_problem_ids = set()
        for correction in problem_corrections:
            old = problems[correction["problem_id"]]
            candidates = []
            for new_id, new in new_problems.items():
                if new_id in applied_problem_ids or new["number"] != old["number"]:
                    continue
                if not set(new["source_pages"]).intersection(old["source_pages"]):
                    continue
                similarity = difflib.SequenceMatcher(None, old["prompt_latex"], new["prompt_latex"]).ratio()
                candidates.append((similarity, new_id, new))
            if not candidates:
                report["skipped"].append({"book": slug, **correction, "reason": "no-new-problem-match"})
                continue
            similarity, new_id, new = max(candidates, key=lambda item: item[0])
            if similarity < 0.35 or correction["original"] not in new["prompt_latex"]:
                report["skipped"].append({"book": slug, **correction, "reason": f"new-problem-mismatch:{similarity:.3f}"})
                continue
            new["prompt_latex"] = replace_once(new["prompt_latex"], correction["original"], correction["replacement"])
            applied_problem_ids.add(new_id)
            report["applied"].append({"book": slug, "target": "problem", "problem_id": new_id, **{k: v for k, v in correction.items() if k != "problem_id"}})
        write_jsonl(problems_path, list(new_problems.values()))
        report["applied"].extend({"book": slug, **item} for item in page_corrections)
        report["books"][slug] = {"status": "reviewed", "page_corrections": len(page_corrections), "problem_corrections": len(applied_problem_ids), "skipped": len(rejected)}

    report["summary"] = {
        "applied": len(report["applied"]), "skipped": len(report["skipped"]),
        "by_category": Counter(item.get("category", "unknown") for item in report["applied"]),
        "by_book": {slug: data.get("page_corrections", 0) + data.get("problem_corrections", 0) for slug, data in report["books"].items()},
    }
    (review_dir / "application_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=dict) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2, default=dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
