from __future__ import annotations

import difflib
import json
from collections import Counter
from pathlib import Path

from .apply_reviews import read_jsonl, replace_once, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    review_dir = ROOT / "runs/books/review"
    latex_dir = ROOT / "runs/books/latex"
    report_path = review_dir / "application_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    remaining = []
    recovered = []
    used_by_book: dict[str, set[str]] = {}
    updated_by_book: dict[str, list[dict]] = {}
    for item in report["skipped"]:
        if item.get("target") != "problem" or not item.get("reason", "").startswith(("no-new-problem-match", "new-problem-mismatch")):
            remaining.append(item)
            continue
        slug = item["book"]
        old_path = review_dir / "backup" / f"{slug}.problems.jsonl"
        new_path = latex_dir / f"{slug}.problems.jsonl"
        old_problems = {p["id"]: p for p in read_jsonl(old_path)}
        new_problems = updated_by_book.setdefault(slug, read_jsonl(new_path))
        old = old_problems[item["problem_id"]]
        used = used_by_book.setdefault(slug, set())
        candidates = []
        for new in new_problems:
            if new["id"] in used:
                continue
            similarity = difflib.SequenceMatcher(None, old["prompt_latex"], new["prompt_latex"]).ratio()
            candidates.append((similarity, new))
        if not candidates:
            remaining.append(item)
            continue
        similarity, new = max(candidates, key=lambda pair: pair[0])
        original, replacement = item["original"], item["replacement"]
        if replacement and replacement in new["prompt_latex"] and similarity >= 0.5:
            used.add(new["id"])
            recovered.append({**item, "new_problem_id": new["id"], "recovery": "already-applied-via-page", "similarity": similarity})
            continue
        if original in new["prompt_latex"] and new["prompt_latex"].count(original) == 1:
            new["prompt_latex"] = replace_once(new["prompt_latex"], original, replacement)
            used.add(new["id"])
            recovered.append({**item, "new_problem_id": new["id"], "recovery": "applied", "similarity": similarity})
            continue
        if replacement == "" and original not in new["prompt_latex"] and similarity >= 0.75:
            used.add(new["id"])
            recovered.append({**item, "new_problem_id": new["id"], "recovery": "already-deleted-via-page", "similarity": similarity})
            continue
        remaining.append(item)
    for slug, records in updated_by_book.items():
        write_jsonl(latex_dir / f"{slug}.problems.jsonl", records)
    report["skipped"] = remaining
    report["recovered_problem_corrections"] = recovered
    report["applied"].extend(recovered)
    report["summary"]["recovered"] = len(recovered)
    report["summary"]["applied"] = len(report["applied"])
    report["summary"]["skipped"] = len(report["skipped"])
    report["summary"]["recovery_types"] = Counter(item["recovery"] for item in recovered)
    report["summary"]["by_category"] = Counter(item.get("category", "unknown") for item in report["applied"])
    report["summary"]["by_book"] = Counter(item["book"] for item in report["applied"])
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=dict) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2, default=dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
