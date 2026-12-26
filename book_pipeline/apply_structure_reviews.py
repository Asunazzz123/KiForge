from __future__ import annotations

import json
import shutil
from pathlib import Path

from .apply_reviews import read_jsonl, write_jsonl
from .manifest import BOOKS

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    review_dir = ROOT / "runs/books/review"
    latex_dir = ROOT / "runs/books/latex"
    backup_dir = review_dir / "backup_structure"
    backup_dir.mkdir(parents=True, exist_ok=True)
    groups = sorted(review_dir.glob("structure_*.json"))
    report = {"applied": [], "skipped": [], "groups": []}
    backed_up: set[str] = set()
    for group_path in groups:
        group = json.loads(group_path.read_text(encoding="utf-8"))
        report["groups"].append({"file": group_path.name, "summary": group.get("summary", ""), "records": len(group.get("records", [])) + len(group.get("additional_records", []))})
        for item in group.get("records", []):
            problem_id = item.get("problem_id")
            action = item.get("action")
            found = False
            for book in BOOKS:
                slug = book["slug"]
                path = latex_dir / f"{slug}.problems.jsonl"
                records = read_jsonl(path)
                match = next((record for record in records if record["id"] == problem_id), None)
                if match is None:
                    continue
                found = True
                if slug not in backed_up:
                    shutil.copy2(path, backup_dir / path.name)
                    backed_up.add(slug)
                if action == "delete":
                    records = [record for record in records if record["id"] != problem_id]
                    report["applied"].append({"book": slug, "problem_id": problem_id, "action": "delete", "reason": item.get("reason", "")})
                elif action == "replace":
                    prompt = item.get("prompt_latex")
                    if not isinstance(prompt, str) or not prompt.strip():
                        report["skipped"].append({"book": slug, "problem_id": problem_id, "reason": "empty-replacement"})
                        break
                    match["prompt_latex"] = prompt
                    if item.get("chapter"):
                        match["chapter"] = item["chapter"]
                    if item.get("section"):
                        match["section"] = item["section"]
                    match["needs_review"] = True
                    report["applied"].append({"book": slug, "problem_id": problem_id, "action": "replace", "reason": item.get("reason", "")})
                else:
                    report["skipped"].append({"book": slug, "problem_id": problem_id, "reason": "invalid-action"})
                write_jsonl(path, records)
                break
            if not found:
                report["skipped"].append({"problem_id": problem_id, "reason": "problem-not-found"})
        for item in group.get("additional_records", []):
            problem_id = item.get("id")
            slug = item.get("book") or next((book["slug"] for book in BOOKS if problem_id and problem_id.startswith(book["slug"] + "-")), None)
            if not slug or not problem_id or not item.get("prompt_latex"):
                report["skipped"].append({"problem_id": problem_id, "reason": "invalid-additional-record"})
                continue
            path = latex_dir / f"{slug}.problems.jsonl"
            records = read_jsonl(path)
            if any(record["id"] == problem_id for record in records):
                report["skipped"].append({"problem_id": problem_id, "reason": "additional-id-exists"})
                continue
            if slug not in backed_up:
                shutil.copy2(path, backup_dir / path.name)
                backed_up.add(slug)
            template = next((record for record in records if record["book"] == slug), {})
            record = {
                **template, "id": problem_id, "book": slug,
                "chapter": item.get("chapter", template.get("chapter", "")),
                "section": item.get("section", template.get("section", "")),
                "number": str(item.get("number", "")),
                "prompt_latex": item["prompt_latex"],
                "source_pages": item.get("source_pages", template.get("source_pages", [])),
                "answer_included": False, "excluded_from_pretraining": True,
                "needs_review": True, "reward_type": "unverified_math",
            }
            records.append(record)
            write_jsonl(path, records)
            report["applied"].append({"book": slug, "problem_id": problem_id, "action": "add-split-record", "reason": item.get("reason", "")})
    report["summary"] = {"applied": len(report["applied"]), "skipped": len(report["skipped"])}
    (review_dir / "structure_application_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
