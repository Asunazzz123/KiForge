from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .manifest import BOOKS

_PATTERNS = {
    "replacement_char": re.compile("\ufffd"),
    "control_char": re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]"),
    "fullwidth_math_brace": re.compile(r"[｛｝]"),
    "page_header": re.compile(r"Ibookroot|CONTENTS|目录"),
    "suspicious_ocr": re.compile(r"(?:€|�|ĸ|Ŀ|ð|¤|§§|｛｝|＿＿|。。|，，)"),
    "broken_unicode_math": re.compile(r"[∈∉⊆⊂⊃∩∪]"),
}


def main() -> int:
    output = Path("runs/books/review/heuristic_scan.json")
    result = {}
    for book in BOOKS:
        slug = book["slug"]
        pages = [json.loads(line) for line in Path(f"runs/books/pages/{slug}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        problems_path = Path(f"runs/books/latex/{slug}.problems.jsonl")
        problems = [json.loads(line) for line in problems_path.read_text(encoding="utf-8").splitlines() if line.strip()] if problems_path.exists() else []
        counts = Counter()
        samples = []
        for page in pages:
            text = page["text"]
            for name, pattern in _PATTERNS.items():
                matches = pattern.findall(text)
                if matches:
                    counts[name] += len(matches)
                    if len(samples) < 30:
                        samples.append({"page": page["pdf_page"], "type": name, "excerpt": text[:300]})
        for problem in problems:
            prompt = problem["prompt_latex"]
            if re.match(r"^(?:Chapter|第[一二三四五六七八九十0-9]+章|\d+\s+Chapter)", prompt):
                counts["problem_heading_fragment"] += 1
            if len(prompt.strip()) < 30:
                counts["problem_short"] += 1
            if "Ibookroot" in prompt or "CONTENTS" in prompt:
                counts["problem_page_header"] += 1
        result[slug] = {"counts": dict(counts), "samples": samples, "problems": len(problems)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({slug: data["counts"] for slug, data in result.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
