from __future__ import annotations

import json
import re
from pathlib import Path

from .manifest import BOOKS

_HEADING_LINE = re.compile(
    r"^(?:§\s*\d|S\$?\d+[.]\d|第[一二三四五六七八九十百0-9]+[章节讲]|Chapter\s+\d|"
    r"定义\s*\d|定理\s*\d|命题\s*\d|引理\s*\d|推论\s*\d|PROOF\b|Proof\b|"
    r"本书主要|References?\b|Bibliography\b|Appendix\b|Index\b|Exercises?\b|Problems?\b|习题|练习题)",
    re.I,
)
_CONTINUATION_START = re.compile(r"^[+\-−=＝）);；,，、]|^[\]】}]+")


def scan() -> dict:
    result = {}
    for book in BOOKS:
        slug = book["slug"]
        path = Path(f"runs/books/latex/{slug}.problems.jsonl")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        flagged = []
        for index, record in enumerate(records):
            prompt = record["prompt_latex"]
            lines = prompt.splitlines()
            cut = None
            for line_index, line in enumerate(lines[1:], 1):
                if _HEADING_LINE.match(line.strip()):
                    cut = line_index
                    break
            reasons = []
            if cut is not None:
                reasons.append("body_heading_after_prompt")
            if _CONTINUATION_START.match(prompt.lstrip()):
                reasons.append("continuation_start")
            if re.match(r"^(?:\d+\s+)?Chapter\s+\d", prompt.strip()):
                reasons.append("chapter_fragment")
            if reasons:
                flagged.append({"id": record["id"], "number": record["number"], "source_pages": record["source_pages"],
                                "reasons": reasons, "cut_line": cut, "prompt": prompt[:800]})
        result[slug] = {"problems": len(records), "flagged": len(flagged), "records": flagged}
    return result


def main() -> int:
    result = scan()
    path = Path("runs/books/review/structure_scan.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({slug: {"problems": data["problems"], "flagged": data["flagged"]} for slug, data in result.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
