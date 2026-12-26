from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from .manifest import BOOKS, ROOT, source_path

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_PAGE_NUMBER = re.compile(r"^(?:page\s*)?\d{1,4}$", re.I)


def _normalize_layout(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    lines = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line.strip():
            lines.append("")
        else:
            # Preserve leading indentation and internal spacing from layout extraction.
            lines.append(re.sub(r"[ \t]+", " ", line).strip() if not line.startswith(" ") else re.sub(r"[ \t]+", " ", line).rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_text_pdf(book: dict, output: Path) -> dict:
    from pypdf import PdfReader

    reader = PdfReader(source_path(book))
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with output.open("w", encoding="utf-8") as handle:
        for index, page in enumerate(reader.pages, 1):
            try:
                text = _normalize_layout(page.extract_text(extraction_mode="layout") or "")
            except Exception:
                text = _normalize_layout(page.extract_text() or "")
            record = {"book": book["slug"], "pdf_page": index, "text": text, "source": "pdf_text_layer", "confidence": None}
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"book": book["slug"], "pages": len(records), "characters": sum(len(r["text"]) for r in records), "empty_pages": sum(not r["text"] for r in records)}


def _observation_lines(observations: list[dict]) -> list[dict]:
    if not observations:
        return []
    ordered = sorted(observations, key=lambda o: (o["y"] + o["height"] / 2, o["x"]))
    groups: list[list[dict]] = []
    centers: list[float] = []
    for observation in ordered:
        center = observation["y"] + observation["height"] / 2
        if not groups or abs(center - centers[-1]) > 0.014:
            groups.append([observation])
            centers.append(center)
        else:
            groups[-1].append(observation)
            centers[-1] = sum(o["y"] + o["height"] / 2 for o in groups[-1]) / len(groups[-1])
    lines = []
    for group in groups:
        group.sort(key=lambda o: o["x"])
        pieces = []
        previous_end = None
        for observation in group:
            if previous_end is not None:
                gap = observation["x"] - previous_end
                if gap > 0.012 or (gap > 0.003 and not _CJK.search(observation["text"][:1])):
                    pieces.append(" ")
            pieces.append(observation["text"])
            previous_end = observation["x"] + observation["width"]
        lines.append({
            "text": "".join(pieces).strip(),
            "y": min(o["y"] for o in group),
            "x": min(o["x"] for o in group),
            "height": max(o["height"] for o in group),
            "confidence": statistics.mean(o["confidence"] for o in group),
        })
    return lines


def _strip_running_headers(page_lines: dict[int, list[dict]]) -> Counter:
    edge_counts: Counter[str] = Counter()
    for lines in page_lines.values():
        for line in lines:
            if line["y"] < 0.075 or line["y"] > 0.925:
                text = re.sub(r"\s+", " ", line["text"]).strip()
                if text:
                    edge_counts[text] += 1
    threshold = max(3, int(len(page_lines) * 0.15))
    repeated = {text for text, count in edge_counts.items() if count >= threshold}
    cleaned: dict[int, list[dict]] = {}
    for page, lines in page_lines.items():
        kept = []
        for line in lines:
            text = re.sub(r"\s+", " ", line["text"]).strip()
            if text in repeated or _PAGE_NUMBER.match(text):
                continue
            if line["y"] < 0.06 and len(text) < 120:
                continue
            kept.append(line)
        cleaned[page] = kept
    return Counter({"removed_running_lines": sum(edge_counts[t] for t in repeated)})


def convert_ocr(book: dict, ocr_path: Path, output: Path) -> dict:
    page_lines: dict[int, list[dict]] = {}
    confidences = []
    with ocr_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            lines = _observation_lines(record["observations"])
            page_lines[record["page"]] = lines
            confidences.extend(o["confidence"] for o in record["observations"])
    header_stats = _strip_running_headers(page_lines)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with output.open("w", encoding="utf-8") as handle:
        for page in sorted(page_lines):
            text = "\n".join(line["text"] for line in page_lines[page] if line["text"]).strip()
            record = {"book": book["slug"], "pdf_page": page, "text": text, "source": "macos_vision_ocr",
                      "confidence": round(statistics.mean([line["confidence"] for line in page_lines[page]]), 4) if page_lines[page] else 0.0}
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"book": book["slug"], "pages": len(records), "characters": sum(len(r["text"]) for r in records),
            "empty_pages": sum(not r["text"] for r in records), "mean_confidence": round(statistics.mean(confidences), 4) if confidences else 0.0,
            "running_header_stats": dict(header_stats)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--book")
    parser.add_argument("--ocr-dir", default="runs/books/ocr")
    parser.add_argument("--output-dir", default="runs/books/pages")
    args = parser.parse_args()
    selected = [b for b in BOOKS if not args.book or b["slug"] == args.book]
    summary = []
    for book in selected:
        output = Path(args.output_dir) / f"{book['slug']}.jsonl"
        if book["strategy"] == "text":
            summary.append(extract_text_pdf(book, output))
        else:
            summary.append(convert_ocr(book, Path(args.ocr_dir) / f"{book['slug']}.jsonl", output))
        print(json.dumps(summary[-1], ensure_ascii=False), flush=True)
    (Path(args.output_dir) / "extraction_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
