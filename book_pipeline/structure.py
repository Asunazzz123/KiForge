from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .manifest import BOOKS

_CN_NUM = r"[一二三四五六七八九十百零〇0-9]+"
_CHAPTER_RE = re.compile(rf"^(?:chapter|chap\.?)\s*([0-9IVXLC]+)[\s:：.\-]*(.*)$", re.I)
_CHAPTER_ZH_RE = re.compile(rf"^(?:\d+\s*)?第\s*{_CN_NUM}\s*[章篇](?:\s*([^，,：:].*))?$")
_LECTURE_ZH_RE = re.compile(rf"^(?:\d+\s*)?第\s*{_CN_NUM}\s*讲(?:\s*([^，,：:].*))?$")
_CHAPTER_UPPER_RE = re.compile(r"^([0-9]+|[IVXLC]+)\s+([A-Z][A-Z\s,\-]{5,})$")
_CHAPTER_TITLE_RE = re.compile(r"^(\d+)\s+([A-Z][A-Za-z][A-Za-z\s,'’\-]{2,80})$")
_CHAPTER_WORDS = {"ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN", "SEVENTEEN", "EIGHTEEN", "NINETEEN", "TWENTY"}
_SECTION_RE = re.compile(r"^(?:section\s*)?(\d+\.\d+(?:\.\d+)*)\s+(.+)$")
_SECTION_ZH_RE = re.compile(rf"^第\s*{_CN_NUM}\s*节\s*(.*)$")
_SECTION_SYMBOL_RE = re.compile(r"^§\s*(\d+\.\d+(?:\.\d+)*)\s*(.*)$")
_EXERCISE_RE = re.compile(r"^(?:exercises?|problems?|习题|练习题|思考题|课后习题|练习)", re.I)
_PROBLEM_RE = re.compile(r"^\s*(?:\((\d{1,4})\)|(\d{1,4}\.\d{1,3})[\.．、)]\s+|(\d{1,4})(?:[\.．、)](?!\d)|\s))\s*(.+)$")
_SUBPART_RE = re.compile(r"^\s*\(?([a-z])\)?[\.、]\s+(.+)$", re.I)
_BACKMATTER_RE = re.compile(r"^(?:references?|bibliography|notes|附录|参考文献|索引|index)$", re.I)
_MATH_SYMBOLS = set("∈∉⊂⊃⊆⊇∪∩≤≥≠≈≡∑∏∫∂∇∞√±×÷→⇒⇔∀∃αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΦΨΩ")

_LATEX_ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def escape_latex(text: str) -> str:
    return "".join(_LATEX_ESCAPE.get(char, char) for char in text)


def latex_prose(text: str) -> str:
    """Escape prose while preserving explicitly delimited inline math."""
    pieces = re.split(r"(\$[^$]*\$|\\\[.*?\\\])", text)
    return "".join(piece if piece.startswith("$") or piece.startswith("\\[") else escape_latex(piece) for piece in pieces)


def _has_prose_words(text: str) -> bool:
    return bool(re.search(r"\b(?:the|is|are|was|were|to|of|and|for|with|from|that|this|these|conform|map|function|suppose|proof|then|where|which)\b", text, re.I))


def _safe_math_formula(candidate: str) -> bool:
    if any(ord(char) > 127 for char in candidate):
        return False
    if any(char in candidate for char in "｛｝\ufffd$"):
        return False
    if "\\(" in candidate or "\\)" in candidate or "\\[" in candidate or "\\]" in candidate or "\\begin" in candidate or "\\end" in candidate:
        return False
    if candidate.count("{") != candidate.count("}"):
        return False
    if re.search(r"(?<!\\)[_^](?:\s|$)", candidate):
        return False
    if re.search(r"(?<!\\)[&]", candidate):
        return False
    allowed = {
        "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta",
        "iota", "kappa", "lambda", "mu", "nu", "xi", "pi", "rho", "sigma", "tau", "upsilon", "phi",
        "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Phi", "Psi", "Omega",
        "frac", "dfrac", "tfrac", "sum", "prod", "int", "iint", "iiint", "oint", "partial", "nabla", "infty",
        "mathbb", "mathcal", "mathrm", "mathbf", "mathit", "operatorname", "text", "textrm", "textbf",
        "left", "right", "big", "Big", "bigl", "bigr", "Bigl", "Bigr", "quad", "qquad", "cdots", "ldots", "dots",
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "log", "ln", "exp", "lim", "max", "min",
        "sup", "inf", "det", "dim", "ker", "deg", "gcd", "Pr", "arg", "Re", "Im", "to", "mapsto", "rightarrow",
        "leftarrow", "Rightarrow", "Leftarrow", "Leftrightarrow", "leftrightarrow", "leq", "geq", "neq", "approx",
        "equiv", "sim", "simeq", "cong", "propto", "in", "notin", "subset", "supset", "subseteq", "supseteq",
        "cup", "cap", "setminus", "emptyset", "varnothing", "forall", "exists", "neg", "land", "lor", "times", "cdot",
        "pm", "mp", "ast", "star", "circ", "bullet", "prime", "ell", "hbar", "Re", "Im", "widehat", "widetilde", "bar", "vec", "dot", "ddot",
    }
    commands = re.findall(r"\\([A-Za-z]+)", candidate)
    return all(command in allowed for command in commands)


def formula_to_latex(text: str, ocr: bool) -> tuple[str, bool]:
    stripped = text.strip()
    if not stripped:
        return "", False
    explicitly_delimited = (stripped.startswith("$") and stripped.endswith("$")) or (stripped.startswith("\\[") and stripped.endswith("\\]"))
    if explicitly_delimited and not ocr:
        inner = stripped[1:-1] if stripped.startswith("$") else stripped[2:-2]
        if _safe_math_formula(inner):
            return stripped, False
    if _has_prose_words(stripped) or len(stripped.split()) > 12:
        return escape_latex(stripped), False
    candidate = stripped.replace("%", r"\%").replace("#", r"\#")
    comment = "% OCR_FORMULA_REVIEW_REQUIRED\n" if ocr else ""
    if not ocr and _safe_math_formula(candidate):
        return comment + "\\[\n\\begin{gathered}\n" + candidate + "\n\\end{gathered}\n\\]", True
    return comment + "\\begin{quote}\n\\ttfamily " + escape_latex(stripped) + "\n\\end{quote}", False


@dataclass
class Block:
    kind: str
    text: str
    page: int
    raw: str = ""


@dataclass
class Problem:
    number: str
    prompt: str
    pages: list[int]
    chapter: str
    section: str


@dataclass
class BookStructure:
    book: dict
    body_blocks: list[Block] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)
    headings: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _clean_line(line: str) -> str:
    line = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", line)
    return re.sub(r"\s+", " ", line).strip()


def _is_heading(line: str, raw: str, in_exercise: bool) -> tuple[str, str, str] | None:
    text = _clean_line(line)
    if not text or len(text) > 140 or re.search(r"\.{4,}", text):
        return None
    if re.fullmatch(r"(?:\d*\s*)(?:exercises?|problems?|习题|练习题|课后习题|练习)(?:\s*[一二三四五六七八九十百0-9]+)?(?:\s+\d+)?", text, re.I) or re.match(r"^思考题\s*\S", text):
        return "exercise", "Exercises" if re.search(r"exercise|problem", text, re.I) else "习题", text
    match = _CHAPTER_RE.match(text) or _CHAPTER_ZH_RE.match(text) or _LECTURE_ZH_RE.match(text)
    if match:
        title = match.group(match.lastindex) if match.lastindex else text
        if title and (title[0].islower() or title.startswith((")", "of ", "in ", "Chap.")) or title.endswith(("。", ".", ",", "，"))):
            return None
        return "chapter", f"Chapter {match.group(1)}" if _CHAPTER_RE.match(text) else text.split()[0], title or text
    match = _CHAPTER_UPPER_RE.match(text)
    if match:
        return "chapter", f"Chapter {match.group(1)}", match.group(2).title()
    match = _CHAPTER_TITLE_RE.match(text)
    if match and not text.endswith((".", "。")):
        return "chapter", f"Chapter {match.group(1)}", match.group(2)
    # A standalone OCR section title also ends the preceding exercise list.
    symbol = re.fullmatch(r"[§S]\s*(\d+\.\d+)\s*([^。；，=<>]{2,70})", text)
    if symbol and re.search(r"[\u4e00-\u9fff]", symbol[2]) and not re.search(r"\s\d+$", text):
        return "section", symbol[1], symbol[2]
    match = _SECTION_RE.match(text) or _SECTION_ZH_RE.match(text) or _SECTION_SYMBOL_RE.match(text)
    if match and not in_exercise:
        title = match.group(match.lastindex)
        if re.match(r"^(?:theorem|definition|proof|proposition|lemma|corollary|remark)\b", title, re.I):
            return None
        label = match.group(1) if match.lastindex and match.lastindex > 1 else text
        return "section", label, title
    centered = len(raw) - len(raw.lstrip()) >= 8
    if centered and not in_exercise and len(text) < 90 and not text.endswith((".", "。", ",", "，")) and not _PROBLEM_RE.match(text):
        if not text.isupper() or len(text.split()) <= 12:
            return "section", text, text
    return None


def _looks_like_formula(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 500:
        return False
    if stripped.startswith(("$", "\\[", "\\begin{")):
        return True
    if _has_prose_words(stripped) or len(stripped.split()) > 12:
        return False
    symbols = sum(char in _MATH_SYMBOLS or char in "_{}^\\=<>|" for char in stripped)
    letters = sum(char.isalpha() for char in stripped)
    return symbols >= 2 and symbols / max(len(stripped), 1) > 0.15 and letters < len(stripped) * 0.65


def parse_book(book: dict, pages_path: Path) -> BookStructure:
    pages = [json.loads(line) for line in pages_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Table-of-contents pages contain many chapter/exercise headings and dot
    # leaders. Skip through the last TOC page so entries never become body or
    # exercise starts.
    first_body_page = 1
    seen_toc = False
    for page_record in pages[:80]:
        lines = [_clean_line(line) for line in page_record["text"].splitlines() if _clean_line(line)]
        if not lines:
            continue
        heading_count = sum(bool(_CHAPTER_RE.match(line) or _CHAPTER_ZH_RE.match(line) or _LECTURE_ZH_RE.match(line) or _CHAPTER_UPPER_RE.match(line) or _EXERCISE_RE.match(line) or _SECTION_RE.match(line) or _SECTION_SYMBOL_RE.match(line) or _SECTION_ZH_RE.match(line)) for line in lines)
        dot_leaders = sum(bool(re.search(r"\.{4,}", line)) for line in lines)
        toc_header = any("CONTENTS" in line.upper() or "目录" in line.replace(" ", "") for line in lines[:3])
        if toc_header or dot_leaders >= 3:
            seen_toc = True
            first_body_page = page_record["pdf_page"] + 1
            continue
        if seen_toc:
            has_chapter = any(_CHAPTER_RE.match(line) or _CHAPTER_ZH_RE.match(line) or _LECTURE_ZH_RE.match(line) for line in lines)
            if heading_count >= 3:
                first_body_page = page_record["pdf_page"] + 1
                continue
            if has_chapter or heading_count < 3:
                first_body_page = page_record["pdf_page"]
                break
    result = BookStructure(book=book)
    chapter = "Front matter"
    section = ""
    in_exercise = False
    mixed_exercise = False
    mixed_sections: set[str] = set()
    current_problem: Problem | None = None
    body_started = False
    formula_count = 0
    exercise_pages: set[int] = set()
    for page_record in pages:
        page = page_record["pdf_page"]
        if page < first_body_page:
            continue
        text = page_record["text"]
        ocr = page_record["source"] == "macos_vision_ocr"
        raw_lines = text.splitlines()
        chapter_title_seen_on_page = False
        for line_index, raw_line in enumerate(raw_lines):
            line = _clean_line(raw_line)
            if line_index < 2 and re.match(r"^\d+\s+[A-Z][A-Z\s]{5,}$", line):
                continue
            if line_index < 2 and "进一步事实、习题与注记" in line:
                continue
            if "Ibookroot" in line:
                continue
            if re.match(r"^\d+\s+Chapter\s+\d+\.", line, re.I):
                if line_index < 5:
                    running_chapter = re.match(r"^\d+\s+Chapter\s+(\d+)\.\s+(.+)$", line, re.I)
                    if running_chapter:
                        chapter = f"Chapter {running_chapter.group(1)}: {running_chapter.group(2).title()}"
                        section = ""
                continue
            running_chapter = re.match(r"^\d+\s+Chapter\s+(\d+)\.\s+(.+)$", line, re.I)
            if line_index < 2 and running_chapter and len(line) < 120:
                chapter = f"Chapter {running_chapter.group(1)}: {running_chapter.group(2).title()}"
                section = ""
                continue
            if not line:
                if current_problem is not None:
                    current_problem.prompt += "\n"
                continue
            if line.upper() == "CHAPTER" and line_index + 2 < len(raw_lines):
                following = [_clean_line(value) for value in raw_lines[line_index + 1:line_index + 4] if _clean_line(value)]
                if len(following) >= 2 and following[0].upper() in _CHAPTER_WORDS and following[1].isupper():
                    heading = ("chapter", f"Chapter {following[0].title()}", following[1].title())
                else:
                    heading = None
            elif line.upper() in _CHAPTER_WORDS and line_index > 0 and _clean_line(raw_lines[line_index - 1]).upper() == "CHAPTER":
                continue
            else:
                title_match = _CHAPTER_TITLE_RE.match(line)
                if title_match and chapter_title_seen_on_page:
                    heading = ("section", title_match.group(1), title_match.group(2))
                else:
                    heading = _is_heading(raw_line, raw_line, in_exercise)
                    if heading and heading[0] == "chapter" and title_match:
                        chapter_title_seen_on_page = True
            if heading:
                kind, label, title = heading
                if kind == "chapter":
                    chapter = f"{label}: {title}".strip(": ")
                    section = ""
                    in_exercise = False
                    mixed_exercise = False
                    current_problem = None
                    body_started = True
                    result.headings.append({"level": "chapter", "label": label, "title": title, "page": page})
                    result.body_blocks.append(Block("chapter", title, page, raw_line))
                    continue
                if kind == "section":
                    if not body_started:
                        body_started = True
                        chapter = chapter if chapter != "Front matter" else "Chapter 1"
                    section = f"{label}: {title}".strip(": ")
                    in_exercise = False
                    mixed_exercise = "习题" in title and ("进一步事实" in title or "注记" in title)
                    if mixed_exercise:
                        mixed_sections.add(section)
                    current_problem = None
                    result.headings.append({"level": "section", "label": label, "title": title, "page": page})
                    result.body_blocks.append(Block("section", title, page, raw_line))
                    continue
                if kind == "exercise":
                    if not body_started:
                        continue
                    in_exercise = True
                    mixed_exercise = False
                    current_problem = None
                    exercise_pages.add(page)
                    result.headings.append({"level": "exercise", "label": label, "title": title, "page": page})
                    continue
            if _BACKMATTER_RE.match(line):
                in_exercise = False
                current_problem = None
                # Keep the heading but stop treating subsequent pages as exercises.
                result.body_blocks.append(Block("backmatter", line, page, raw_line))
                continue
            if in_exercise or mixed_exercise:
                exercise_pages.add(page)
                match = _PROBLEM_RE.match(raw_line)
                ocr_number = re.match(r"^\.{2}\s+([A-Z].*)$", raw_line)
                fuzzy_number = re.match(r"^(\d{1,3})(?=设|若|求|试|证明|假定|令|给出|判断|计算|讨论)(.+)$", raw_line)
                if match or ocr_number or fuzzy_number:
                    number = (match.group(1) or match.group(2) or match.group(3)) if match else (fuzzy_number.group(1) if fuzzy_number else "4?")
                    prompt = match.group(4) if match else (fuzzy_number.group(2) if fuzzy_number else ocr_number.group(1))
                    current_problem = Problem(number=number, prompt=prompt, pages=[page], chapter=chapter, section=section)
                    result.problems.append(current_problem)
                    continue
                if current_problem is not None:
                    current_problem.prompt += "\n" + line
                    if page not in current_problem.pages:
                        current_problem.pages.append(page)
                    continue
                if in_exercise:
                    continue
                # Mixed "further facts / exercises / notes" sections retain
                # non-numbered prose in the pretraining body.
            if not body_started:
                continue
            if _looks_like_formula(line):
                latex, converted = formula_to_latex(line, ocr)
                result.body_blocks.append(Block("formula", latex, page, raw_line))
                formula_count += int(converted)
            else:
                result.body_blocks.append(Block("paragraph", latex_prose(line), page, raw_line))
    result.stats = {
        "pages": len(pages), "skipped_front_matter_pages": first_body_page - 1, "body_blocks": len(result.body_blocks), "headings": len(result.headings),
        "problems": len(result.problems), "formula_blocks": sum(b.kind == "formula" for b in result.body_blocks),
        "formula_converted": formula_count, "exercise_pages": len(exercise_pages),
        "body_characters": sum(len(b.text) for b in result.body_blocks),
        "problem_characters": sum(len(p.prompt) for p in result.problems),
        "mixed_exercise_sections": sorted(mixed_sections),
    }
    return result


def structure_to_latex(structure: BookStructure) -> str:
    book = structure.book
    lines = [
        "% Auto-generated from user-local source; OCR/formula review is required.",
        "\\documentclass[11pt]{report}",
        "\\usepackage{fontspec}",
        "\\usepackage{xeCJK}",
        "\\usepackage{unicode-math}",
        "\\usepackage{amsmath}",
        "\\setmainfont{STIX Two Text}",
        "\\setCJKmainfont{PingFang SC}",
        "\\setmathfont{STIX Two Math}",
        "\\begin{document}",
        f"\\title{{{escape_latex(book['title'])}}}",
        f"\\author{{{escape_latex(book['authors'])}}}",
        "\\maketitle",
        "\\tableofcontents",
    ]
    for block in structure.body_blocks:
        if block.kind == "chapter":
            lines.append(f"\\chapter{{{latex_prose(block.text)}}}")
        elif block.kind == "section":
            lines.append(f"\\section{{{latex_prose(block.text)}}}")
        elif block.kind == "backmatter":
            lines.append(f"\\section*{{{latex_prose(block.text)}}}")
        elif block.kind == "formula":
            lines.append(block.text)
        else:
            lines.append(latex_prose(block.text))
    lines.append("\\end{document}")
    return "\n\n".join(lines) + "\n"


def write_structure(structure: BookStructure, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = structure.book["slug"]
    latex_path = output_dir / f"{slug}.tex"
    latex_path.write_text(structure_to_latex(structure), encoding="utf-8")
    problems = []
    for index, problem in enumerate(structure.problems, 1):
        stable = hashlib.sha256(f"{slug}:{problem.chapter}:{problem.number}:{problem.prompt}".encode()).hexdigest()[:16]
        problems.append({
            "id": f"{slug}-p{stable}", "book": slug, "chapter": problem.chapter, "section": problem.section,
            "number": problem.number, "prompt_latex": problem.prompt, "source_pages": problem.pages,
            "language": structure.book["language"], "answer_included": False,
            "excluded_from_pretraining": True, "reward_type": "unverified_math",
        })
    (output_dir / f"{slug}.problems.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in problems), encoding="utf-8")
    (output_dir / f"{slug}.structure.json").write_text(json.dumps({"stats": structure.stats, "headings": structure.headings}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"book": slug, **structure.stats, "latex_path": str(latex_path)}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pages-dir", default="runs/books/pages")
    parser.add_argument("--output-dir", default="runs/books/latex")
    parser.add_argument("--book")
    args = parser.parse_args()
    summaries = []
    for book in BOOKS:
        if args.book and book["slug"] != args.book:
            continue
        path = Path(args.pages_dir) / f"{book['slug']}.jsonl"
        if not path.exists():
            print(f"Skipping {book['slug']}: {path} not ready")
            continue
        structure = parse_book(book, path)
        summaries.append(write_structure(structure, Path(args.output_dir)))
        print(json.dumps(summaries[-1], ensure_ascii=False), flush=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "structure_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
