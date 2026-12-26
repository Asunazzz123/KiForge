from __future__ import annotations

import json

from book_pipeline.pdf_sources import _observation_lines
from book_pipeline.structure import Block, _is_heading, escape_latex, formula_to_latex, parse_book
from book_pipeline.dataset import chunk_blocks


def test_ocr_observations_are_grouped_in_reading_order():
    observations = [
        {"text": "world", "confidence": 0.8, "x": 0.6, "y": 0.2, "width": 0.2, "height": 0.02},
        {"text": "Hello", "confidence": 0.9, "x": 0.1, "y": 0.2, "width": 0.2, "height": 0.02},
        {"text": "next", "confidence": 0.7, "x": 0.1, "y": 0.3, "width": 0.2, "height": 0.02},
    ]
    assert [line["text"] for line in _observation_lines(observations)] == ["Hello world", "next"]


def test_heading_patterns_cover_english_and_chinese_books():
    assert _is_heading("Chapter 1. The Complex Plane", "", False)[0] == "chapter"
    assert _is_heading("第一章 集合与点集", "", False)[0] == "chapter"
    assert _is_heading("第一讲 变分学与变分问题", "", False)[0] == "chapter"
    assert _is_heading("4Exercises", "", False)[0] == "exercise"
    assert _is_heading("习题一", "", False)[0] == "exercise"
    assert _is_heading("思考题 试证明下列命题", "", False)[0] == "exercise"
    assert _is_heading("This is a ordinary sentence.", "", False) is None


def test_latex_escape_preserves_unicode_but_escapes_specials():
    assert escape_latex("a_b & 50% {x}") == r"a\_b \& 50\% \{x\}"
    assert escape_latex("实数与函数") == "实数与函数"


def test_parse_book_separates_toc_body_and_exercises(tmp_path):
    pages = [
        {"pdf_page": 1, "text": "目录\nChapter 1. Title 1\nExercises 2", "source": "pdf_text_layer"},
        {"pdf_page": 2, "text": "Chapter 1. Title\nThis is body text with enough content to be retained.", "source": "pdf_text_layer"},
        {"pdf_page": 3, "text": "Exercises\n1. Prove the first statement.\n2. Compute the second value.", "source": "pdf_text_layer"},
        {"pdf_page": 4, "text": "Chapter 2. Next\nNew body text.", "source": "pdf_text_layer"},
    ]
    path = tmp_path / "pages.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in pages), encoding="utf-8")
    book = {"slug": "fixture", "title": "Fixture", "authors": "Tester", "language": "en", "strategy": "text"}
    structure = parse_book(book, path)
    assert structure.stats["skipped_front_matter_pages"] == 1
    assert len(structure.problems) == 2
    assert structure.problems[0].number == "1"
    assert all("Exercises" not in block.text for block in structure.body_blocks)


def test_formula_fallback_escapes_unknown_ocr_commands():
    latex, converted = formula_to_latex(r"B®= X\B", ocr=True)
    assert converted is False
    assert r"\textbackslash{}" in latex
    assert "\\begin{quote}" in latex


def test_chunk_blocks_keeps_pages_and_latex():
    blocks = [Block("chapter", "Title", 1), Block("paragraph", "x" * 200, 1), Block("formula", r"\[x^2\]", 2)]
    chunks = chunk_blocks(blocks, max_chars=500, overlap=20)
    assert len(chunks) == 1
    assert chunks[0]["source_pages"] == [1, 2]
    assert r"\[x^2\]" in chunks[0]["text_latex"]
