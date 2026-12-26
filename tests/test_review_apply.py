from __future__ import annotations

from book_pipeline.apply_reviews import replace_once, validate_review


def test_validate_review_accepts_unique_high_confidence_and_rejects_ambiguous():
    review = {"corrections": [
        {"target": "page_text", "page": 1, "original": "teh", "replacement": "the", "confidence": 0.95, "category": "ocr_character"},
        {"target": "page_text", "page": 1, "original": "x", "replacement": "y", "confidence": 0.95, "category": "ocr_character"},
        {"target": "problem", "problem_id": "p1", "original": "porve", "replacement": "prove", "confidence": 0.9, "category": "ocr_character"},
        {"target": "problem", "problem_id": "p1", "original": "missing", "replacement": "found", "confidence": 0.99, "category": "ocr_character"},
    ]}
    accepted, rejected = validate_review(review, {1: "teh x x"}, {"p1": {"prompt_latex": "porve this"}})
    assert len(accepted) == 2
    assert len(rejected) == 2
    assert {item["reason"] for item in rejected} == {"ambiguous-or-missing:2", "problem-or-original-not-found"}


def test_replace_once_supports_explicit_occurrence():
    assert replace_once("x x x", "x", "y", 1) == "x y x"
