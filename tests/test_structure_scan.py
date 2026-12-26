from __future__ import annotations

from book_pipeline.structure_scan import _CONTINUATION_START, _HEADING_LINE


def test_heading_detection_separates_body_from_problem():
    assert _HEADING_LINE.match("§1.4 R^n 中点与点之间的距离")
    assert _HEADING_LINE.match("Chapter 2. Next")
    assert _HEADING_LINE.match("定义 1.16 设 x")
    assert not _HEADING_LINE.match("Prove Theorem 1.16 for the following function.")


def test_continuation_start_detects_formula_fragments():
    assert _CONTINUATION_START.match("+ y =")
    assert _CONTINUATION_START.match("） continuation")
    assert not _CONTINUATION_START.match("设 x 是实数")
