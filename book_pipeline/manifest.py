from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOKS = [
    {"slug": "stein_fourier", "title": "Fourier Analysis: An Introduction", "authors": "Elias M. Stein, Rami Shakarchi", "language": "en", "strategy": "text", "file": "Fourier Analysis An Introduction (Elias M. Stein, Rami Shakarchi) (Z-Library).pdf"},
    {"slug": "stein_complex", "title": "Complex Analysis", "authors": "Elias M. Stein, Rami Shakarchi", "language": "en", "strategy": "text", "file": "Complex Analysis (Elias M. Stein, Rami Shakarchi) (Z-Library).pdf"},
    {"slug": "rudin_principles_retyped", "title": "Principles of Mathematical Analysis, 3rd ed. (retyped)", "authors": "Walter Rudin", "language": "en", "strategy": "text", "file": "Principles of Mathematical Analysis Third Edition (Retyped, Edited, Updated) (Walter Rudin) (Z-Library).pdf"},
    {"slug": "rudin_real_complex", "title": "Real and Complex Analysis, 3rd ed.", "authors": "Walter Rudin", "language": "en", "strategy": "text", "file": "Real and Complex Analysis Third Edition (Walter Rudin) (Z-Library).pdf"},
    {"slug": "zhou_shibian", "title": "实变函数论（第3版）", "authors": "周民强", "language": "zh", "strategy": "ocr", "file": "实变函数论【教育部重点教材】 (周民强) (Z-Library).pdf"},
    {"slug": "cheng_shifenxi", "title": "实分析", "authors": "程民德、邓东皋、龙瑞麟", "language": "zh", "strategy": "ocr", "file": "实分析 (程民德 邓东皋 龙瑞麟) (Z-Library).pdf"},
    {"slug": "zhang_bianfen", "title": "变分学讲义", "authors": "张恭庆", "language": "zh", "strategy": "ocr", "file": "变分学讲义 (张恭庆) (Z-Library).pdf"},
    {"slug": "liao_fufenxi", "title": "复分析基础", "authors": "廖良文", "language": "zh", "strategy": "ocr", "file": "复分析基础 (廖良文) (Z-Library).pdf"},
    {"slug": "rudin_shuxuefenxi", "title": "数学分析原理（中文译本）", "authors": "Walter Rudin", "language": "zh", "strategy": "ocr", "file": "数学分析原理 (Walter Rudin) (Z-Library).pdf"},
]


def source_dir() -> Path:
    return Path(os.environ.get("BOOK_PDF_DIR", "/Users/asuna/Asuna/study&work/资料库/书籍/数学/分析")).expanduser()


def source_path(book: dict) -> Path:
    return source_dir() / book["file"]


def write_manifest(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(BOOKS, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
