from __future__ import annotations

from pathlib import Path

import pytest

from pretrain_pipeline.models import ProcessedDocument


@pytest.fixture
def config_dict(tmp_path: Path) -> dict:
    """Small, offline, permissive configuration for end-to-end tests."""
    return {
        "run": {
            "output": str(tmp_path / "run"),
            "seed": 336,
            "max_documents": 1000,
            "user_agent": "pytest-local-only/1.0",
        },
        "sources": [{"type": "local_jsonl", "path": str(tmp_path / "input.jsonl")}],
        "fetch": {
            "timeout": 1.0,
            "delay_per_host": 0.0,
            "max_redirects": 3,
            "respect_robots": True,
            "verify_tls": True,
        },
        "filter": {
            "languages": ["en", "zh"],
            "language_threshold": 0.4,
            "min_words": 5,
            "max_words": 10000,
            "min_quality_score": 0.5,
            "mask_pii": True,
            "max_line_repetition": 0.3,
        },
        "dedup": {
            "exact_documents": True,
            "exact_lines": True,
            "num_hashes": 64,
            "num_bands": 16,
            "ngram_size": 3,
            "jaccard_threshold": 0.8,
        },
        "split": {"train": 0.5, "validation": 0.25, "test": 0.25},
        "packing": {"tokenizer": "bytes", "sequence_length": 64, "dtype": "uint16", "add_eos": True},
        "evaluation": {"sample_size": 10, "holdout_files": [], "contamination_ngram": 3},
    }


@pytest.fixture
def document_factory():
    def make(doc_id: str, text: str, *, quality: float = 0.8, words: int | None = None,
             split: str = "", source: str = "fixture", url: str = "") -> ProcessedDocument:
        return ProcessedDocument(
            doc_id=doc_id,
            text=text,
            url=url,
            source=source,
            timestamp="2026-01-01T00:00:00Z",
            language="en",
            language_confidence=0.9,
            language_backend="heuristic",
            quality_score=quality,
            word_count=len(text.split()) if words is None else words,
            char_count=len(text),
            features={"word_count": float(len(text.split())), "alphabetic_ratio": 1.0,
                      "repeated_line_ratio": 0.0},
            pii_counts={},
            flags=[],
            split=split,
        )
    return make

