from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RawDocument:
    """Source-neutral document produced by local, URL, WARC or WET ingestion."""

    doc_id: str
    text: str = ""
    html: str = ""
    url: str = ""
    source: str = "unknown"
    timestamp: str = ""
    language_hint: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProcessedDocument:
    doc_id: str
    text: str
    url: str
    source: str
    timestamp: str
    language: str
    language_confidence: float
    language_backend: str
    quality_score: float
    word_count: int
    char_count: int
    features: dict[str, float]
    pii_counts: dict[str, int]
    flags: list[str]
    split: str = ""
    quality_backend: str = "heuristic"

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.doc_id,
            "text": self.text,
            "url": self.url,
            "source": self.source,
            "timestamp": self.timestamp,
            "language": self.language,
            "language_confidence": self.language_confidence,
            "language_backend": self.language_backend,
            "quality_score": self.quality_score,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "features": self.features,
            "pii_counts": self.pii_counts,
            "flags": self.flags,
            "split": self.split,
            "quality_backend": self.quality_backend,
        }
