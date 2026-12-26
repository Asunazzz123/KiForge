"""Recover the exercise sequence in the two local Stein editions.

The page and font of the bold label are authoritative for the boundary. Ordinary
digits on their own line may be equation numbers, limits or parts of diagrams.
The local transcription overlay is bound to the source PDF, not the OCR output.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .manifest import source_path

_FONTS = {"stein_fourier": ("CMBX10", 9.46), "stein_complex": ("CMBX9", 8.97)}
# These three labels occur in the middle of a previous candidate.
_SPLIT = {(293, "6"): ("7", "Recall that for"), (296, "16"): ("1", "∗ Here are other series"),
          (297, "2"): ("3", "Show that if p is relatively")}


def _markers(pdf, slug):
    font, size = _FONTS[slug]
    for num, page in enumerate(pdf, 1):
        for block in page.get_text("dict", flags=0)["blocks"]:
            for line in block["lines"]:
                span = line["spans"][0]
                if span["font"] == font and abs(span["size"] - size) < .05:
                    match = re.match(r"^(\d+)\.", span["text"])
                    if match:
                        yield num, match[1]


def _key(record):
    return record["source_pages"][0], record["number"]


def _group(problems, markers):
    groups = []
    last = -1
    offsets = {marker: i for i, marker in enumerate(markers)}
    if len(offsets) != len(markers):
        raise ValueError("Ambiguous exercise labels on the same page")
    for record in problems:
        key = _key(record)
        if key in offsets:
            if offsets[key] <= last:
                raise ValueError(f"Out-of-order exercise label {key}")
            groups.append([record])
            last = offsets[key]
        elif groups and 0 <= key[0] - groups[-1][-1]["source_pages"][-1] <= 1:
            groups[-1].append(record)
        else:
            raise ValueError(f"Orphan fragment at {key}")
    return groups


def _restore(slug, problems, markers, checked):
    result = []
    marker_set = set(markers)
    for group in _group(problems, markers):
        r = dict(group[0])
        key = _key(r)
        if len(group) > 1:
            r["merged_ids"] = [g["id"] for g in group]
            r["source_pages"] = sorted({p for g in group for p in g["source_pages"]})
            r["prompt_latex"] = "\n".join(g["prompt_latex"].strip() for g in group)
        if slug == "stein_fourier":
            if key == (254, "7"):
                r["prompt_latex"] = r["prompt_latex"].rstrip().removesuffix("N∑").rstrip()
            if key == (191, "8") and r["prompt_latex"].rstrip().endswith("in Section 3,"):
                r["prompt_latex"] = r["prompt_latex"].rstrip() + " Chapter 4."
            if key == (185, "23"):
                r["source_pages"] = [185, 186]
        if slug == "stein_complex" and key == (335, "6"):
            r["prompt_latex"] = r["prompt_latex"].partition("Appendix A: Asymptotics")[0].strip()
            r["source_pages"] = [335, 336]
        if slug == "stein_fourier" and key in _SPLIT:
            second, anchor = _SPLIT[key]
            if (key[0], second) in marker_set:
                head, match, _ = r["prompt_latex"].partition(anchor)
                if match:
                    r["prompt_latex"] = head.rstrip()
                    suffix = hashlib.sha256(f"{slug}/{key[0]}/{second}".encode()).hexdigest()[:16]
                    child = dict(r, number=second, id=f"{slug}-p{suffix}", derived_from=r["id"])
                    result.append(r)
                    r = child
        result.append(r)

    for r in result:
        correction = checked.get(_key(r))
        if correction:
            r.update(prompt_latex=correction["prompt_latex"], source_pages=correction["source_pages"],
                     source_verified=True, context_pages=correction.get("context_pages", []),
                     review_reasons=correction.get("review_reasons", []))
        elif "merged_ids" in r or "derived_from" in r:
            r["review_reasons"] = [*r.get("review_reasons", []), "check_joined_formula"]
    if len(problems) >= len(markers) and [_key(r) for r in result] != markers:
        raise ValueError(f"{slug}: reconstructed labels do not match the PDF sequence")
    return result


def repair(book: dict, problems: list[dict]) -> list[dict]:
    slug = book["slug"]
    if slug not in _FONTS or not problems:
        return problems
    import fitz

    path = source_path(book)
    data = json.loads(Path(__file__).with_name("stein_checked.json").read_text(encoding="utf-8"))[slug]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != data["source_sha256"]:
            raise ValueError(f"{slug}: the checked edition does not match this PDF")
    with fitz.open(path) as pdf:
        labels = list(_markers(pdf, slug))
    checked = {_key(r): r for r in data["problems"]}
    if set(checked) - set(labels) or len(checked) != len(data["problems"]):
        raise ValueError(f"{slug}: invalid or duplicate transcription anchor")
    return _restore(slug, problems, labels, checked)
