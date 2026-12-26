"""Resolve project-owned Markdown skills, never paths from an input record."""
from functools import lru_cache
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1] / "skills"
ROUTES = {
    "layout": ("book-layout", "problem-segmentation"),
    "reader_a": ("math-transcription",),
    "reader_b": ("math-transcription",),
    "arbiter": ("dispute-resolution",),
    "semantic": ("math-verification",),
    "text": ("math-verification",),
    "structure": ("problem-segmentation",),
    "vision": ("math-transcription",),
    "comparison": ("math-verification",),
    "judge": ("dispute-resolution",),
    "analyst": ("book-layout", "problem-segmentation"),
    "supervisor": ("dataset-audit",),
    "reviewer": ("dispute-resolution",),
}


@lru_cache(maxsize=None)
def read(name):
    if name not in {s for names in ROUTES.values() for s in names}:
        raise ValueError("Unknown project skill")
    path = ROOT / name / "SKILL.md"
    text = path.read_text(encoding="utf-8")
    parts = text.split("---\n", 2)
    if (len(parts) != 3 or parts[0] or f"name: {name}" not in parts[1].splitlines()
            or not any(line.startswith("description: ") and line[13:].strip()
                       for line in parts[1].splitlines()) or not parts[2].strip()):
        raise ValueError(f"Invalid skill: {path}")
    return parts[2].strip(), hashlib.sha256(text.encode()).hexdigest()


def instructions(stage):
    return "\n\n".join(f"[Skill {s}]\n{read(s)[0]}" for s in ROUTES[stage])


def manifest():
    return {s:read(s)[1] for s in sorted({s for names in ROUTES.values() for s in names})}


def roles():
    return {role:instructions(role) for role in ("analyst","supervisor","reviewer")}
