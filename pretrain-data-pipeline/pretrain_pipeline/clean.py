from __future__ import annotations

import ipaddress
import math
import re
import threading
from collections import Counter
from pathlib import Path

from .extract import normalize_text

_WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_EMAIL = re.compile(r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w-])", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)")
_IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?!\w|\.\d)")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_STOPWORDS = {
    "en": set("the of and to in a is that for it as was with be by on are this from at an or have not but they you which their one all can there has more if will".split()),
    "fr": set("le la les des de du et à un une en que qui dans pour pas sur est au aux ce ces avec comme".split()),
    "de": set("der die das und in den von zu mit sich des auf für ist im dem nicht ein eine als auch es an werden aus".split()),
    "es": set("el la los las de del y en un una que por para con no se al es su como más".split()),
}

_LOCK = threading.Lock()
_LANGUAGE_MODELS: dict[str, object] = {}
_CLASSIFIERS: dict[str, object] = {}


def _load_classifier(path: str):
    if path not in _CLASSIFIERS:
        try:
            import fasttext
        except ImportError as exc:
            raise RuntimeError("fastText models require: pip install -e '.[language]'") from exc
        _CLASSIFIERS[path] = fasttext.load_model(path)
    return _CLASSIFIERS[path]


def _classifier_prediction(path: str, text: str, label: str) -> float:
    labels, scores = _load_classifier(path).predict(text.replace("\n", " ")[:100_000], k=1)
    return float(scores[0]) if labels[0] == label else 0.0


def _fasttext_model(path: str | None):
    if not path:
        return None
    if path not in _LANGUAGE_MODELS:
        with _LOCK:
            if path not in _LANGUAGE_MODELS:
                try:
                    import fasttext
                    _LANGUAGE_MODELS[path] = fasttext.load_model(path)
                except (ImportError, OSError, ValueError) as exc:
                    print(f"[language] fastText unavailable for {path} ({exc}); using documented heuristic fallback")
                    return None
    return _LANGUAGE_MODELS[path]


def identify_language(text: str, fasttext_path: str | None = None) -> tuple[str, float, str]:
    model = _fasttext_model(fasttext_path)
    if model is not None:
        labels, scores = model.predict(text.replace("\n", " ")[:100_000], k=1)
        return labels[0].removeprefix("__label__"), float(scores[0]), "fasttext"
    letters = [word.casefold() for word in _WORDS.findall(text)]
    if not letters:
        return "und", 0.0, "heuristic"
    cjk = len(_CJK.findall(text))
    han_ratio = cjk / max(len(re.sub(r"\s", "", text)), 1)
    if han_ratio > 0.15:
        return "zh", min(0.99, 0.55 + han_ratio), "heuristic"
    counts = Counter(letters)
    best_lang, best_score = "und", 0.0
    for language, stopwords in _STOPWORDS.items():
        hits = sum(counts[word] for word in stopwords)
        # Length-aware coverage avoids rewarding long pages over short ones.
        # Compare uncapped scores so common words cannot create artificial ties
        # at the cap; only the reported confidence is bounded.
        score = hits / math.sqrt(max(len(letters), 1)) * 2.0
        if score > best_score:
            best_lang, best_score = language, score
    if best_score < 0.12:
        return "und", min(0.99, best_score), "heuristic"
    return best_lang, min(0.99, best_score), "heuristic"


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}

    def replace(pattern: re.Pattern[str], marker: str, name: str, value: str) -> str:
        def sub(match: re.Match[str]) -> str:
            if name == "ip":
                try:
                    ipaddress.IPv4Address(match.group())
                except ipaddress.AddressValueError:
                    return match.group()
            counts[name] = counts.get(name, 0) + 1
            return marker
        return pattern.sub(sub, value)

    text = replace(_EMAIL, "|||EMAIL_ADDRESS|||", "email", text)
    text = replace(_PHONE, "|||PHONE_NUMBER|||", "phone", text)
    text = replace(_IPV4, "|||IP_ADDRESS|||", "ip", text)
    return text, counts


def load_blocked_terms(path: str | None) -> set[str]:
    if not path:
        return set()
    return {line.strip().casefold() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")}


def _gopher_flags(text: str, min_words: int, max_words: int, max_line_repetition: float) -> tuple[list[str], dict[str, float]]:
    # TeX commands are not prose words and can be arbitrarily long. Keep them
    # in the output, but exclude math spans from Latin word-length statistics.
    prose = re.sub(r"\$[^$]*\$", " ", text, flags=re.S)
    words = _WORDS.findall(prose)
    # Whitespace languages and unsegmented Chinese need different length units.
    # Count CJK characters as tokens; Gopher's Latin mean-word-length rule is
    # not meaningful for Chinese or mixed Chinese/technical text, so use a
    # neutral value whenever CJK characters are present.
    spaced_words = [word for word in words if not _CJK.search(word)]
    cjk_count = len(_CJK.findall(text))
    count = len(spaced_words) + cjk_count
    flags: list[str] = []
    mean_length = 3.0 if cjk_count else (sum(map(len, spaced_words)) / len(spaced_words) if len(spaced_words) >= 10 else sum(map(len, spaced_words)) / max(len(spaced_words), 1))
    features = {
        "word_count": float(count),
        "mean_word_length": mean_length,
        "alphabetic_ratio": (sum(any(char.isalpha() for char in word) for word in spaced_words) + cjk_count) / max(count, 1),
        "ellipsis_line_ratio": sum(line.rstrip().endswith(("...", "…")) for line in text.splitlines()) / max(len(text.splitlines()), 1),
    }
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line_counts = Counter(lines)
    features["repeated_line_ratio"] = sum(n - 1 for n in line_counts.values()) / max(len(lines), 1)
    if count < min_words or count > max_words:
        flags.append("word_count")
    if features["mean_word_length"] < 3 or features["mean_word_length"] > 10:
        flags.append("mean_word_length")
    if features["ellipsis_line_ratio"] > 0.3:
        flags.append("ellipsis_lines")
    if features["alphabetic_ratio"] < 0.8:
        flags.append("alphabetic_ratio")
    if features["repeated_line_ratio"] > max_line_repetition:
        flags.append("repeated_lines")
    return flags, features


def quality_score(text: str, language: str, features: dict[str, float]) -> float:
    """Transparent heuristic, not a learned model or ground truth.

    The score combines discourse markers, sentence punctuation and basic text
    sanity. Hard Gopher-like violations remain separate flags.
    """
    words = [word.casefold() for word in _WORDS.findall(text)]
    if language in _STOPWORDS and words:
        stopwords = _STOPWORDS[language]
        coverage = min(1.0, sum(word in stopwords for word in words) / max(len(words), 1) / 0.15)
    else:
        coverage = 0.5 if _CJK.search(text) else 0.0
    sentence_endings = sum(text.count(mark) for mark in ".!?。！？")
    punctuation = min(1.0, sentence_endings / max(len(text.splitlines()) / 3, 1))
    alpha = features["alphabetic_ratio"]
    repetition = 1.0 - min(1.0, features["repeated_line_ratio"])
    score = 0.35 * coverage + 0.25 * punctuation + 0.2 * alpha + 0.2 * repetition
    return round(max(0.0, min(1.0, score)), 6)


def process_text(raw_text: str, *, min_words: int, max_words: int, min_quality: float,
                 languages: list[str], language_threshold: float, mask_pii_enabled: bool,
                 blocked_terms: set[str], max_line_repetition: float,
                 fasttext_path: str | None = None, quality_model: str | None = None,
                 quality_label: str = "__label__high_quality",
                 harmful_models: list[dict] | None = None) -> tuple[str, list[str], dict]:
    text = normalize_text(raw_text)
    if not text:
        return "", ["empty"], {}
    flags, features = _gopher_flags(text, min_words, max_words, max_line_repetition)
    pii_counts: dict[str, int] = {}
    if mask_pii_enabled:
        text, pii_counts = mask_pii(text)
    # Metrics must describe the text that will actually be retained.
    flags, features = _gopher_flags(text, min_words, max_words, max_line_repetition)
    language_text = re.sub(r"\$[^$]*\$", " ", text, flags=re.S)
    language, confidence, backend = identify_language(language_text, fasttext_path)
    if language not in languages or confidence < language_threshold:
        flags.append("language")
    if blocked_terms:
        folded = text.casefold()
        if any(term in folded for term in blocked_terms):
            flags.append("blocked_term")
    quality_backend = "heuristic"
    score = quality_score(text, language, features)
    if quality_model:
        score = _classifier_prediction(quality_model, text, quality_label)
        quality_backend = "fasttext"
    if score < min_quality:
        flags.append("quality")
    for model in harmful_models or []:
        harmful_score = _classifier_prediction(model["path"], text, model["label"])
        if harmful_score >= model.get("threshold", 0.5):
            flags.append("harmful_content")
            break
    return text, sorted(set(flags)), {
        "language": language,
        "language_confidence": confidence,
        "language_backend": backend,
        "quality_score": score,
        "quality_backend": quality_backend,
        "features": features,
        "pii_counts": pii_counts,
        "word_count": int(features["word_count"]),
        "char_count": len(text),
    }
