from __future__ import annotations

import math
import tomllib
from pathlib import Path
from typing import Any

ALLOWED_SOURCES = {"local_jsonl", "files", "urls", "warc", "wet"}


def _between(value: float, low: float, high: float, name: str) -> None:
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value!r}")


def _positive_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("rb") as handle:
        cfg = tomllib.load(handle)
    cfg.setdefault("run", {})["config_file"] = str(path.resolve())
    return validate_config(cfg, config_dir=path.resolve().parent)


def validate_config(cfg: dict[str, Any], config_dir: Path = Path(".")) -> dict[str, Any]:
    """Validate unknown keys and cross-field constraints before doing any work."""
    def check_keys(table: dict[str, Any], allowed: set[str], where: str) -> None:
        unknown = set(table) - allowed
        if unknown:
            raise ValueError(f"Unknown keys in {where}: {sorted(unknown)}")

    check_keys(cfg, {"run", "sources", "fetch", "filter", "dedup", "split", "packing", "evaluation"}, "root")
    run = cfg.setdefault("run", {})
    check_keys(run, {"output", "seed", "max_documents", "user_agent", "config_file"}, "run")
    run.setdefault("seed", 336)
    run.setdefault("max_documents", 100_000)
    run.setdefault("user_agent", "pretrain-data-pipeline/0.1 (+educational; respect robots.txt)")
    _positive_int(run["seed"], "run.seed")
    _positive_int(run["max_documents"], "run.max_documents")
    if not isinstance(run["output"], str) or not run["output"].strip():
        raise ValueError("run.output must be a non-empty string")
    if not isinstance(run["user_agent"], str) or not run["user_agent"].strip():
        raise ValueError("run.user_agent must be a non-empty string")

    sources = cfg.setdefault("sources", [])
    if not isinstance(sources, list):
        raise ValueError("sources must be an array of tables")
    for index, source in enumerate(sources):
        where = f"sources[{index}]"
        if not isinstance(source, dict):
            raise ValueError(f"{where} must be a table")
        check_keys(source, {"type", "path", "source", "pattern", "max_bytes"}, where)
        if source.get("type") not in ALLOWED_SOURCES:
            raise ValueError(f"{where}.type must be one of {sorted(ALLOWED_SOURCES)}")
        if not isinstance(source.get("path"), str) or not source["path"].strip():
            raise ValueError(f"{where}.path is required")
        if source["type"] in {"warc", "wet"} and not source.get("source"):
            raise ValueError(f"{where}.source is required for WARC/WET")
        resolved = Path(source["path"]).expanduser()
        if not resolved.is_absolute():
            resolved = config_dir / resolved
        source["path"] = str(resolved.resolve())
        if "max_bytes" in source:
            _positive_int(source["max_bytes"], f"{where}.max_bytes")

    fetch = cfg.setdefault("fetch", {})
    check_keys(fetch, {"timeout", "delay_per_host", "max_redirects", "respect_robots", "verify_tls"}, "fetch")
    fetch.setdefault("timeout", 20.0)
    fetch.setdefault("delay_per_host", 1.0)
    fetch.setdefault("max_redirects", 5)
    fetch.setdefault("respect_robots", True)
    fetch.setdefault("verify_tls", True)
    _between(fetch["timeout"], 0.1, 300, "fetch.timeout")
    _between(fetch["delay_per_host"], 0, 60, "fetch.delay_per_host")
    _positive_int(fetch["max_redirects"], "fetch.max_redirects")
    if not isinstance(fetch["respect_robots"], bool) or not isinstance(fetch["verify_tls"], bool):
        raise ValueError("fetch.respect_robots and fetch.verify_tls must be booleans")

    filtering = cfg.setdefault("filter", {})
    check_keys(filtering, {"languages", "language_threshold", "language_model", "min_words", "max_words", "min_quality_score", "quality_model", "quality_label", "harmful_models", "mask_pii", "blocked_terms_file", "max_line_repetition"}, "filter")
    filtering.setdefault("languages", ["en"])
    filtering.setdefault("language_threshold", 0.5)
    filtering.setdefault("min_words", 50)
    filtering.setdefault("max_words", 100_000)
    filtering.setdefault("min_quality_score", 0.55)
    filtering.setdefault("mask_pii", True)
    filtering.setdefault("max_line_repetition", 0.3)
    filtering.setdefault("quality_label", "__label__high_quality")
    if not isinstance(filtering["quality_label"], str) or not filtering["quality_label"]:
        raise ValueError("filter.quality_label must be a non-empty string")
    filtering.setdefault("harmful_models", [])
    if not isinstance(filtering["harmful_models"], list):
        raise ValueError("filter.harmful_models must be an array of tables")
    for index, model in enumerate(filtering["harmful_models"]):
        if not isinstance(model, dict) or set(model) - {"path", "label", "threshold"}:
            raise ValueError(f"filter.harmful_models[{index}] accepts only path, label, threshold")
        if not isinstance(model.get("path"), str) or not model["path"] or not isinstance(model.get("label"), str) or not model["label"]:
            raise ValueError(f"filter.harmful_models[{index}] requires non-empty string path and label")
        path = Path(model["path"])
        model["path"] = str((path if path.is_absolute() else config_dir / path).resolve())
        model.setdefault("threshold", 0.5)
        _between(model["threshold"], 0, 1, f"filter.harmful_models[{index}].threshold")
    if not isinstance(filtering["languages"], list) or not filtering["languages"] or not all(isinstance(x, str) and x for x in filtering["languages"]):
        raise ValueError("filter.languages must be a non-empty string array")
    if not isinstance(filtering["mask_pii"], bool):
        raise ValueError("filter.mask_pii must be a boolean")
    _between(filtering["language_threshold"], 0, 1, "filter.language_threshold")
    _between(filtering["max_line_repetition"], 0, 1, "filter.max_line_repetition")
    _between(filtering["min_quality_score"], 0, 1, "filter.min_quality_score")
    _positive_int(filtering["min_words"], "filter.min_words")
    _positive_int(filtering["max_words"], "filter.max_words")
    if filtering["min_words"] > filtering["max_words"]:
        raise ValueError("filter.min_words must not exceed max_words")
    for key in ("language_model", "quality_model"):
        if key in filtering:
            p = Path(filtering[key])
            filtering[key] = str((p if p.is_absolute() else config_dir / p).resolve())
    if "blocked_terms_file" in filtering:
        p = Path(filtering["blocked_terms_file"])
        filtering["blocked_terms_file"] = str((p if p.is_absolute() else config_dir / p).resolve())

    dedup = cfg.setdefault("dedup", {})
    check_keys(dedup, {"exact_documents", "exact_lines", "num_hashes", "num_bands", "ngram_size", "jaccard_threshold"}, "dedup")
    dedup.setdefault("exact_documents", True)
    dedup.setdefault("exact_lines", True)
    dedup.setdefault("num_hashes", 128)
    dedup.setdefault("num_bands", 16)
    dedup.setdefault("ngram_size", 5)
    dedup.setdefault("jaccard_threshold", 0.8)
    if not isinstance(dedup["exact_documents"], bool) or not isinstance(dedup["exact_lines"], bool):
        raise ValueError("dedup.exact_documents and dedup.exact_lines must be booleans")
    _positive_int(dedup["num_hashes"], "dedup.num_hashes")
    _positive_int(dedup["num_bands"], "dedup.num_bands")
    _positive_int(dedup["ngram_size"], "dedup.ngram_size")
    if dedup["num_hashes"] % dedup["num_bands"]:
        raise ValueError("dedup.num_hashes must be divisible by num_bands")
    _between(dedup["jaccard_threshold"], 0.01, 1, "dedup.jaccard_threshold")

    split = cfg.setdefault("split", {})
    check_keys(split, {"train", "validation", "test"}, "split")
    split.setdefault("train", 0.9)
    split.setdefault("validation", 0.05)
    split.setdefault("test", 0.05)
    total = sum(split.values())
    if not math.isclose(total, 1.0, abs_tol=1e-6):
        raise ValueError("split fractions must sum to 1")
    for name, value in split.items():
        _between(value, 0, 1, f"split.{name}")

    packing = cfg.setdefault("packing", {})
    check_keys(packing, {"tokenizer", "tokenizer_revision", "sequence_length", "dtype", "add_eos"}, "packing")
    packing.setdefault("tokenizer", "bytes")
    packing.setdefault("tokenizer_revision", "main")
    packing.setdefault("sequence_length", 1024)
    packing.setdefault("dtype", "uint16")
    packing.setdefault("add_eos", True)
    if not isinstance(packing["tokenizer"], str) or not packing["tokenizer"].strip():
        raise ValueError("packing.tokenizer must be 'bytes' or a Hugging Face tokenizer id")
    if not isinstance(packing["tokenizer_revision"], str) or not packing["tokenizer_revision"].strip():
        raise ValueError("packing.tokenizer_revision must be a non-empty string")
    _positive_int(packing["sequence_length"], "packing.sequence_length")
    if packing["dtype"] not in {"uint16", "uint32"}:
        raise ValueError("packing.dtype must be uint16 or uint32")
    if not isinstance(packing["add_eos"], bool):
        raise ValueError("packing.add_eos must be a boolean")

    evaluation = cfg.setdefault("evaluation", {})
    check_keys(evaluation, {"sample_size", "holdout_files", "contamination_ngram"}, "evaluation")
    evaluation.setdefault("sample_size", 20)
    evaluation.setdefault("holdout_files", [])
    evaluation.setdefault("contamination_ngram", 13)
    if not isinstance(evaluation["holdout_files"], list) or not all(isinstance(path, str) and path for path in evaluation["holdout_files"]):
        raise ValueError("evaluation.holdout_files must be an array of non-empty paths")
    _positive_int(evaluation["sample_size"], "evaluation.sample_size")
    _positive_int(evaluation["contamination_ngram"], "evaluation.contamination_ngram")
    for i, p in enumerate(evaluation["holdout_files"]):
        path = Path(p)
        evaluation["holdout_files"][i] = str((path if path.is_absolute() else config_dir / path).resolve())
    return cfg
