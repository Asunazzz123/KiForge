from __future__ import annotations

import hashlib
import platform
import time
import urllib.parse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .clean import load_blocked_terms, process_text
from .dedup import canonical_words, cross_split_deduplicate, fuzzy_dedup, normalize_exact
from .extract import extract_html
from .fetch import ingest_sources
from .io import assert_output_separate, atomic_json, canonical_config_hash, commit_output, percentile, prepare_output, sha256_file, write_jsonl
from .models import ProcessedDocument, RawDocument
from .packing import TokenizerAdapter, pack_split


def _doc_id(document: RawDocument, index: int, seed: int) -> str:
    if document.doc_id:
        return document.doc_id
    payload = f"{seed}:{document.url}:{document.source}:{document.text or document.html}".encode()
    return hashlib.sha256(payload).hexdigest()[:20]


def _exact_documents(documents: list[ProcessedDocument]) -> tuple[list[ProcessedDocument], dict]:
    seen: dict[str, str] = {}
    kept = []
    duplicates = []
    for document in documents:
        key = hashlib.sha256(normalize_exact(document.text).encode("utf-8")).hexdigest()
        if key in seen:
            duplicates.append({"removed": document.doc_id, "kept": seen[key]})
        else:
            seen[key] = document.doc_id
            kept.append(document)
    return kept, {"duplicates_removed": len(duplicates), "examples": duplicates[:20]}


def _assign_splits(documents: list[ProcessedDocument], fractions: dict[str, float], seed: int) -> None:
    cumulative: list[tuple[str, float]] = []
    running = 0.0
    for name in ("train", "validation", "test"):
        running += fractions[name]
        cumulative.append((name, running))
    for document in documents:
        digest = hashlib.blake2b(f"{seed}:{document.doc_id}".encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "big") / (1 << 64)
        document.split = next((name for name, upper in cumulative if value < upper), "test")


def _domain(document: ProcessedDocument) -> str:
    if not document.url:
        return document.source
    return urllib.parse.urlsplit(document.url).hostname or document.source


def _distribution(documents: list[ProcessedDocument]) -> dict:
    qualities = [document.quality_score for document in documents]
    bins = Counter(min(9, int(score * 10)) for score in qualities)
    return {
        "documents": len(documents),
        "words": sum(document.word_count for document in documents),
        "characters": sum(document.char_count for document in documents),
        "quality_mean": round(sum(qualities) / len(qualities), 6) if qualities else None,
        "quality_p50": percentile(qualities, 0.5),
        "quality_p95": percentile(qualities, 0.95),
        "quality_histogram": {f"{index / 10:.1f}-{(index + 1) / 10:.1f}": bins[index] for index in range(10)},
        "sources": Counter(document.source for document in documents).most_common(),
        "languages": Counter(document.language for document in documents).most_common(),
        "domains": Counter(_domain(document) for document in documents).most_common(50),
        "language_backends": Counter(document.language_backend for document in documents).most_common(),
        "quality_backends": Counter(document.quality_backend for document in documents).most_common(),
    }


def _contamination(documents: list[ProcessedDocument], holdout_files: list[str], ngram_size: int) -> dict:
    if not holdout_files:
        return {"enabled": False, "note": "Provide evaluation.holdout_files for n-gram overlap auditing."}
    train_ngrams: set[tuple[str, ...]] = set()
    for document in documents:
        words = canonical_words(document.text)
        train_ngrams.update(tuple(words[i:i + ngram_size]) for i in range(len(words) - ngram_size + 1))
    results = []
    for path in holdout_files:
        text = Path(path).read_text(encoding="utf-8")
        words = canonical_words(text)
        grams = [tuple(words[i:i + ngram_size]) for i in range(len(words) - ngram_size + 1)]
        matches = sum(gram in train_ngrams for gram in grams)
        results.append({"path": path, "ngrams": len(grams), "matched_ngrams": matches, "containment": matches / len(grams) if grams else 0.0})
    return {"enabled": True, "ngram_size": ngram_size, "train_unique_ngrams": len(train_ngrams), "files": results,
            "note": "Exact normalized n-gram containment is a contamination proxy, not proof of memorization or a model quality metric."}


def run_pipeline(config: dict, output: Path, overwrite: bool = False) -> dict:
    started = time.monotonic()
    output = output.expanduser().absolute()
    protected_inputs = [source["path"] for source in config["sources"]]
    if config["run"].get("config_file"):
        protected_inputs.append(config["run"]["config_file"])
    protected_inputs.extend(config["evaluation"].get("holdout_files", []))
    for key in ("blocked_terms_file", "language_model", "quality_model"):
        if config["filter"].get(key):
            protected_inputs.append(config["filter"][key])
    protected_inputs.extend(model["path"] for model in config["filter"].get("harmful_models", []))
    assert_output_separate(output, protected_inputs)
    staging = prepare_output(output, overwrite)
    try:
        (staging / "data").mkdir()
        (staging / "samples").mkdir()
        raw_documents, ingest_stats = ingest_sources(config)
        funnel = {"ingested": len(raw_documents)}
        processed: list[ProcessedDocument] = []
        rejected: list[dict] = []
        flag_counts: Counter[str] = Counter()
        blocked_terms = load_blocked_terms(config["filter"].get("blocked_terms_file"))
        fasttext_path = config["filter"].get("language_model")
        extracted = [raw.text if not raw.html else extract_html(raw.html) for raw in raw_documents]
        raw_exact_stats: dict = {}
        if config["dedup"]["exact_documents"]:
            unique_indices: list[int] = []
            seen_text: dict[str, int] = {}
            duplicates: list[dict] = []
            for index, text in enumerate(extracted):
                key = hashlib.sha256(normalize_exact(text).encode("utf-8")).hexdigest()
                if key in seen_text:
                    duplicates.append({"removed": _doc_id(raw_documents[index], index, config["run"]["seed"]), "kept": _doc_id(raw_documents[seen_text[key]], seen_text[key], config["run"]["seed"])})
                else:
                    seen_text[key] = index
                    unique_indices.append(index)
            raw_documents = [raw_documents[index] for index in unique_indices]
            extracted = [extracted[index] for index in unique_indices]
            raw_exact_stats = {"duplicates_removed": len(duplicates), "examples": duplicates[:20]}
        funnel["passed_raw_exact_document_dedup"] = len(raw_documents)
        line_stats: dict = {}
        if config["dedup"]["exact_lines"]:
            line_counts: Counter[str] = Counter()
            for text in extracted:
                line_counts.update({line.strip() for line in text.splitlines() if line.strip()})
            cleaned = []
            removed_lines = 0
            for text in extracted:
                lines = []
                for line in text.splitlines():
                    if line.strip() and line_counts[line.strip()] > 1:
                        removed_lines += 1
                    else:
                        lines.append(line)
                cleaned.append("\n".join(lines).strip())
            extracted = cleaned
            line_stats = {"line_occurrences_removed": removed_lines, "documents_emptied": sum(not text for text in extracted)}
        for index, (raw, text) in enumerate(zip(raw_documents, extracted, strict=True)):
            text, flags, metadata = process_text(
                text,
                min_words=config["filter"]["min_words"], max_words=config["filter"]["max_words"],
                min_quality=config["filter"]["min_quality_score"], languages=config["filter"]["languages"],
                language_threshold=config["filter"]["language_threshold"],
                mask_pii_enabled=config["filter"]["mask_pii"], blocked_terms=blocked_terms,
                max_line_repetition=config["filter"]["max_line_repetition"], fasttext_path=fasttext_path,
                quality_model=config["filter"].get("quality_model"), quality_label=config["filter"].get("quality_label", "__label__high_quality"),
                harmful_models=config["filter"].get("harmful_models", []),
            )
            if flags:
                flag_counts.update(flags)
                if len(rejected) < max(100, config["evaluation"]["sample_size"] * 5):
                    rejected.append({"id": raw.doc_id or f"raw-{index}", "url": raw.url, "source": raw.source, "reasons": flags, "excerpt": text[:500]})
                continue
            processed.append(ProcessedDocument(
                doc_id=_doc_id(raw, index, config["run"]["seed"]), text=text, url=raw.url,
                source=raw.source, timestamp=raw.timestamp, language=metadata["language"],
                language_confidence=metadata["language_confidence"], language_backend=metadata["language_backend"],
                quality_score=metadata["quality_score"], word_count=metadata["word_count"],
                char_count=metadata["char_count"], features=metadata["features"], pii_counts=metadata["pii_counts"], flags=[],
                quality_backend=metadata["quality_backend"],
            ))
        funnel["passed_filter"] = len(processed)
        exact_kept, exact_stats = _exact_documents(processed) if config["dedup"]["exact_documents"] else (processed, {"duplicates_removed": 0, "examples": []})
        funnel["passed_exact_document_dedup"] = len(exact_kept)
        # Exact line deduplication already ran before quality filtering so that
        # retained word counts and quality scores describe the final text.
        line_kept = exact_kept
        _assign_splits(line_kept, config["split"], config["run"]["seed"])
        splits: dict[str, list[ProcessedDocument]] = {name: [] for name in ("train", "validation", "test")}
        for document in line_kept:
            splits[document.split].append(document)
        for documents in splits.values():
            documents.sort(key=lambda document: document.doc_id)
        dedup_stats = {"raw_exact_documents": raw_exact_stats, "exact_documents_after_filter": exact_stats, "exact_lines": line_stats, "splits": {}}
        common = {"num_hashes": config["dedup"]["num_hashes"], "num_bands": config["dedup"]["num_bands"],
                  "ngram_size": config["dedup"]["ngram_size"], "threshold": config["dedup"]["jaccard_threshold"],
                  "seed": config["run"]["seed"]}
        for name, documents in splits.items():
            splits[name], stats = fuzzy_dedup(documents, **common)
            dedup_stats["splits"][name] = stats
        funnel.update({f"final_{name}": len(documents) for name, documents in splits.items()})
        for name in ("validation", "test"):
            reference = splits["train"] + (splits["validation"] if name == "test" else [])
            if reference and splits[name]:
                splits[name], stats = cross_split_deduplicate(reference, splits[name], **common)
            else:
                stats = {"cross_split_comparisons": 0, "contaminated_heldout_removed": 0}
            stats["reference_documents"] = len(reference)
            dedup_stats["splits"][name].update(stats)
            funnel[f"final_{name}"] = len(splits[name])

        # Persist deterministic normalized records and human-audit samples.
        split_records: dict[str, list[dict]] = {}
        for name, documents in splits.items():
            records = [document.to_record() for document in documents]
            split_records[name] = records
            write_jsonl(staging / "data" / f"{name}.jsonl.gz", records)
            sample_size = config["evaluation"]["sample_size"]
            step = max(1, (len(records) + sample_size - 1) // sample_size) if records else 1
            indices = sorted({min(len(records) - 1, i * step) for i in range(sample_size)}) if records else []
            write_jsonl(staging / "samples" / f"{name}_sample.jsonl", [records[index] for index in indices])
        write_jsonl(staging / "samples" / "rejected.jsonl", rejected[:config["evaluation"]["sample_size"]])

        tokenizer = TokenizerAdapter(config["packing"]["tokenizer"], config["packing"]["add_eos"], config["packing"].get("tokenizer_revision", "main"))
        if tokenizer.vocab_size > (65535 if config["packing"]["dtype"] == "uint16" else 4294967295):
            raise ValueError("Tokenizer vocabulary does not fit packing.dtype; choose uint32")
        packing_stats = {}
        for name, documents in splits.items():
            packing_stats[name] = pack_split(documents, staging / "data" / f"{name}.bin", tokenizer,
                                             config["packing"]["sequence_length"], config["packing"]["dtype"])
        distributions = {name: _distribution(documents) for name, documents in splits.items()}
        distributions["rejected_flag_counts"] = flag_counts.most_common()
        contamination = _contamination(splits["train"], config["evaluation"]["holdout_files"], config["evaluation"]["contamination_ngram"])
        report = {
            "run": {"pipeline_version": __version__, "python": platform.python_version(), "seed": config["run"]["seed"],
                    "started_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": round(time.monotonic() - started, 3),
                    "config_sha256": canonical_config_hash(config), "max_documents": config["run"]["max_documents"]},
            "ingest": ingest_stats,
            "funnel": funnel,
            "filter_flags": flag_counts.most_common(),
            "dedup": dedup_stats,
            "distributions": distributions,
            "packing": packing_stats,
            "contamination": contamination,
            "limitations": [
                "In-memory single-process baseline; use external sorting/sharded storage for Internet-scale inputs.",
                "LSH candidate generation is probabilistic; report.miss_probability_at_threshold is not a guarantee of zero cross-split leakage.",
                "Default language/quality filters are transparent heuristics, not a trained factual-quality classifier; optional fastText scores still do not establish factuality.",
                "Byte tokenizer is lossless but not GPT-2; pin and document a real tokenizer for model comparisons.",
                "Data-health metrics and overlap audits do not replace held-out model perplexity and downstream evaluation.",
                "Crawling public pages does not establish copyright permission; retain license/ToS provenance.",
            ],
        }
        atomic_json(staging / "report.json", report)
        atomic_json(staging / "config.resolved.json", config)
        _write_summary(staging / "REPORT.md", report)
        manifest = {
            "run": report["run"],
            "files": {str(path.relative_to(staging)): {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
                      for path in sorted(staging.rglob("*")) if path.is_file() and path.name != "manifest.json"},
        }
        atomic_json(staging / "manifest.json", manifest)
        commit_output(staging, output, overwrite)
        return report
    except Exception:
        # Leave hidden staging artifacts for inspection instead of recursively deleting paths.
        print(f"Pipeline failed; partial artifacts retained at {staging}")
        raise


def _write_summary(path: Path, report: dict) -> None:
    funnel = report["funnel"]
    lines = ["# Pretraining data run", "", "## Funnel", "", "| Stage | Documents |", "|---|---:|"]
    lines.extend(f"| {name} | {count} |" for name, count in funnel.items())
    lines.extend(["", "## Final splits", "", "| Split | Documents | Words | Packed sequences |", "|---|---:|---:|---:|"])
    for name in ("train", "validation", "test"):
        dist = report["distributions"][name]
        lines.append(f"| {name} | {dist['documents']} | {dist['words']} | {report['packing'][name]['sequences']} |")
    lines.extend(["", "## Filter flags (non-exclusive)", ""])
    lines.extend(f"- `{name}`: {count}" for name, count in report["filter_flags"])
    lines.extend(["", "## Audit", "", "- Kept samples: `samples/*_sample.jsonl`", "- Rejected samples: `samples/rejected.jsonl`",
                  "- Full metrics: `report.json`", "- Content checksums: `manifest.json`", "", "## Important", "",
                  "These are data-health metrics. They do not establish model quality; train with fixed settings and evaluate held-out loss/downstream tasks.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
