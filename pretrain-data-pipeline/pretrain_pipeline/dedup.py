from __future__ import annotations

import hashlib
import unicodedata
from collections import defaultdict
from typing import Iterable

from .models import ProcessedDocument

_MASK64 = (1 << 64) - 1
_PRIME = (1 << 61) - 1


def canonical_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    # Tokenization language-agnostic: whitespace-delimited words for this baseline.
    return text.split()


def shingles(text: str, ngram_size: int) -> set[str]:
    words = canonical_words(text)
    if len(words) < ngram_size:
        return {" ".join(words)} if words else set()
    return {"\x1f".join(words[index:index + ngram_size]) for index in range(len(words) - ngram_size + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def exact_document_hash(text: str) -> str:
    return hashlib.sha256(normalize_exact(text).encode("utf-8")).hexdigest()


def normalize_exact(text: str) -> str:
    # Exact matching is deliberately more conservative than fuzzy normalization.
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def dedup_exact_lines(documents: Iterable[ProcessedDocument]) -> tuple[list[ProcessedDocument], dict]:
    documents = list(documents)
    counts: dict[str, int] = defaultdict(int)
    for document in documents:
        for line in set(document.text.splitlines()):
            if line.strip():
                counts[line] += 1
    output: list[ProcessedDocument] = []
    removed_lines = 0
    for document in documents:
        kept: list[str] = []
        for line in document.text.splitlines():
            if not line.strip():
                kept.append(line)
            elif counts[line] == 1:
                kept.append(line)
            else:
                removed_lines += 1
        text = "\n".join(kept).strip()
        if text:
            output.append(ProcessedDocument(**{**document.__dict__, "text": text}))
    return output, {"line_occurrences_removed": removed_lines, "empty_after_line_dedup": len(documents) - len(output)}


def minhash_signature(shingle_set: set[str], num_hashes: int, seed: int = 336) -> tuple[int, ...]:
    """Deterministic 64-bit affine-hash MinHash approximation.

    Domain-separated random coefficients avoid a dependency on mmh3. This is
    an approximate MinHash estimator (not a formal universal hash family);
    equal minima estimate set Jaccard similarity. Running minima use O(k) memory.
    """
    if not shingle_set:
        return tuple([_MASK64] * num_hashes)
    coefficients = []
    for index in range(num_hashes):
        a_digest = hashlib.blake2b(f"{seed}:a:{index}".encode(), digest_size=8).digest()
        b_digest = hashlib.blake2b(f"{seed}:b:{index}".encode(), digest_size=8).digest()
        coefficients.append(((int.from_bytes(a_digest, "little") % (_PRIME - 1)) + 1, int.from_bytes(b_digest, "little") % _PRIME))
    minima = [_PRIME] * num_hashes
    for shingle in shingle_set:
        base = int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "little")
        for index, (a, b) in enumerate(coefficients):
            value = (a * base + b) % _PRIME
            if value < minima[index]:
                minima[index] = value
    return tuple(minima)


def _find(parent: list[int], node: int) -> int:
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def _union(parent: list[int], left: int, right: int) -> None:
    left_root, right_root = _find(parent, left), _find(parent, right)
    if left_root != right_root:
        parent[right_root] = left_root


def fuzzy_dedup(documents: list[ProcessedDocument], *, num_hashes: int, num_bands: int,
                ngram_size: int, threshold: float, seed: int = 336) -> tuple[list[ProcessedDocument], dict]:
    """LSH candidate generation followed by exact Jaccard verification.

    This baseline stores signatures and candidate buckets in memory. Production
    systems should external-sort partitions and bound per-bucket comparisons.
    """
    if num_hashes % num_bands:
        raise ValueError("num_hashes must be divisible by num_bands")
    sets = [shingles(document.text, ngram_size) for document in documents]
    signatures = [minhash_signature(value, num_hashes, seed) for value in sets]
    rows = num_hashes // num_bands
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    parent = list(range(len(documents)))
    comparisons = 0  # bucket collisions
    jaccard_comparisons = 0
    verified_pairs = 0
    merge_edges = 0
    for index, signature in enumerate(signatures):
        candidates: set[int] = set()
        for band in range(num_bands):
            key = (band, signature[band * rows:(band + 1) * rows])
            bucket = buckets[key]
            comparisons += len(bucket)  # bucket collisions, not pairwise Jaccard computations
            candidates.update(bucket)
            bucket.append(index)
        jaccard_comparisons += len(candidates)
        for other in candidates:
            similarity = jaccard(sets[index], sets[other])
            if similarity >= threshold:
                verified_pairs += 1
                if _find(parent, other) != _find(parent, index):
                    merge_edges += 1
                    _union(parent, index, other)

    clusters: dict[int, list[int]] = defaultdict(list)
    for index in range(len(documents)):
        clusters[_find(parent, index)].append(index)
    kept_indices: list[int] = []
    for members in clusters.values():
        # Prefer higher heuristic quality, then longer document, then stable ID.
        kept_indices.append(min(members, key=lambda i: (-documents[i].quality_score, -documents[i].word_count, documents[i].doc_id)))
    kept_indices.sort()
    kept = [documents[index] for index in kept_indices]
    stats = {
        "bucket_collisions": comparisons,
        "jaccard_comparisons": jaccard_comparisons,
        "verified_duplicate_pairs": verified_pairs,
        "merge_edges": merge_edges,
        "lsh_candidate_probability_at_threshold": 1.0 - (1.0 - threshold ** rows) ** num_bands,
        "lsh_miss_probability_at_threshold": (1.0 - threshold ** rows) ** num_bands,
        "duplicate_clusters": sum(len(members) > 1 for members in clusters.values()),
        "documents_removed": len(documents) - len(kept),
    }
    return kept, stats


def cross_split_deduplicate(train: list[ProcessedDocument], heldout: list[ProcessedDocument], *,
                            num_hashes: int, num_bands: int, ngram_size: int,
                            threshold: float, seed: int = 336) -> tuple[list[ProcessedDocument], dict]:
    """Drop held-out documents similar to any training document (leakage guard)."""
    train_sets = [shingles(doc.text, ngram_size) for doc in train]
    train_signatures = [minhash_signature(value, num_hashes, seed) for value in train_sets]
    rows = num_hashes // num_bands
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for index, signature in enumerate(train_signatures):
        for band in range(num_bands):
            buckets[(band, signature[band * rows:(band + 1) * rows])].append(index)
    kept: list[ProcessedDocument] = []
    comparisons = 0
    for document in heldout:
        value = shingles(document.text, ngram_size)
        signature = minhash_signature(value, num_hashes, seed)
        candidates: set[int] = set()
        for band in range(num_bands):
            candidates.update(buckets.get((band, signature[band * rows:(band + 1) * rows]), []))
        duplicate = False
        for candidate in candidates:
            comparisons += 1
            if jaccard(value, train_sets[candidate]) >= threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(document)
    return kept, {"cross_split_comparisons": comparisons, "contaminated_heldout_removed": len(heldout) - len(kept)}
