from __future__ import annotations

import pytest

from pretrain_pipeline.dedup import (
    canonical_words,
    cross_split_deduplicate,
    dedup_exact_lines,
    exact_document_hash,
    fuzzy_dedup,
    jaccard,
    minhash_signature,
    normalize_exact,
    shingles,
)
from pretrain_pipeline.pipeline import _assign_splits


class TestExactMatching:
    def test_canonical_words_casefold_and_combining_marks(self):
        assert canonical_words("  CAFÉ\u00a0Straße\n你好  ") == ["cafe", "strasse", "你好"]

    def test_shingles_are_order_sensitive_and_handle_short_text(self):
        assert shingles("one two three", 2) == {"one\x1ftwo", "two\x1fthree"}
        assert shingles("one two", 3) == {"one two"}
        assert shingles("   ", 2) == set()
        assert shingles("a b", 1) == {"a", "b"}

    def test_jaccard_edge_cases(self):
        assert jaccard(set(), set()) == 1.0
        assert jaccard({"a"}, set()) == 0.0
        assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)

    def test_exact_normalization_removes_trailing_whitespace_only(self):
        assert normalize_exact("  one  \n two\t\n") == "one\n two"
        assert exact_document_hash("one\ntwo") == exact_document_hash("one  \ntwo\t\n")
        assert exact_document_hash("one two") != exact_document_hash("one  two")


class TestExactLineDedup:
    def test_removes_lines_shared_across_documents_preserves_unique_lines(self, document_factory):
        docs = [
            document_factory("a", "shared\nonly-a\n\nonly-a-too"),
            document_factory("b", "shared\nonly-b"),
        ]
        kept, stats = dedup_exact_lines(docs)
        assert [d.doc_id for d in kept] == ["a", "b"]
        assert [d.text for d in kept] == ["only-a\n\nonly-a-too", "only-b"]
        assert stats == {"line_occurrences_removed": 2, "empty_after_line_dedup": 0}
        # Inputs must not be mutated.
        assert docs[0].text == "shared\nonly-a\n\nonly-a-too"

    def test_unique_lines_within_one_document_are_not_removed(self, document_factory):
        docs = [document_factory("a", "unique\nunique")]
        kept, stats = dedup_exact_lines(docs)
        assert kept[0].text == "unique\nunique"
        assert stats["line_occurrences_removed"] == 0

    def test_document_empty_after_line_dedup_is_dropped(self, document_factory):
        docs = [document_factory("a", "shared"), document_factory("b", "shared")]
        kept, stats = dedup_exact_lines(docs)
        assert kept == []
        assert stats == {"line_occurrences_removed": 2, "empty_after_line_dedup": 2}

    def test_empty_input(self):
        assert dedup_exact_lines([]) == ([], {"line_occurrences_removed": 0, "empty_after_line_dedup": 0})


class TestMinhash:
    def test_empty_and_singleton_signature_properties(self):
        empty = minhash_signature(set(), 16)
        assert empty == ((1 << 64) - 1,) * 16
        singleton = minhash_signature({"a"}, 16)
        assert len(singleton) == 16
        assert all(0 <= value < (1 << 61) - 1 for value in singleton)
        assert minhash_signature({"a"}, 16) == singleton

    def test_signature_is_deterministic_and_independent_of_set_order(self):
        values = {"a", "b", "c", "d"}
        assert minhash_signature(values, 32, seed=7) == minhash_signature(set(reversed(sorted(values))), 32, seed=7)

    def test_different_seeds_usually_produce_different_signatures(self):
        values = {"a", "b", "c", "d"}
        assert minhash_signature(values, 32, seed=7) != minhash_signature(values, 32, seed=8)

    def test_equal_sets_match_all_hashes_and_similar_sets_match_more(self):
        original = {f"shingle {i}" for i in range(200)}
        almost = original | {f"new {i}" for i in range(10)}
        different = {f"other {i}" for i in range(200)}
        original_sig = minhash_signature(original, 128)
        almost_sig = minhash_signature(almost, 128)
        different_sig = minhash_signature(different, 128)
        assert original_sig == minhash_signature(original.copy(), 128)
        almost_matches = sum(a == b for a, b in zip(original_sig, almost_sig))
        different_matches = sum(a == b for a, b in zip(original_sig, different_sig))
        assert 60 <= almost_matches <= 128  # Jaccard ~= 0.95, broad statistical margin.
        assert different_matches <= 10

    def test_zero_hashes_returns_empty_signature(self):
        assert minhash_signature({"a"}, 0) == ()


class TestFuzzyDedup:
    def test_exact_duplicates_are_clustered_and_best_representative_kept(self, document_factory):
        docs = [
            document_factory("low", "alpha beta gamma delta epsilon zeta eta theta"),
            document_factory("high", "alpha beta gamma delta epsilon zeta eta theta", quality=0.95),
            document_factory("other", "completely different unique words in this document", quality=0.9),
        ]
        kept, stats = fuzzy_dedup(docs, num_hashes=32, num_bands=16, ngram_size=2, threshold=0.8)
        assert [d.doc_id for d in kept] == ["high", "other"]
        assert stats["duplicate_clusters"] == 1
        assert stats["documents_removed"] == 1
        assert stats["verified_duplicate_pairs"] >= 1

    def test_quality_then_length_then_stable_id_break_ties(self, document_factory):
        text = "one two three four five six"
        docs = [document_factory("z", text), document_factory("a", text)]
        kept, _ = fuzzy_dedup(docs, num_hashes=16, num_bands=8, ngram_size=2, threshold=1.0)
        assert [d.doc_id for d in kept] == ["a"]  # Stable ascending ID tie-break.
        longer = document_factory("longer", text + " seven eight nine", quality=0.8)
        kept, _ = fuzzy_dedup([docs[0], longer], num_hashes=16, num_bands=8,
                              ngram_size=2, threshold=0.5)
        assert [d.doc_id for d in kept] == ["longer"]

    def test_near_duplicate_removed_and_distinct_retained(self, document_factory):
        base = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
        near = base + " nu xi omicron"
        docs = [document_factory("base", base), document_factory("near", near),
                document_factory("distinct", "red orange yellow green blue indigo violet")]
        kept, stats = fuzzy_dedup(docs, num_hashes=64, num_bands=32, ngram_size=2, threshold=0.75)
        assert [d.doc_id for d in kept] == ["near", "distinct"]  # Longer, same-quality representative.
        assert stats["documents_removed"] == 1

    def test_transitive_similarity_forms_one_cluster(self, document_factory):
        # A~B and B~C by Jaccard >= .7; A~C is intentionally lower.
        a = "a b c d e f g h i j"
        b = "a b c d e f g h i k"
        c = "a b c d e f g h l k"
        docs = [document_factory("a", a), document_factory("b", b), document_factory("c", c)]
        assert jaccard(shingles(a, 1), shingles(c, 1)) < 0.7
        kept, stats = fuzzy_dedup(docs, num_hashes=128, num_bands=128, ngram_size=1, threshold=0.7)
        assert len(kept) == 1
        assert stats["duplicate_clusters"] == 1

    def test_empty_input_and_invalid_band_geometry(self, document_factory):
        kept, stats = fuzzy_dedup([], num_hashes=16, num_bands=8, ngram_size=2, threshold=0.8)
        assert kept == [] and stats["documents_removed"] == 0
        with pytest.raises(ValueError, match="divisible"):
            fuzzy_dedup([document_factory("a", "one two")], num_hashes=15,
                        num_bands=4, ngram_size=1, threshold=0.8)


class TestSplitAndCrossSplit:
    def test_split_assignment_is_deterministic_order_independent_and_seed_sensitive(self, document_factory):
        docs = [document_factory(f"doc-{i}", "unique words") for i in range(500)]
        first = {d.doc_id: (setattr(d, "split", ""), _assign_splits([d], {"train": .5, "validation": .25, "test": .25}, 336), d.split)[2] for d in docs}
        _assign_splits(docs, {"train": .5, "validation": .25, "test": .25}, 336)
        assert {d.doc_id: d.split for d in docs} == first
        assert set(first.values()) == {"train", "validation", "test"}

        other_seed = [document_factory(d.doc_id, "unique words") for d in docs]
        _assign_splits(other_seed, {"train": .5, "validation": .25, "test": .25}, 337)
        assert any(a.split != b.split for a, b in zip(docs, other_seed))

    def test_split_fractions_are_approximately_respected(self, document_factory):
        docs = [document_factory(f"doc-{i}", "unique words") for i in range(2000)]
        _assign_splits(docs, {"train": .8, "validation": .1, "test": .1}, 336)
        counts = {name: sum(d.split == name for d in docs) for name in ("train", "validation", "test")}
        assert counts["train"] == pytest.approx(1600, abs=80)
        assert counts["validation"] == pytest.approx(200, abs=60)
        assert counts["test"] == pytest.approx(200, abs=60)

    def test_cross_split_drops_exact_and_near_train_duplicates(self, document_factory):
        train_text = "alpha beta gamma delta epsilon zeta eta theta"
        train = [document_factory("train", train_text)]
        heldout = [
            document_factory("exact", train_text),
            document_factory("near", train_text + " iota kappa"),
            document_factory("unique", "red orange yellow green blue indigo violet"),
        ]
        kept, stats = cross_split_deduplicate(train, heldout, num_hashes=64, num_bands=32,
                                              ngram_size=2, threshold=0.7)
        assert [d.doc_id for d in kept] == ["unique"]
        assert stats["contaminated_heldout_removed"] == 2
        assert stats["cross_split_comparisons"] >= 1
        assert [d.doc_id for d in train] == ["train"]
        assert len(heldout) == 3

    def test_cross_split_empty_sides(self, document_factory):
        doc = document_factory("a", "one two three four")
        kept, stats = cross_split_deduplicate([], [doc], num_hashes=16, num_bands=8,
                                              ngram_size=2, threshold=0.8)
        assert kept == [doc] and stats == {"cross_split_comparisons": 0, "contaminated_heldout_removed": 0}
        assert cross_split_deduplicate([doc], [], num_hashes=16, num_bands=8,
                                       ngram_size=2, threshold=0.8)[0] == []
