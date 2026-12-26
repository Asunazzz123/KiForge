from __future__ import annotations

import array
import json

import pytest

from pretrain_pipeline.io import (
    atomic_json,
    atomic_text,
    canonical_config_hash,
    commit_output,
    ensure_new_output,
    prepare_output,
    read_jsonl,
    sha256_file,
    write_jsonl,
)
from pretrain_pipeline.packing import TokenizerAdapter, pack_split


def unpack(path, typecode="H"):
    ids = array.array(typecode)
    ids.frombytes(path.read_bytes())
    return ids.tolist()


class TestByteTokenizer:
    def test_utf8_byte_encoding_is_lossless_without_eos(self):
        tokenizer = TokenizerAdapter("bytes", add_eos=False)
        text = "Aé你好\n"
        assert tokenizer.backend == "bytes"
        assert tokenizer.vocab_size == 257
        assert tokenizer.eos_id == 256
        assert tokenizer.encode(text) == list(text.encode("utf-8"))
        assert bytes(tokenizer.encode(text)).decode("utf-8") == text

    def test_eos_appended_once(self):
        tokenizer = TokenizerAdapter("bytes", add_eos=True)
        assert tokenizer.encode("abc") == [97, 98, 99, 256]
        assert tokenizer.encode("") == [256]


class TestPacking:
    @pytest.mark.parametrize("dtype,typecode", [("uint16", "H"), ("uint32", "I")])
    def test_packing_preserves_every_token_eos_and_only_final_padding(self, tmp_path, document_factory, dtype, typecode):
        tokenizer = TokenizerAdapter("bytes", add_eos=True)
        docs = [document_factory("a", "abc"), document_factory("b", "defgh"), document_factory("empty", "")]
        output = tmp_path / f"{dtype}.bin"
        metadata = pack_split(docs, output, tokenizer, sequence_length=8, dtype=dtype)
        actual = unpack(output, typecode)
        expected_content = tokenizer.encode("abc") + tokenizer.encode("defgh") + tokenizer.encode("")
        assert actual[:len(expected_content)] == expected_content
        assert len(actual) == len(expected_content) + metadata["padding_tokens"]
        assert len(actual) % 8 == 0
        assert set(actual[len(expected_content):]) <= {256}
        assert metadata == {
            "format": "flat-uint-array", "dtype": dtype, "byte_order": "little", "vocab_size": 257, "eos_id": 256,
            "tokenizer": "bytes", "tokenizer_backend": "bytes", "tokenizer_revision": "main", "sequence_length": 8,
            "sequences": len(actual) // 8, "tokens_before_padding": len(expected_content),
            "padding_tokens": len(actual) - len(expected_content), "documents": 3,
            "padding_token": 256,
            "notes": metadata["notes"],
        }
        assert json.loads(output.with_suffix(".json").read_text()) == metadata

    def test_long_document_is_split_without_truncation_or_extra_eos(self, tmp_path, document_factory):
        text = "x" * 100
        docs = [document_factory("long", text)]
        output = tmp_path / "long.bin"
        metadata = pack_split(docs, output, TokenizerAdapter("bytes", True), sequence_length=16, dtype="uint16")
        actual = unpack(output)
        assert actual[:100] == [120] * 100
        assert actual[100] == 256
        assert metadata["sequences"] == 7
        assert metadata["tokens_before_padding"] == 101
        assert metadata["padding_tokens"] == 11
        assert actual[101:] == [256] * 11

    def test_exact_multiple_has_no_padding(self, tmp_path, document_factory):
        output = tmp_path / "exact.bin"
        metadata = pack_split([document_factory("a", "abcd")], output,
                              TokenizerAdapter("bytes", True), sequence_length=5, dtype="uint16")
        assert unpack(output) == [97, 98, 99, 100, 256]
        assert metadata["padding_tokens"] == 0
        assert metadata["sequences"] == 1

    def test_no_eos_mode_still_round_trips_all_document_tokens(self, tmp_path, document_factory):
        output = tmp_path / "noeos.bin"
        metadata = pack_split([document_factory("a", "abc"), document_factory("b", "de")], output,
                              TokenizerAdapter("bytes", False), sequence_length=4, dtype="uint16")
        actual = unpack(output)
        assert actual[:5] == [97, 98, 99, 100, 101]
        assert metadata["tokens_before_padding"] == 5
        assert metadata["padding_tokens"] == 3
        assert actual[5:] == [256] * 3

    def test_empty_split_produces_empty_array(self, tmp_path):
        output = tmp_path / "empty.bin"
        metadata = pack_split([], output, TokenizerAdapter("bytes", True), sequence_length=8, dtype="uint16")
        assert output.read_bytes() == b""
        assert metadata["sequences"] == metadata["tokens_before_padding"] == metadata["documents"] == 0


class TestJsonlAndOutput:
    def test_jsonl_round_trip_unicode_gzip_and_blank_lines(self, tmp_path, monkeypatch):
        records = [{"id": "一", "text": "café\nline"}, {"id": "b", "text": ""}]
        path = tmp_path / "nested" / "data.jsonl"
        assert write_jsonl(path, records) == 2
        assert list(read_jsonl(path)) == records
        gz = tmp_path / "data.jsonl.gz"
        assert write_jsonl(gz, records) == 2
        assert list(read_jsonl(gz)) == records
        # Force different wall-clock times: gzip headers must remain reproducible.
        import gzip
        times = iter([1_700_000_000, 1_800_000_000])
        monkeypatch.setattr(gzip.time, "time", lambda: next(times))
        gz_again = tmp_path / "data-again.jsonl.gz"
        assert write_jsonl(gz_again, records) == 2
        assert gz.read_bytes() == gz_again.read_bytes()
        path.write_text('\n{"a": 1}\n\n{"b": 2}\n', encoding="utf-8")
        assert list(read_jsonl(path)) == [{"a": 1}, {"b": 2}]

    def test_invalid_json_reports_line_number(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"a": 1}\nnot-json\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"bad.jsonl:2"):
            list(read_jsonl(path))

    def test_atomic_files_and_canonical_hash(self, tmp_path):
        path = tmp_path / "atomic.txt"
        atomic_text(path, "first")
        atomic_text(path, "second")
        assert path.read_text(encoding="utf-8") == "second"
        atomic_json(path, {"z": 1, "a": "你好"})
        assert json.loads(path.read_text(encoding="utf-8")) == {"a": "你好", "z": 1}
        assert canonical_config_hash({"b": 2, "a": 1}) == canonical_config_hash({"a": 1, "b": 2})
        assert len(canonical_config_hash({"a": 1})) == 64

    def test_sha256_matches_hashlib(self, tmp_path):
        import hashlib
        data = b"abc\x00" * 1000
        path = tmp_path / "bytes.bin"
        path.write_bytes(data)
        assert sha256_file(path) == hashlib.sha256(data).hexdigest()

    def test_existing_output_is_refused_without_overwrite(self, tmp_path):
        output = tmp_path / "run"
        output.mkdir()
        marker = output / "keep.txt"
        marker.write_text("keep", encoding="utf-8")
        with pytest.raises(FileExistsError):
            ensure_new_output(output, overwrite=False)
        with pytest.raises(FileExistsError):
            prepare_output(output, overwrite=False)
        with pytest.raises(FileExistsError):
            commit_output(tmp_path / "staging", output, overwrite=False)
        assert marker.read_text(encoding="utf-8") == "keep"

    def test_new_output_commit_is_atomic_swap(self, tmp_path):
        destination = tmp_path / "run"
        staging = prepare_output(destination, overwrite=False)
        (staging / "result.txt").write_text("ok", encoding="utf-8")
        commit_output(staging, destination, overwrite=False)
        assert (destination / "result.txt").read_text(encoding="utf-8") == "ok"
        assert not staging.exists()

    def test_overwrite_refuses_files_and_symlinks_but_preserves_previous_directory(self, tmp_path):
        file_path = tmp_path / "file"
        file_path.write_text("x", encoding="utf-8")
        with pytest.raises(ValueError, match="non-directory"):
            ensure_new_output(file_path, overwrite=True)
        with pytest.raises(ValueError, match="non-directory"):
            prepare_output(file_path, overwrite=True)
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        with pytest.raises(ValueError):
            prepare_output(link, overwrite=True)

        destination = tmp_path / "run"
        destination.mkdir()
        (destination / "old.txt").write_text("old", encoding="utf-8")
        staging = prepare_output(destination, overwrite=True)
        (staging / "new.txt").write_text("new", encoding="utf-8")
        commit_output(staging, destination, overwrite=True)
        assert (destination / "new.txt").read_text(encoding="utf-8") == "new"
        backups = list(tmp_path.glob(".run.old-*"))
        assert len(backups) == 1
        assert (backups[0] / "old.txt").read_text(encoding="utf-8") == "old"
