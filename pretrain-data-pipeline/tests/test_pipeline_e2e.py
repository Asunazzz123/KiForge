from __future__ import annotations

import json
from pathlib import Path

import pytest

from pretrain_pipeline.io import read_jsonl, sha256_file, write_jsonl
from pretrain_pipeline.packing import TokenizerAdapter
from pretrain_pipeline.pipeline import run_pipeline


EN_PARAGRAPH = (
    "The researchers examined the archive and described how the community preserved its records. "
    "They interviewed several people and compared the old documents with recent accounts. "
    "Their report explains the history of the library and offers a careful reading of each source. "
    "Readers can use the notes to understand what happened and why the collection matters. "
)
DISTINCT_WORDS = (
    "river mountain forest garden meadow valley island desert harbor lighthouse "
    "bridge market school museum theater hospital station factory workshop orchard "
    "kitchen window ceiling doorway carpet curtain cabinet shelf drawer pillow blanket"
).split()


def distinct_text(topic: str, variant: int = 0) -> str:
    # Rotate the unique vocabulary so these paragraphs stay below fuzzy-dedup threshold.
    words = DISTINCT_WORDS[variant * 20:] + DISTINCT_WORDS[:variant * 20]
    return " ".join(words) + f" {topic}. " + EN_PARAGRAPH


def test_local_jsonl_end_to_end_and_manifest(config_dict, tmp_path):
    config_dict["filter"]["language_threshold"] = 0.2
    config_dict["dedup"]["jaccard_threshold"] = 0.95  # These topical paragraphs are intentionally not duplicates.
    input_path = Path(config_dict["sources"][0]["path"])
    write_jsonl(input_path, [
        {"id": "en-1", "text": distinct_text("This first account has a distinct ending"), "url": "https://example.test/a"},
        {"id": "en-2", "html": "<main><p>" + distinct_text("Contact test@example.com", 1) + "</p></main>", "source": "html"},
        {"id": "en-3", "text": distinct_text("This third account discusses another location", 2)},
        {"id": "en-1-duplicate", "text": distinct_text("This first account has a distinct ending")},
        {"id": "empty", "text": "   \n "},
    ])
    output = Path(config_dict["run"]["output"])
    report = run_pipeline(config_dict, output)

    assert output.is_dir()
    assert report["funnel"]["ingested"] == 5
    assert report["funnel"]["passed_filter"] == 3  # Empty document is rejected.
    assert report["funnel"]["passed_exact_document_dedup"] == 3
    assert sum(report["funnel"][f"final_{split}"] for split in ("train", "validation", "test")) == 3
    assert report["dedup"]["raw_exact_documents"]["duplicates_removed"] == 1
    duplicate = report["dedup"]["raw_exact_documents"]["examples"][0]
    assert duplicate == {"removed": "en-1-duplicate", "kept": "en-1"}
    assert report["ingest"]["documents_read"] == 5
    assert report["ingest"]["source_stats"][str(input_path)]["documents"] == 5

    records = []
    for split in ("train", "validation", "test"):
        split_records = list(read_jsonl(output / "data" / f"{split}.jsonl.gz"))
        assert all(record["split"] == split for record in split_records)
        assert all(record["flags"] == [] for record in split_records)
        assert all(record["text"] for record in split_records)
        records.extend(split_records)
        packed = (output / "data" / f"{split}.bin").read_bytes()
        meta = report["packing"][split]
        assert len(packed) == (meta["tokens_before_padding"] + meta["padding_tokens"]) * 2
        assert len(packed) % (meta["sequence_length"] * 2) == 0
        assert meta["documents"] == len(split_records)
        tokenizer = TokenizerAdapter("bytes", add_eos=True)
        expected_tokens = b"".join(
            token.to_bytes(2, "little") for record in split_records for token in tokenizer.encode(record["text"])
        )
        assert packed[:len(expected_tokens)] == expected_tokens
        assert packed[len(expected_tokens):] == b"\x00\x01" * meta["padding_tokens"]

    assert len(records) == 3
    by_id = {record["id"]: record for record in records}
    assert set(by_id) == {"en-1", "en-2", "en-3"}
    assert by_id["en-2"]["pii_counts"] == {"email": 1}
    assert "|||EMAIL_ADDRESS|||" in by_id["en-2"]["text"]
    assert "test@example.com" not in by_id["en-2"]["text"]
    assert by_id["en-2"]["source"] == "html"
    assert by_id["en-1"]["url"] == "https://example.test/a"
    assert all(record["language"] == "en" for record in records)

    rejected = list(read_jsonl(output / "samples" / "rejected.jsonl"))
    assert len(rejected) == 1
    assert rejected[0]["id"] == "empty" and rejected[0]["reasons"] == ["empty"]
    for split in ("train", "validation", "test"):
        samples = list(read_jsonl(output / "samples" / f"{split}_sample.jsonl"))
        assert len(samples) <= config_dict["evaluation"]["sample_size"]
        assert all(record["split"] == split for record in samples)

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for name, info in manifest["files"].items():
        path = output / name
        assert path.stat().st_size == info["bytes"]
        assert sha256_file(path) == info["sha256"]
    assert "manifest.json" not in manifest["files"]
    resolved = json.loads((output / "config.resolved.json").read_text(encoding="utf-8"))
    assert resolved["run"]["seed"] == 336
    assert (output / "REPORT.md").read_text(encoding="utf-8").startswith("# Pretraining data run")


def test_pipeline_outputs_are_deterministic_across_runs(config_dict, tmp_path):
    config_dict["filter"]["language_threshold"] = 0.2
    write_jsonl(Path(config_dict["sources"][0]["path"]), [
        {"id": f"doc-{i}", "text": EN_PARAGRAPH + f" Unique detail number {i}."} for i in range(12)
    ])
    first = run_pipeline(config_dict, tmp_path / "first")
    second = run_pipeline(config_dict, tmp_path / "second")
    assert first["funnel"] == second["funnel"]
    assert first["dedup"] == second["dedup"]
    assert first["packing"] == second["packing"]
    assert first["distributions"] == second["distributions"]
    files = [path.relative_to(tmp_path / "first") for path in (tmp_path / "first").rglob("*") if path.is_file()]
    assert files
    for relative in files:
        if relative.name in {"report.json", "manifest.json"}:
            continue  # Timestamps and elapsed time are intentionally run-specific.
        first_path = tmp_path / "first" / relative
        second_path = tmp_path / "second" / relative
        if relative.suffix == ".gz":
            # Gzip headers contain a wall-clock timestamp; compare the actual JSONL payload.
            assert list(read_jsonl(first_path)) == list(read_jsonl(second_path))
        else:
            assert first_path.read_bytes() == second_path.read_bytes()


def test_existing_output_refused_without_overwrite(config_dict, tmp_path):
    config_dict["filter"]["language_threshold"] = 0.2
    write_jsonl(Path(config_dict["sources"][0]["path"]), [{"id": "doc", "text": EN_PARAGRAPH}])
    output = Path(config_dict["run"]["output"])
    run_pipeline(config_dict, output)
    manifest_before = (output / "manifest.json").read_bytes()
    report_before = (output / "report.json").read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        run_pipeline(config_dict, output, overwrite=False)
    assert (output / "manifest.json").read_bytes() == manifest_before
    assert (output / "report.json").read_bytes() == report_before


def test_explicit_overwrite_keeps_previous_run_as_backup(config_dict, tmp_path):
    config_dict["filter"]["language_threshold"] = 0.2
    write_jsonl(Path(config_dict["sources"][0]["path"]), [{"id": "doc", "text": EN_PARAGRAPH}])
    output = Path(config_dict["run"]["output"])
    run_pipeline(config_dict, output)
    (output / "old-marker.txt").write_text("preserve me", encoding="utf-8")
    report = run_pipeline(config_dict, output, overwrite=True)
    assert report["funnel"]["ingested"] == 1
    assert not (output / "old-marker.txt").exists()
    backups = list(tmp_path.glob(".run.old-*"))
    assert len(backups) == 1
    assert (backups[0] / "old-marker.txt").read_text(encoding="utf-8") == "preserve me"


def test_bad_jsonl_input_fails_without_creating_final_output(config_dict, tmp_path):
    path = Path(config_dict["sources"][0]["path"])
    path.write_text('{"id": "ok", "text": "valid"}\ninvalid json\n', encoding="utf-8")
    output = Path(config_dict["run"]["output"])
    with pytest.raises(ValueError, match="Invalid JSON"):
        run_pipeline(config_dict, output)
    assert not output.exists()


@pytest.mark.parametrize("overlap", ["same", "ancestor", "descendant"])
def test_output_must_not_overlap_input(config_dict, tmp_path, overlap):
    input_path = Path(config_dict["sources"][0]["path"])
    write_jsonl(input_path, [{"id": "doc", "text": EN_PARAGRAPH}])
    original = input_path.read_bytes()
    if overlap == "same":
        output = input_path
    elif overlap == "ancestor":
        output = tmp_path
    else:
        output = input_path / "run"
    with pytest.raises(ValueError, match="overlaps input"):
        run_pipeline(config_dict, output, overwrite=True)
    assert input_path.read_bytes() == original


@pytest.mark.parametrize("auxiliary", ["config_file", "blocked_terms_file"])
def test_overwrite_cannot_replace_directory_containing_auxiliary_input(config_dict, tmp_path, auxiliary):
    source_dir = tmp_path / "inputs"
    source_dir.mkdir()
    source_path = source_dir / "input.jsonl"
    write_jsonl(source_path, [{"id": "doc", "text": EN_PARAGRAPH}])
    output = tmp_path / "run"
    output.mkdir()
    auxiliary_path = output / ("config.toml" if auxiliary == "config_file" else "blocked.txt")
    original = b"protected auxiliary input\n"
    auxiliary_path.write_bytes(original)
    config_dict["sources"][0]["path"] = str(source_path)
    config_dict["run"]["output"] = str(output)
    if auxiliary == "config_file":
        config_dict["run"]["config_file"] = str(auxiliary_path)
    else:
        config_dict["filter"]["blocked_terms_file"] = str(auxiliary_path)

    with pytest.raises(ValueError, match="overlaps input"):
        run_pipeline(config_dict, output, overwrite=True)
    assert auxiliary_path.read_bytes() == original
    assert source_path.is_file()


def test_cli_validate_and_build(config_dict, tmp_path, capsys):
    from pretrain_pipeline.cli import main

    path = tmp_path / "config.toml"
    # A minimal TOML representation; validate_config supplies all omitted defaults.
    path.write_text(
        f'[run]\noutput = {json.dumps(str(tmp_path / "cli-output"))}\n'
        f'[[sources]]\ntype = "local_jsonl"\npath = {json.dumps(config_dict["sources"][0]["path"])}\n',
        encoding="utf-8",
    )
    assert main(["validate-config", "--config", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
    write_jsonl(Path(config_dict["sources"][0]["path"]), [{"id": "cli", "text": EN_PARAGRAPH}])
    assert main(["build", "--config", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["output"] == str(tmp_path / "cli-output")
    assert (tmp_path / "cli-output" / "report.json").is_file()


def test_cli_refuses_existing_output(config_dict, tmp_path, capsys):
    from pretrain_pipeline.cli import main

    path = tmp_path / "config.toml"
    path.write_text(
        f'[run]\noutput = {json.dumps(config_dict["run"]["output"])}\n'
        f'[[sources]]\ntype = "local_jsonl"\npath = {json.dumps(config_dict["sources"][0]["path"])}\n',
        encoding="utf-8",
    )
    write_jsonl(Path(config_dict["sources"][0]["path"]), [{"id": "cli", "text": EN_PARAGRAPH}])
    assert main(["build", "--config", str(path)]) == 0
    capsys.readouterr()
    assert main(["build", "--config", str(path)]) == 2
    assert "already exists" in capsys.readouterr().err
