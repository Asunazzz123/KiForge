from __future__ import annotations

import copy
import math

import pytest

from pretrain_pipeline.config import load_config, validate_config


def minimal_config(config_dir):
    return {
        "run": {"output": str(config_dir / "run")},
        "sources": [{"type": "local_jsonl", "path": "input.jsonl"}],
    }


def test_defaults_and_relative_paths(config_dict, tmp_path):
    cfg = minimal_config(tmp_path)
    cfg["filter"] = {"language_model": "models/lid.bin", "blocked_terms_file": "terms.txt"}
    cfg["evaluation"] = {"holdout_files": ["holdout/a.txt"]}
    validated = validate_config(cfg, config_dir=tmp_path)
    assert validated["sources"][0]["path"] == str(tmp_path / "input.jsonl")
    assert validated["filter"]["language_model"] == str(tmp_path / "models/lid.bin")
    assert validated["filter"]["blocked_terms_file"] == str(tmp_path / "terms.txt")
    assert validated["evaluation"]["holdout_files"] == [str(tmp_path / "holdout/a.txt")]
    assert validated["run"]["seed"] == 336
    assert validated["split"] == {"train": .9, "validation": .05, "test": .05}
    assert validated["packing"]["tokenizer"] == "bytes"


def test_load_config_toml(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[run]\noutput = "out"\n[[sources]]\ntype = "local_jsonl"\npath = "in.jsonl"\n', encoding="utf-8")
    cfg = load_config(path)
    assert cfg["sources"][0]["path"] == str(tmp_path / "in.jsonl")
    assert cfg["filter"]["min_words"] == 50


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("run", "seed", 0),
        ("run", "seed", True),
        ("run", "max_documents", 0),
        ("fetch", "timeout", 0.01),
        ("fetch", "timeout", math.inf),
        ("fetch", "delay_per_host", -1),
        ("fetch", "delay_per_host", 61),
        ("fetch", "max_redirects", 0),
        ("fetch", "respect_robots", "yes"),
        ("fetch", "verify_tls", 1),
        ("filter", "languages", []),
        ("filter", "languages", ["en", ""]),
        ("filter", "language_threshold", -0.1),
        ("filter", "language_threshold", 1.1),
        ("filter", "min_quality_score", math.nan),
        ("filter", "mask_pii", "true"),
        ("filter", "max_line_repetition", 1.1),
        ("filter", "min_words", 0),
        ("filter", "max_words", 0),
        ("dedup", "exact_documents", "yes"),
        ("dedup", "exact_lines", 1),
        ("dedup", "num_hashes", 0),
        ("dedup", "num_bands", 0),
        ("dedup", "ngram_size", 0),
        ("dedup", "jaccard_threshold", 0.0),
        ("dedup", "jaccard_threshold", 1.1),
        ("packing", "sequence_length", 0),
        ("packing", "sequence_length", True),
        ("packing", "dtype", "int16"),
        ("packing", "add_eos", "yes"),
        ("evaluation", "sample_size", 0),
        ("evaluation", "contamination_ngram", 0),
        ("split", "train", -0.1),
        ("split", "validation", 1.1),
    ],
)
def test_invalid_values_rejected(section, key, value, config_dict):
    cfg = copy.deepcopy(config_dict)
    cfg[section][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("run", "output", ""),
        ("filter", "min_words", "50"),
        ("filter", "languages", "en"),
        ("dedup", "num_hashes", 60),
        ("packing", "tokenizer", 123),
    ],
)
def test_more_invalid_values_rejected(section, key, value, config_dict):
    cfg = copy.deepcopy(config_dict)
    cfg[section][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_min_words_greater_than_max_words_rejected(config_dict):
    config_dict["filter"].update(min_words=10, max_words=5)
    with pytest.raises(ValueError, match="must not exceed"):
        validate_config(config_dict)


def test_split_fractions_must_sum_to_one(config_dict):
    config_dict["split"] = {"train": .8, "validation": .1, "test": .2}
    with pytest.raises(ValueError, match="sum to 1"):
        validate_config(config_dict)


@pytest.mark.parametrize("fractions", [
    {"train": .5, "validation": .2, "test": .3},
    {"train": 1.0, "validation": 0.0, "test": 0.0},
])
def test_valid_split_fractions(config_dict, fractions):
    config_dict["split"] = fractions
    assert validate_config(config_dict)["split"] == fractions


@pytest.mark.parametrize("section", ["run", "sources", "fetch", "filter", "dedup", "split", "packing", "evaluation"])
def test_unknown_keys_rejected(section, config_dict):
    config_dict[section] = {**config_dict[section], "surprise": True} if section != "sources" else [
        {**config_dict[section][0], "surprise": True}
    ]
    with pytest.raises(ValueError, match="Unknown keys"):
        validate_config(config_dict)


def test_unknown_root_key_rejected(config_dict):
    config_dict["surprise"] = True
    with pytest.raises(ValueError, match="Unknown keys"):
        validate_config(config_dict)


@pytest.mark.parametrize(("source", "match"), [
    ({"type": "unknown", "path": "x"}, "type"),
    ({"type": "local_jsonl"}, "path"),
    ({"type": "warc", "path": "x"}, "source"),
    ({"type": "wet", "path": "x"}, "source"),
    ({"type": "files", "path": "x", "max_bytes": 0}, "max_bytes"),
])
def test_invalid_source_type_path_and_warc_source(config_dict, source, match):
    config_dict["sources"] = [source]
    with pytest.raises(ValueError, match=match):
        validate_config(config_dict)


def test_validation_fills_defaults_in_place(config_dict):
    validated = validate_config(config_dict)
    assert validated is config_dict
    assert validated["run"]["max_documents"] == 1000
    assert validated["dedup"]["num_hashes"] == 64
