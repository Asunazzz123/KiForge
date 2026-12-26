from __future__ import annotations

import pytest

from book_pipeline.harness.__main__ import effective_config, resolve_key, validate


def test_official_endpoint_uses_deepseek_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "official-secret")
    monkeypatch.delenv("BOOK_AUDIT_KEY", raising=False)
    assert resolve_key({"base_url": "https://api.deepseek.com"}) == "official-secret"


def test_custom_endpoint_does_not_silently_reuse_official_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "official-secret")
    monkeypatch.delenv("BOOK_AUDIT_KEY", raising=False)
    assert resolve_key({"base_url": "https://custom.example/v1"}) is None


def test_custom_endpoint_can_explicitly_reuse_named_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "custom-secret")
    cfg = {"base_url": "https://custom.example/v1", "key_env": "DEEPSEEK_API_KEY",
           "workers": 1, "rpm": 1, "retries": 0,
           "models": {stage: "model" for stage in ("text", "vision", "structure", "comparison", "judge")},
           "prices": {}}
    validate(cfg)
    assert resolve_key(cfg) == "custom-secret"


def test_custom_endpoint_requires_https():
    with pytest.raises(ValueError, match="HTTPS"):
        validate({"base_url": "http://custom.example/v1", "key_env": "BOOK_AUDIT_KEY"})


def test_top_level_model_fills_stages_and_preserves_overrides():
    cfg = {"base_url": "https://custom.example/v1", "key_env": "BOOK_AUDIT_KEY",
           "model": "default-model", "workers": 1, "rpm": 1, "retries": 0,
           "models": {"judge": "judge-model"}, "prices": {}}
    validate(cfg)
    assert cfg["models"]["text"] == "default-model"
    assert cfg["models"]["judge"] == "judge-model"


def test_environment_can_override_model(monkeypatch):
    snapshot = {"base_url": "https://api.deepseek.com", "workers": 1, "rpm": 1, "retries": 0,
                "models": {stage: "model" for stage in ("text", "vision", "structure", "comparison", "judge")},
                "prices": {}}
    monkeypatch.setenv("BOOK_AUDIT_MODEL", "override-model")
    cfg = effective_config(snapshot)
    assert cfg["model"] == "override-model"
    assert all(value == "override-model" for value in cfg["models"].values())


def test_environment_can_override_endpoint_and_key_name(monkeypatch):
    snapshot = {"base_url": "https://api.deepseek.com", "workers": 1, "rpm": 1, "retries": 0,
                "models": {stage: "model" for stage in ("text", "vision", "structure", "comparison", "judge")},
                "prices": {}}
    monkeypatch.setenv("BOOK_AUDIT_BASE_URL", "https://custom.example/v1")
    monkeypatch.setenv("BOOK_AUDIT_KEY_ENV", "DEEPSEEK_API_KEY")
    cfg = effective_config(snapshot)
    assert cfg["base_url"] == "https://custom.example/v1"
    assert cfg["key_env"] == "DEEPSEEK_API_KEY"
    assert snapshot["base_url"] == "https://api.deepseek.com"
