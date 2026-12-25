"""Tests offline de enrutamiento de modelos por rol (`config/models.yaml`)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from src.config import (
    ModelConfigError,
    ModelsConfig,
    Settings,
    load_models_config,
    load_role_provider_chains,
    parse_models_yaml,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_YAML = REPO_ROOT / "config" / "models.yaml"


def test_load_models_config_reads_versioned_roles_and_node_roles() -> None:
    config = load_models_config(MODELS_YAML)
    assert isinstance(config, ModelsConfig)
    assert [(r.provider, r.model) for r in config.roles["bulk"]] == [
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.1-flash-lite"),
        ("groq", "openai/gpt-oss-120b"),
        ("openrouter", "z-ai/glm-5.3:free"),
    ]
    assert [(r.provider, r.model) for r in config.roles["critical"]] == [
        ("gemini", "gemini-4-hydrogen"),
        ("gemini", "gemini-3.8-flash"),
        ("gemini", "gemini-helium"),
        ("groq", "openai/gpt-oss-120b"),
        ("gemini", "gemini-3.5-flash-lite"),
        ("openrouter", "z-ai/glm-5.3:free"),
    ]
    assert config.node_roles == {
        "triage_news": "bulk",
        "fundamental_analyst": "bulk",
        "debate_bull": "bulk",
        "debate_bear": "critical",
        "manager": "critical",
    }
    raw = MODELS_YAML.read_text(encoding="utf-8")
    assert "API_KEY" not in raw
    assert "api_key" not in raw
    assert "http://" not in raw and "https://" not in raw


def test_resolve_role_omits_missing_api_key_with_clean_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "gemini-secret-test-12345"
    settings = Settings.from_env(
        env={
            "GEMINI_API_KEY": secret,
            "GEMINI_MODEL": "legacy-model-must-not-win",
        }
    )
    config = load_models_config(MODELS_YAML)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.config"):
        providers = settings.resolve_role_providers(config, "bulk")

    assert [(p.name, p.model) for p in providers] == [
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.1-flash-lite"),
    ]
    messages = [record.getMessage() for record in caplog.records]
    assert any("groq" in m and "bulk" in m and "API key" in m for m in messages)
    assert any("openrouter" in m and "bulk" in m and "API key" in m for m in messages)
    assert all(secret not in m for m in messages)
    assert secret not in repr(providers)


def test_resolve_role_without_any_available_provider_raises_clear_error() -> None:
    settings = Settings.from_env(env={})
    config = load_models_config(MODELS_YAML)
    with pytest.raises(ModelConfigError) as excinfo:
        settings.resolve_role_providers(config, "critical")
    message = str(excinfo.value)
    assert "critical" in message
    assert "sin proveedores" in message


def test_resolve_unknown_role_raises_clear_error() -> None:
    settings = Settings.from_env(env={"GEMINI_API_KEY": "key-test-12345"})
    config = load_models_config(MODELS_YAML)
    with pytest.raises(ModelConfigError) as excinfo:
        settings.resolve_role_providers(config, "inexistente")
    assert "inexistente" in str(excinfo.value)


def test_yaml_precedence_beats_legacy_env_models_but_legacy_stays_compatible() -> None:
    settings = Settings.from_env(
        env={
            "GEMINI_API_KEY": "gemini-key-test-12345",
            "GROQ_API_KEY": "groq-key-test-12345",
            "OPENROUTER_API_KEY": "openrouter-key-test-12345",
            "GEMINI_MODEL": "legacy-gemini-model",
            "GROQ_MODEL": "legacy-groq-model",
            "OPENROUTER_MODEL": "legacy-openrouter-model",
        }
    )

    # Compatibilidad legacy intacta para quien construya sin YAML.
    legacy = settings.configured_llm_providers()
    assert [p.model for p in legacy] == [
        "legacy-gemini-model",
        "legacy-groq-model",
        "legacy-openrouter-model",
    ]

    # Con YAML presente, las cadenas por rol salen exclusivamente del YAML.
    chains = load_role_provider_chains(settings, MODELS_YAML)
    assert chains is not None
    assert [p.model for p in chains["bulk"]] == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "openai/gpt-oss-120b",
        "z-ai/glm-5.3:free",
    ]
    assert [p.model for p in chains["critical"]] == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-helium",
        "openai/gpt-oss-120b",
        "gemini-3.5-flash-lite",
        "z-ai/glm-5.3:free",
    ]
    all_models = {p.model for chain in chains.values() for p in chain}
    assert "legacy-gemini-model" not in all_models
    assert "legacy-groq-model" not in all_models
    assert "legacy-openrouter-model" not in all_models


def test_load_role_provider_chains_returns_none_when_yaml_missing(tmp_path: Path) -> None:
    settings = Settings.from_env(env={})
    assert load_role_provider_chains(settings, tmp_path / "missing.yaml") is None


def test_parse_models_yaml_rejects_unknown_node_role() -> None:
    text = """
roles:
  bulk:
    - provider: gemini
      model: test-model
node_roles:
  manager: critical
"""
    with pytest.raises(ValueError):
        parse_models_yaml(text)


def test_models_yaml_defaults_empty_risk_free_rate_by_currency() -> None:
    config = load_models_config(MODELS_YAML)
    assert config.risk_free_rate_by_currency == {}


def test_models_config_normalizes_and_validates_risk_free_rate_by_currency() -> None:
    base = "roles:\n  bulk:\n    - provider: gemini\n      model: test-model\n"
    assert parse_models_yaml(base).risk_free_rate_by_currency == {}
    assert (
        parse_models_yaml(base + "risk_free_rate_by_currency: null\n")
        .risk_free_rate_by_currency
        == {}
    )
    config = parse_models_yaml(
        base + "risk_free_rate_by_currency:\n  eur: 2.75\n"
    )
    assert config.risk_free_rate_by_currency == {"EUR": 2.75}
    for bad in ("{EUR: -0.1}", "{EUR: true}", "{EUR: 'abc'}", "{'': 1.0}"):
        with pytest.raises(ValueError):
            parse_models_yaml(base + f"risk_free_rate_by_currency: {bad}\n")
