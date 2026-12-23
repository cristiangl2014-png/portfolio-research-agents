"""Tests unitarios de src/config.py (100% offline)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import (
    PortfolioConfig,
    Settings,
    load_portfolio_config,
    load_settings,
    parse_portfolio_yaml,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_YAML = REPO_ROOT / "config" / "portfolio.example.yaml"


def _base_yaml(positions_yaml: str, cadence_yaml: str = "") -> str:
    return f"""
portfolio:
  name: "Cartera Test"
  max_debate_rounds: 2
cadence:
  daily:
    enabled: true
    use_llm: false
    price_move_alert_pct: 5.0
    drawdown_52w_alert_pct: 20.0
  weekly:
    enabled: true
    use_llm: false
  quarterly:
    enabled: true
    use_llm: true
    trigger_on_new_filing: true
{cadence_yaml}
positions:
{positions_yaml}
alerts:
  telegram_enabled: true
  send_on_data_errors: true
  send_heartbeat_when_no_alerts: false
"""


def _position(ticker: str, weight: float, asset_type: str = "equity_us") -> str:
    return f"""
  - ticker: "{ticker}"
    name: "Placeholder"
    asset_type: "{asset_type}"
    region: "US"
    target_weight_pct: {weight}
    thesis_notes: "Tesis de prueba"
    invalidation_criteria:
      - "Criterio de prueba"
"""


# ---------------------------------------------------------------------------
# Cartera YAML
# ---------------------------------------------------------------------------
def test_example_yaml_is_valid_and_sums_100(caplog: pytest.LogCaptureFixture) -> None:
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.config"):
        config = load_portfolio_config(EXAMPLE_YAML)

    assert isinstance(config, PortfolioConfig)
    assert config.total_weight_pct == pytest.approx(100.0)
    assert [p.ticker for p in config.positions] == ["EXUS", "EXEU.DE", "EXETF.AS"]
    assert config.portfolio.max_debate_rounds == 2
    assert config.cadence.daily.enabled is True
    assert config.cadence.weekly.use_llm is False
    assert config.cadence.quarterly.trigger_on_new_filing is True
    assert config.alerts.telegram_enabled is True
    assert not [r for r in caplog.records if "target_weight_pct" in r.getMessage()]


def test_negative_weight_is_rejected() -> None:
    text = _base_yaml(_position("AAA", -1.0) + _position("BBB", 101.0))
    with pytest.raises(ValidationError):
        parse_portfolio_yaml(text)


def test_weight_sum_above_100_5_is_rejected() -> None:
    text = _base_yaml(_position("AAA", 60.0) + _position("BBB", 40.6))
    with pytest.raises(ValidationError) as excinfo:
        parse_portfolio_yaml(text)
    assert "100.5" in str(excinfo.value)


def test_weight_sum_at_100_5_tolerance_is_accepted_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    text = _base_yaml(_position("AAA", 60.0) + _position("BBB", 40.5))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.config"):
        config = parse_portfolio_yaml(text)
    assert config.total_weight_pct == pytest.approx(100.5)
    assert any("100.50%" in r.getMessage() for r in caplog.records)


def test_weight_sum_not_100_warns(caplog: pytest.LogCaptureFixture) -> None:
    text = _base_yaml(_position("AAA", 60.0) + _position("BBB", 30.0))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.config"):
        config = parse_portfolio_yaml(text)
    assert config.total_weight_pct == pytest.approx(90.0)
    assert any("90.00%" in r.getMessage() for r in caplog.records)


def test_zero_weight_is_allowed() -> None:
    text = _base_yaml(_position("AAA", 100.0) + _position("BBB", 0.0))
    config = parse_portfolio_yaml(text)
    assert config.positions[1].target_weight_pct == 0.0


@pytest.mark.parametrize("bad_ticker", ['""', '"   "'])
def test_empty_or_blank_ticker_is_rejected(bad_ticker: str) -> None:
    text = _base_yaml(
        f"""
  - ticker: {bad_ticker}
    asset_type: "etf"
    target_weight_pct: 100.0
"""
    )
    with pytest.raises(ValidationError):
        parse_portfolio_yaml(text)


def test_missing_ticker_is_rejected() -> None:
    text = _base_yaml(
        """
  - asset_type: "etf"
    target_weight_pct: 100.0
"""
    )
    with pytest.raises(ValidationError):
        parse_portfolio_yaml(text)


def test_invalid_asset_type_is_rejected() -> None:
    text = _base_yaml(_position("AAA", 100.0, asset_type="crypto"))
    with pytest.raises(ValidationError):
        parse_portfolio_yaml(text)


def test_invalid_cadence_name_is_rejected() -> None:
    text = _base_yaml(
        _position("AAA", 100.0),
        cadence_yaml="  hourly:\n    enabled: true\n",
    )
    with pytest.raises(ValidationError):
        parse_portfolio_yaml(text)


def test_invalid_debate_rounds_is_rejected() -> None:
    text = _base_yaml(_position("AAA", 100.0))
    text = text.replace("max_debate_rounds: 2", "max_debate_rounds: 5")
    with pytest.raises(ValidationError):
        parse_portfolio_yaml(text)


def test_invalid_cadence_alert_threshold_is_rejected() -> None:
    text = _base_yaml(_position("AAA", 100.0))
    text = text.replace("price_move_alert_pct: 5.0", "price_move_alert_pct: -2")
    with pytest.raises(ValidationError):
        parse_portfolio_yaml(text)


def test_non_mapping_yaml_is_rejected() -> None:
    with pytest.raises(ValueError):
        parse_portfolio_yaml("- solo\n- lista\n")


def test_invalid_yaml_syntax_raises_value_error() -> None:
    with pytest.raises(ValueError):
        parse_portfolio_yaml("portfolio: [sin cerrar")


def test_empty_positions_is_rejected() -> None:
    text = _base_yaml("  []\n")
    with pytest.raises(ValidationError):
        parse_portfolio_yaml(text)


def test_load_portfolio_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_portfolio_config(tmp_path / "no_existe.yaml")


def test_load_portfolio_config_reads_utf8(tmp_path: Path) -> None:
    yaml_text = _base_yaml(_position("AAA", 100.0)).replace(
        "Tesis de prueba", "Tesis con acentos: inflación, € y años"
    )
    yaml_file = tmp_path / "cartera.yaml"
    yaml_file.write_text(yaml_text, encoding="utf-8")
    config = load_portfolio_config(yaml_file)
    assert "inflación" in config.positions[0].thesis_notes


# ---------------------------------------------------------------------------
# Settings desde entorno/.env
# ---------------------------------------------------------------------------
FULL_ENV = {
    "GEMINI_API_KEY": "gemini-secret-AAA-111",
    "GROQ_API_KEY": "groq-secret-BBB-222",
    "OPENROUTER_API_KEY": "openrouter-secret-CCC-333",
    "GEMINI_MODEL": "model-from-env-alpha",
    "GROQ_MODEL": "model-from-env-beta",
    "OPENROUTER_MODEL": "model-from-env-gamma",
    "FMP_API_KEY": "fmp-secret-DDD-444",
    "FINNHUB_API_KEY": "finnhub-secret-EEE-555",
    "TWELVE_DATA_API_KEY": "twelve-secret-FFF-666",
    "SEC_USER_AGENT": "ExampleUser example@example.com",
    "TELEGRAM_BOT_TOKEN": "123456:telegram-secret-GGG-777",
    "TELEGRAM_CHAT_ID": "-1009876543210",
}


def test_settings_from_env_mapping() -> None:
    settings = Settings.from_env(env=FULL_ENV)
    assert settings.gemini_api_key.get_secret_value() == FULL_ENV["GEMINI_API_KEY"]
    assert settings.groq_api_key.get_secret_value() == FULL_ENV["GROQ_API_KEY"]
    assert (
        settings.openrouter_api_key.get_secret_value()
        == FULL_ENV["OPENROUTER_API_KEY"]
    )
    assert settings.gemini_model == "model-from-env-alpha"
    assert settings.groq_model == "model-from-env-beta"
    assert settings.openrouter_model == "model-from-env-gamma"
    assert settings.fmp_api_key.get_secret_value() == FULL_ENV["FMP_API_KEY"]
    assert settings.finnhub_api_key.get_secret_value() == FULL_ENV["FINNHUB_API_KEY"]
    assert (
        settings.twelve_data_api_key.get_secret_value()
        == FULL_ENV["TWELVE_DATA_API_KEY"]
    )
    assert settings.sec_user_agent == "ExampleUser example@example.com"
    assert (
        settings.telegram_bot_token.get_secret_value()
        == FULL_ENV["TELEGRAM_BOT_TOKEN"]
    )
    assert settings.telegram_chat_id.get_secret_value() == "-1009876543210"
    assert settings.has_telegram_config is True


def test_settings_defaults_do_not_hardcode_models_or_secrets() -> None:
    settings = Settings.from_env(env={})
    assert settings.gemini_model is None
    assert settings.groq_model is None
    assert settings.openrouter_model is None
    assert settings.gemini_api_key.get_secret_value() == ""
    assert settings.telegram_bot_token.get_secret_value() == ""
    assert settings.has_telegram_config is False
    assert settings.configured_llm_providers() == []


def test_secrets_are_masked_in_str_repr_and_dump() -> None:
    settings = Settings.from_env(env=FULL_ENV)
    rendered = "\n".join(
        [
            str(settings),
            repr(settings),
            settings.model_dump_json(),
            str(settings.configured_llm_providers()),
            repr(settings.configured_llm_providers()),
        ]
    )
    for secret_name in (
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
        "FMP_API_KEY",
        "FINNHUB_API_KEY",
        "TWELVE_DATA_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
    ):
        assert FULL_ENV[secret_name] not in rendered
    assert "**********" in rendered
    # Los IDs de modelo no son secretos: se leen del entorno y se muestran.
    assert "model-from-env-alpha" in repr(settings)


def test_blank_optional_values_become_none_and_empty_secret() -> None:
    settings = Settings.from_env(
        env={
            "GEMINI_MODEL": "   ",
            "GROQ_MODEL": "",
            "SEC_USER_AGENT": "  ",
            "GEMINI_API_KEY": "   ",
        }
    )
    assert settings.gemini_model is None
    assert settings.groq_model is None
    assert settings.sec_user_agent is None
    assert settings.gemini_api_key.get_secret_value() == ""


def test_settings_from_env_file_and_os_environ_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=file-gemini-key-999",
                "GEMINI_MODEL=model-from-file",
                "GROQ_MODEL=model-groq-file",
                "TELEGRAM_CHAT_ID=file-chat-001",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    for name in FULL_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "os-gemini-key-000")

    settings = load_settings(env_file=env_file)
    assert settings.gemini_api_key.get_secret_value() == "os-gemini-key-000"
    assert settings.gemini_model == "model-from-file"
    assert settings.groq_model == "model-groq-file"
    assert settings.telegram_chat_id.get_secret_value() == "file-chat-001"


def test_settings_from_env_mapping_is_isolated_from_os_environ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "os-leak-key")
    monkeypatch.setenv("FMP_API_KEY", "os-leak-fmp")
    settings = Settings.from_env(env={"GEMINI_MODEL": "model-only"})
    assert settings.gemini_api_key.get_secret_value() == ""
    assert settings.fmp_api_key.get_secret_value() == ""
    assert settings.gemini_model == "model-only"


def test_missing_explicit_env_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Settings.from_env(tmp_path / "no-existe.env")


def test_secret_values_lists_only_non_empty() -> None:
    settings = Settings.from_env(
        env={
            "GEMINI_API_KEY": "gemini-secret-AAA-111",
            "TELEGRAM_BOT_TOKEN": "123456:telegram-secret-GGG-777",
        }
    )
    values = settings.secret_values()
    assert set(values) == {
        "gemini-secret-AAA-111",
        "123456:telegram-secret-GGG-777",
    }


def test_configured_llm_providers_keeps_order_and_skips_incomplete(
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = {
        "GEMINI_API_KEY": "gemini-secret-AAA-111",
        "GEMINI_MODEL": "model-from-env-alpha",
        "GROQ_API_KEY": "groq-secret-BBB-222",
        # Falta GROQ_MODEL -> se omite Groq
        "OPENROUTER_API_KEY": "openrouter-secret-CCC-333",
        "OPENROUTER_MODEL": "model-from-env-gamma",
    }
    settings = Settings.from_env(env=env)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.config"):
        providers = settings.configured_llm_providers()

    assert [p.name for p in providers] == ["gemini", "openrouter"]
    assert [p.model for p in providers] == [
        "model-from-env-alpha",
        "model-from-env-gamma",
    ]
    assert any(
        "groq" in record.getMessage() and "omitido" in record.getMessage()
        for record in caplog.records
    )
    for secret in ("gemini-secret-AAA-111", "groq-secret-BBB-222", "openrouter-secret-CCC-333"):
        assert all(secret not in record.getMessage() for record in caplog.records)
        assert secret not in str(providers)


def test_provider_with_key_but_no_model_and_vice_versa_are_omitted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings.from_env(
        env={
            "GEMINI_API_KEY": "gemini-secret-AAA-111",
            "GROQ_MODEL": "model-from-env-beta",
        }
    )
    with caplog.at_level(logging.WARNING, logger="src.config"):
        assert settings.configured_llm_providers() == []
    messages = [record.getMessage() for record in caplog.records]
    assert any("gemini" in m and "modelo" in m for m in messages)
    assert any("groq" in m and "API key" in m for m in messages)
    assert any("openrouter" in m for m in messages)


def test_settings_accepts_python_field_names_too() -> None:
    settings = Settings(gemini_api_key="gemini-secret-direct", gemini_model="model-direct")
    assert settings.gemini_api_key.get_secret_value() == "gemini-secret-direct"
    assert settings.gemini_model == "model-direct"
