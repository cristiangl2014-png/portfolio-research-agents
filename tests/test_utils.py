"""Tests unitarios de src/utils.py (100% offline)."""

from __future__ import annotations

import io
import json
import logging
import sys
from pathlib import Path

import pytest
from pydantic import SecretStr

from src.utils import (
    REDACTED,
    SecretRedactionFilter,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    collect_env_secrets,
    configure_logging,
    get_logger,
    read_json,
    redact_secrets,
)


# ---------------------------------------------------------------------------
# Escritura atómica
# ---------------------------------------------------------------------------
def test_atomic_write_text_creates_parents_and_writes_utf8(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "dir" / "nota.txt"
    content = "Línea 1: inflación €\nLínea 2: años y datos 🚀\n"
    result = atomic_write_text(target, content)
    assert result == target
    assert target.read_text(encoding="utf-8") == content
    assert list(target.parent.iterdir()) == [target]


def test_atomic_write_text_overwrites_and_leaves_no_temps(tmp_path: Path) -> None:
    target = tmp_path / "dato.txt"
    atomic_write_text(target, "viejo")
    atomic_write_text(target, "nuevo")
    assert target.read_text(encoding="utf-8") == "nuevo"
    assert [p.name for p in tmp_path.iterdir()] == ["dato.txt"]


def test_atomic_write_json_roundtrip_utf8(tmp_path: Path) -> None:
    target = tmp_path / "memoria" / "ticker.json"
    data = {
        "ticker": "EXUS",
        "tesis": "Inflación y márgenes",
        "valuation": {"ev_to_ebitda": None},
        "weights": [40.0, 25.0, 35.0],
    }
    atomic_write_json(target, data)
    raw = target.read_text(encoding="utf-8")
    assert "Inflación" in raw  # ensure_ascii=False
    assert raw.endswith("\n")
    assert json.loads(raw) == data
    assert read_json(target) == data
    assert [p.name for p in target.parent.iterdir()] == ["ticker.json"]


def test_atomic_write_json_is_pretty_by_default(tmp_path: Path) -> None:
    target = tmp_path / "pretty.json"
    atomic_write_json(target, {"a": 1, "b": {"c": None}})
    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 1
    assert lines[1].startswith("  ")


def test_atomic_write_json_failure_preserves_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "estado.json"
    atomic_write_json(target, {"ok": True})
    with pytest.raises(TypeError):
        atomic_write_json(target, {"invalido": object()})
    assert read_json(target) == {"ok": True}
    assert [p.name for p in tmp_path.iterdir()] == ["estado.json"]


def test_atomic_write_failure_on_replace_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "roto.txt"
    atomic_write_text(target, "original")

    def _boom(src: object, dst: object) -> None:
        raise OSError("fallo simulado de replace")

    monkeypatch.setattr("src.utils.os.replace", _boom)
    with pytest.raises(OSError):
        atomic_write_text(target, "no debería persistir")

    assert target.read_text(encoding="utf-8") == "original"
    assert [p.name for p in tmp_path.iterdir()] == ["roto.txt"]


def test_atomic_write_bytes(tmp_path: Path) -> None:
    target = tmp_path / "bin" / "cache.bin"
    atomic_write_bytes(target, b"\x00\x01\xff")
    assert target.read_bytes() == b"\x00\x01\xff"
    assert [p.name for p in target.parent.iterdir()] == ["cache.bin"]


# ---------------------------------------------------------------------------
# Redacción de secretos
# ---------------------------------------------------------------------------
def test_redact_secrets_replaces_known_values_and_secretstr() -> None:
    text = (
        "key=gemini-secret-AAA-111 token=123456:telegram-secret-GGG-777 "
        "otra vez gemini-secret-AAA-111"
    )
    result = redact_secrets(
        text,
        ["gemini-secret-AAA-111", SecretStr("123456:telegram-secret-GGG-777")],
    )
    assert "gemini-secret-AAA-111" not in result
    assert "telegram-secret-GGG-777" not in result
    assert result.count(REDACTED) >= 3


def test_redact_secrets_ignores_empty_and_short_values() -> None:
    text = "texto normal con a y ab"
    assert redact_secrets(text, ["", "   ", "a", "ab", SecretStr("")]) == text


def test_redact_secrets_patterns_for_urls_and_bearer() -> None:
    text = (
        "POST https://api.telegram.org/bot987654:ABCdefGHIjkl-MNO_123/sendMessage "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc "
        "https://example.com/data?api_key=supersecretvalue&x=1"
    )
    result = redact_secrets(text)
    assert "987654:ABCdefGHIjkl-MNO_123" not in result
    assert "eyJhbGciOiJIUzI1NiJ9.abc" not in result
    assert "supersecretvalue" not in result
    assert REDACTED in result


def test_redact_secrets_is_idempotent() -> None:
    once = redact_secrets("token=super-secret-123456", ["super-secret-123456"])
    twice = redact_secrets(once, ["super-secret-123456"])
    assert once == twice


def test_collect_env_secrets_filters_empty_values() -> None:
    env = {
        "GEMINI_API_KEY": "gemini-secret-AAA-111",
        "GROQ_API_KEY": "",
        "FMP_API_KEY": "   ",
        "TELEGRAM_BOT_TOKEN": "123456:telegram-secret-GGG-777",
        "OTRA": "no-es-secreta",
    }
    values = collect_env_secrets(env)
    assert values == [
        "gemini-secret-AAA-111",
        "123456:telegram-secret-GGG-777",
    ]


def test_redaction_filter_redacts_message_args_and_exception() -> None:
    token = "123456:telegram-secret-GGG-777"
    api_key = "gemini-secret-AAA-111"
    filt = SecretRedactionFilter(secrets=[api_key], env={"TELEGRAM_BOT_TOKEN": token})

    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Fallo con key=%s url=https://api.telegram.org/bot%s/sendMessage",
        args=(api_key, token),
        exc_info=None,
    )
    assert filt.filter(record) is True
    rendered = record.getMessage()
    assert api_key not in rendered
    assert token not in rendered
    assert REDACTED in rendered

    try:
        raise RuntimeError(f"secreto {api_key} en excepción")
    except RuntimeError:
        import sys

        exc_record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=2,
            msg="Error inesperado",
            args=(),
            exc_info=sys.exc_info(),
        )
    assert filt.filter(exc_record) is True
    assert exc_record.exc_text is not None
    assert api_key not in exc_record.exc_text
    assert REDACTED in exc_record.exc_text


def test_configure_logging_writes_redacted_output_without_real_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = io.StringIO()
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret-AAA-111")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:telegram-secret-GGG-777")
    logger = configure_logging(
        level=logging.DEBUG,
        logger_name="test.redaction.configure",
        stream=stream,
        force=True,
    )
    logger.warning(
        "Clave %s y token %s",
        "gemini-secret-AAA-111",
        "123456:telegram-secret-GGG-777",
    )
    output = stream.getvalue()
    assert "gemini-secret-AAA-111" not in output
    assert "telegram-secret-GGG-777" not in output
    assert output.count(REDACTED) >= 2
    assert "Clave" in output


def test_get_logger_does_not_duplicate_handlers() -> None:
    logger = get_logger("test.redaction.getlogger")
    first = list(logger.handlers)
    logger2 = get_logger("test.redaction.getlogger")
    assert logger is logger2
    assert list(logger.handlers) == first
    assert len(first) == 1


def test_configure_logging_with_explicit_env_mapping() -> None:
    stream = io.StringIO()
    logger = configure_logging(
        logger_name="test.redaction.envmap",
        stream=stream,
        env={"FMP_API_KEY": "fmp-secret-DDD-444"},
        force=True,
    )
    logger.info("FMP=%s", "fmp-secret-DDD-444")
    output = stream.getvalue()
    assert "fmp-secret-DDD-444" not in output
    assert REDACTED in output


def test_get_logger_repeated_warning_emits_exactly_once_with_root_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    root = logging.getLogger()
    root_handler = logging.StreamHandler(stream)
    root.addHandler(root_handler)
    try:
        first = get_logger("test.redaction.dedup", level=logging.INFO)
        second = get_logger("test.redaction.dedup", level=logging.INFO)
        third = get_logger("test.redaction.dedup", level=logging.INFO)
        assert first is second is third
        assert first.propagate is False
        assert len(first.handlers) == 1
        first.warning("Aviso único de deduplicación")
        output = stream.getvalue()
        assert output.count("Aviso único de deduplicación") == 1
    finally:
        root.removeHandler(root_handler)
        root_handler.close()
