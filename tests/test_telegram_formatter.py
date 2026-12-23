"""Tests unitarios de src/notify/formatter.py (100% offline)."""

from __future__ import annotations

import html
import re

import pytest

from src.notify.formatter import (
    MAX_MESSAGE_LENGTH,
    NA_VALUE,
    TELEGRAM_MAX_MESSAGE_LENGTH,
    escape_html,
    format_payload,
    format_value,
    split_html_message,
)

_ALLOWED_TAGS = {"b", "i", "u", "code", "pre"}
_ALLOWED_ENTITIES = {"&amp;", "&lt;", "&gt;", "&quot;", "&#x27;"}
_ENTITY_OR_TAG_RE = re.compile(r"<[^>]*>|&[^;\s]*;|[<>&]")


def _assert_valid_telegram_html(chunk: str, max_length: int = MAX_MESSAGE_LENGTH) -> None:
    assert isinstance(chunk, str)
    assert 0 < len(chunk) <= max_length, f"chunk len={len(chunk)}"
    stack: list[str] = []
    for match in _ENTITY_OR_TAG_RE.finditer(chunk):
        token = match.group(0)
        if token.startswith("<"):
            tag_match = re.fullmatch(r"<(/?)([a-z]+)>", token)
            assert tag_match is not None, f"etiqueta rota o no permitida: {token!r}"
            name = tag_match.group(2)
            assert name in _ALLOWED_TAGS
            if tag_match.group(1) == "/":
                assert stack and stack[-1] == name, f"cierre desbalanceado: {token!r}"
                stack.pop()
            else:
                stack.append(name)
        elif token.startswith("&"):
            assert token in _ALLOWED_ENTITIES, f"entidad rota: {token!r}"
        else:
            raise AssertionError(f"carácter especial sin escapar: {token!r}")
    assert not stack, f"etiquetas sin cerrar: {stack}"


def _plain_text(chunk: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", chunk))


# ---------------------------------------------------------------------------
# Escape y valores
# ---------------------------------------------------------------------------
def test_escape_html_simple() -> None:
    assert escape_html("<b>Tom & Jerry</b>") == "&lt;b&gt;Tom &amp; Jerry&lt;/b&gt;"
    assert escape_html('comillas "dobles" y \'simples\'') == (
        "comillas \"dobles\" y 'simples'"
    )
    assert escape_html("") == ""
    assert escape_html(None) == ""


def test_format_value_none_is_na_never_zero_or_none_text() -> None:
    assert format_value(None) == "N/A"
    assert format_value(None) == NA_VALUE
    assert format_value(0) == "0"
    assert format_value(0.0) == "0.0"
    assert format_value(False) == "false"
    assert format_value(True) == "true"
    assert format_value(float("nan")) == "N/A"
    assert format_value(float("inf")) == "N/A"
    assert format_value("None") == "None"  # string literal explícito se respeta


def test_format_value_escapes_strings() -> None:
    assert format_value("a < b & c > d") == "a &lt; b &amp; c &gt; d"


def test_format_value_collections_handle_missing() -> None:
    assert format_value([1, None, "x<y"]) == "1, N/A, x&lt;y"
    assert format_value([]) == "N/A"
    assert format_value({"a": None}) == "{&quot;a&quot;: &quot;N/A&quot;}".replace(
        "&quot;", '"'
    )


# ---------------------------------------------------------------------------
# format_payload
# ---------------------------------------------------------------------------
def test_format_payload_nested_dict_renders_na_for_none() -> None:
    payload = {
        "title": "Snapshot <EXUS> & Cía",
        "ticker": "EXUS",
        "valuation": {
            "pe_ttm": None,
            "ev_to_ebitda": None,
            "fcf_yield_pct": 3.2,
        },
        "missing_fields": ["valuation.pe_ttm", "valuation.ev_to_ebitda"],
        "errors": [],
    }
    messages = format_payload(payload)
    assert len(messages) == 1
    msg = messages[0]
    _assert_valid_telegram_html(msg)

    assert "Snapshot &lt;EXUS&gt; &amp; Cía" in msg
    assert "pe_ttm</b>: N/A" in msg
    assert "ev_to_ebitda</b>: N/A" in msg
    assert "fcf_yield_pct</b>: 3.2" in msg
    assert "None" not in msg
    assert "• <b>errors</b>: N/A" in msg
    assert "valuation.pe_ttm" in msg


def test_format_payload_does_not_turn_none_into_zero() -> None:
    messages = format_payload({"revenue_ttm": None, "net_debt": None})
    joined = "\n".join(messages)
    _assert_valid_telegram_html(joined)
    assert joined.count("N/A") == 2
    assert "0" not in joined
    assert "None" not in joined


def test_format_payload_escapes_html_in_keys_and_values() -> None:
    payload = {"<script>alert(1)</script>": "<b>valor & malo</b>"}
    [msg] = format_payload(payload)
    _assert_valid_telegram_html(msg)
    assert "<script>" not in msg
    assert "<b>valor" not in msg
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in msg
    assert "&lt;b&gt;valor &amp; malo&lt;/b&gt;" in msg


def test_format_payload_notification_contract() -> None:
    payload = {
        "schema_version": "1.0",
        "run_mode": "weekly",
        "generated_at": "2026-12-23T00:00:00Z",
        "title": "Resumen Semanal & <Cartera>",
        "messages": [
            "Bloque 1: todo correcto.\nSegunda línea con <tag> & símbolos.",
            None,
        ],
        "warnings": ["Fuente FMP caída", None],
        "failed_tickers": ["EXEU.DE"],
    }
    messages = format_payload(payload)
    assert len(messages) >= 1
    for chunk in messages:
        _assert_valid_telegram_html(chunk)
    full = "\n".join(messages)
    assert "Resumen Semanal &amp; &lt;Cartera&gt;" in full
    assert "weekly" in full
    assert "2026-12-23T00:00:00Z" in full
    assert "Bloque 1: todo correcto." in full
    assert "&lt;tag&gt; &amp; símbolos." in full
    assert full.count("N/A") >= 2
    assert "Fuente FMP caída" in full
    assert "EXEU.DE" in full
    assert "None" not in full


def test_format_payload_notification_without_optional_sections() -> None:
    payload = {
        "schema_version": "1.0",
        "run_mode": "daily",
        "generated_at": "2026-12-23T00:00:00Z",
        "title": "Alerta diaria",
        "messages": ["Sin cambios"],
        "warnings": [],
        "failed_tickers": [],
    }
    [msg] = format_payload(payload)
    _assert_valid_telegram_html(msg)
    assert "<b>Alerta diaria</b>" in msg
    assert "Sin cambios" in msg
    assert "warnings" not in msg
    assert "failed_tickers" not in msg


def test_format_payload_empty_returns_empty_list() -> None:
    assert format_payload({}) == []


def test_format_payload_rejects_non_mapping() -> None:
    with pytest.raises(TypeError):
        format_payload(["no", "es", "dict"])  # type: ignore[arg-type]


def test_format_payload_title_override_and_none_title() -> None:
    [msg] = format_payload({"title": None, "x": 1}, title="Título <override>")
    _assert_valid_telegram_html(msg)
    assert msg.startswith("<b>Título &lt;override&gt;</b>")
    assert "title" not in msg.lower()

    [msg2] = format_payload({"title": None, "x": 1})
    _assert_valid_telegram_html(msg2)
    assert "<b>N/A</b>" in msg2


def test_format_payload_splits_long_payload_below_4096() -> None:
    blocks = [
        f"Bloque {i}: " + ("dato & <valor> " * 40) for i in range(20)
    ]
    payload = {
        "title": "Informe Trimestral Largo",
        "sections": {f"seccion_{i}": block for i, block in enumerate(blocks)},
    }
    messages = format_payload(payload)
    assert len(messages) > 1
    assert all(len(chunk) <= TELEGRAM_MAX_MESSAGE_LENGTH for chunk in messages)
    for chunk in messages:
        _assert_valid_telegram_html(chunk)
    # El texto completo debe conservarse (sin perder bloques ni caracteres).
    original_plain = "".join(_plain_text(chunk) for chunk in messages)
    assert "Informe Trimestral Largo" in original_plain
    for i in range(20):
        assert f"Bloque {i}:" in original_plain


def test_format_payload_long_single_value_respects_custom_limit() -> None:
    payload = {
        "title": "Título",
        "thesis": ("Tesis con & símbolos <raros> " * 200),
    }
    limit = 300
    messages = format_payload(payload, max_length=limit)
    assert len(messages) > 1
    assert all(len(chunk) <= limit for chunk in messages)
    for chunk in messages:
        _assert_valid_telegram_html(chunk, max_length=limit)
    combined_plain = "".join(_plain_text(chunk) for chunk in messages)
    expected_plain = (
        "Título\n"
        "• thesis: " + "Tesis con & símbolos <raros> " * 200
    )
    assert combined_plain == expected_plain


def test_format_payload_validation_of_max_length() -> None:
    assert MAX_MESSAGE_LENGTH == 4096
    assert TELEGRAM_MAX_MESSAGE_LENGTH == 4096
    with pytest.raises(ValueError):
        format_payload({"a": 1}, max_length=5)
    with pytest.raises(ValueError):
        format_payload({"a": 1}, max_length="100")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# split_html_message
# ---------------------------------------------------------------------------
def test_split_html_message_short_text_unchanged() -> None:
    assert split_html_message("<b>Hola</b>", max_length=100) == ["<b>Hola</b>"]
    assert split_html_message("", max_length=100) == []


def test_split_html_message_preserves_tags_and_entities() -> None:
    text = (
        "<b>Título &amp; &lt;resumen&gt;</b>\n"
        + " ".join(f"palabra{i}&amp;más" for i in range(80))
    )
    limit = 80
    chunks = split_html_message(text, max_length=limit)
    assert len(chunks) > 1
    for chunk in chunks:
        _assert_valid_telegram_html(chunk, max_length=limit)
    assert "".join(_plain_text(chunk) for chunk in chunks) == _plain_text(text)


def test_split_html_message_reopens_nested_tags() -> None:
    text = "<b>Negrita <i>cursiva " + ("contenido &amp; más " * 30) + "</i></b>"
    limit = 90
    chunks = split_html_message(text, max_length=limit)
    assert len(chunks) > 1
    for chunk in chunks:
        _assert_valid_telegram_html(chunk, max_length=limit)
    assert all(chunk.startswith("<b><i>") for chunk in chunks[1:])
    assert chunks[0].startswith("<b>Negrita <i>")
    assert all(chunk.endswith("</i></b>") for chunk in chunks)
    assert "".join(_plain_text(chunk) for chunk in chunks) == _plain_text(text)


def test_split_html_message_long_word_without_spaces() -> None:
    text = "<b>" + ("x" * 250) + "</b>"
    limit = 60
    chunks = split_html_message(text, max_length=limit)
    assert len(chunks) == 5
    for chunk in chunks:
        _assert_valid_telegram_html(chunk, max_length=limit)
    assert "".join(_plain_text(chunk) for chunk in chunks) == "x" * 250


def test_split_html_message_entities_never_split() -> None:
    text = "<b>" + ("&amp;" * 100) + "</b>"
    limit = 41
    chunks = split_html_message(text, max_length=limit)
    assert len(chunks) > 1
    for chunk in chunks:
        _assert_valid_telegram_html(chunk, max_length=limit)
        # Ningún fragmento de entidad rota tipo "&am" o "amp;".
        assert not re.search(r"&(?!amp;|lt;|gt;|quot;|#x27;)", chunk)
    assert "".join(_plain_text(chunk) for chunk in chunks) == "&" * 100


def test_split_html_message_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError):
        split_html_message("hola", max_length=0)
    with pytest.raises(ValueError):
        split_html_message("hola", max_length=8)
    with pytest.raises(ValueError):
        split_html_message("hola", max_length=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        split_html_message(None)  # type: ignore[arg-type]
