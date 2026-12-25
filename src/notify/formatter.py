"""Formateo seguro de payloads a mensajes Telegram HTML (<= 4096 chars)."""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping
from typing import Any

TELEGRAM_MAX_MESSAGE_LENGTH = 4096
MAX_MESSAGE_LENGTH = TELEGRAM_MAX_MESSAGE_LENGTH
NA_VALUE = "N/A"
MIN_MESSAGE_LENGTH = 16

_TOKEN_RE = re.compile(
    r"<[^>]+>|&(?:#\d+|#x[0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]+);|[^<&]+|[<&]"
)
_TAG_RE = re.compile(r"<\s*(/?)\s*([A-Za-z][A-Za-z0-9-]*)([^>]*)>")
_VOID_TAGS = frozenset({"br", "hr", "img", "meta", "input", "link"})

_NOTIFICATION_CONSUMED_KEYS = frozenset(
    {
        "schema_version",
        "title",
        "run_mode",
        "generated_at",
        "messages",
        "warnings",
        "failed_tickers",
    }
)


def escape_html(value: Any) -> str:
    """Escapa ``<``, ``>`` y ``&`` para HTML de Telegram (escape simple)."""

    if value is None:
        return ""
    return html.escape(str(value), quote=False)


def _normalize_for_json(value: Any) -> Any:
    if value is None:
        return NA_VALUE
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return NA_VALUE
    if isinstance(value, Mapping):
        return {str(key): _normalize_for_json(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_normalize_for_json(item) for item in value]
    return value


def format_spanish_decimal(value: Any, decimals: int = 2) -> str:
    """Formatea un número finito con separador decimal español (coma).

    Usa punto para miles y coma para decimales (ej. ``460,21`` o
    ``-67,17``). Valores ausentes/no finitos se renderizan como ``"N/A"``.
    """

    if value is None or isinstance(value, bool):
        return NA_VALUE
    try:
        number = float(value)
    except (TypeError, ValueError):
        return NA_VALUE
    if not math.isfinite(number):
        return NA_VALUE
    if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0:
        return NA_VALUE
    raw = f"{number:,.{decimals}f}"
    return raw.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def format_spanish_pct(
    value: Any,
    decimals: int = 1,
    *,
    space: bool = True,
) -> str:
    """Formatea un porcentaje español (coma decimal y espacio antes de ``%``)."""

    text = format_spanish_decimal(value, decimals)
    if text == NA_VALUE:
        return NA_VALUE
    return f"{text} %" if space else f"{text}%"


def format_bullet_lines(
    items: Any,
    *,
    limit: int = 3,
    empty_text: str = "Ninguno",
) -> list[str]:
    """Devuelve bullets ``•`` escapados sin líneas en blanco intermedias."""

    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit debe ser un entero >= 0")
    if items is None:
        raw_items: list[Any] = []
    elif isinstance(items, str):
        raw_items = [items]
    elif isinstance(items, (list, tuple, set)):
        raw_items = list(items)
    else:
        raw_items = [items]
    rendered: list[str] = []
    for item in raw_items[:limit]:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            rendered.append(f"• {escape_html(text)}")
    return rendered or [f"• {escape_html(empty_text)}"]


def format_value(value: Any) -> str:
    """Renderiza un valor para Telegram HTML.

    ``None`` (y NaN/Inf) siempre se muestra explícitamente como ``"N/A"``;
    nunca se sustituye por ``0`` ni por el texto ``"None"``.
    """

    if value is None:
        return NA_VALUE
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return NA_VALUE
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return escape_html(value)
    if isinstance(value, Mapping):
        normalized = _normalize_for_json(value)
        try:
            dumped = json.dumps(
                normalized, ensure_ascii=False, sort_keys=True, default=str
            )
        except (TypeError, ValueError):
            dumped = str(normalized)
        return escape_html(dumped)
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if not items:
            return NA_VALUE
        return ", ".join(format_value(item) for item in items)
    return escape_html(value)


def _render_entry(key: str, value: Any, depth: int = 0) -> list[str]:
    indent = "  " * depth
    label = escape_html(key)

    if isinstance(value, Mapping):
        if not value:
            return [f"{indent}• <b>{label}</b>: {NA_VALUE}"]
        lines = [f"{indent}<b>{label}</b>"]
        for child_key, child_value in value.items():
            lines.extend(_render_entry(str(child_key), child_value, depth + 1))
        return lines

    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if not items:
            return [f"{indent}• <b>{label}</b>: {NA_VALUE}"]
        lines = [f"{indent}<b>{label}</b>"]
        child_indent = "  " * (depth + 1)
        for item in items:
            if isinstance(item, Mapping):
                if not item:
                    lines.append(f"{child_indent}• {NA_VALUE}")
                else:
                    for child_key, child_value in item.items():
                        lines.extend(
                            _render_entry(
                                str(child_key), child_value, depth + 1
                            )
                        )
            else:
                lines.append(f"{child_indent}• {format_value(item)}")
        return lines

    return [f"{indent}• <b>{label}</b>: {format_value(value)}"]


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _looks_like_notification(payload: Mapping[str, Any]) -> bool:
    return (
        "messages" in payload
        and isinstance(payload.get("messages"), (list, tuple))
        and any(
            key in payload
            for key in (
                "title",
                "run_mode",
                "generated_at",
                "schema_version",
                "warnings",
                "failed_tickers",
            )
        )
    )


def _render_notification(
    payload: Mapping[str, Any], title_override: Any = None
) -> str:
    blocks: list[str] = []

    has_title = title_override is not None or "title" in payload
    title_value = title_override if title_override is not None else payload.get("title")
    header_lines: list[str] = []
    if has_title:
        header_lines.append(f"<b>{format_value(title_value)}</b>")
    for key in ("run_mode", "generated_at"):
        if key in payload:
            header_lines.append(
                f"• <b>{escape_html(key)}</b>: {format_value(payload[key])}"
            )
    if header_lines:
        blocks.append("\n".join(header_lines))

    message_blocks: list[str] = []
    for message in _as_list(payload.get("messages")):
        if isinstance(message, str):
            message_blocks.append(escape_html(message))
        elif isinstance(message, Mapping):
            if not message:
                message_blocks.append(NA_VALUE)
            else:
                lines: list[str] = []
                for key, value in message.items():
                    lines.extend(_render_entry(str(key), value, 0))
                message_blocks.append("\n".join(lines))
        else:
            message_blocks.append(format_value(message))
    if message_blocks:
        blocks.extend(message_blocks)

    warnings = _as_list(payload.get("warnings"))
    if warnings:
        lines = ["<b>warnings</b>"]
        lines.extend(f"• {format_value(item)}" for item in warnings)
        blocks.append("\n".join(lines))

    failed = _as_list(payload.get("failed_tickers"))
    if failed:
        lines = ["<b>failed_tickers</b>"]
        lines.extend(f"• {format_value(item)}" for item in failed)
        blocks.append("\n".join(lines))

    extras = {
        key: value
        for key, value in payload.items()
        if key not in _NOTIFICATION_CONSUMED_KEYS
    }
    if extras:
        lines: list[str] = []
        for key, value in extras.items():
            lines.extend(_render_entry(str(key), value, 0))
        blocks.append("\n".join(lines))

    return "\n\n".join(block for block in blocks if block != "")


def _render_generic(
    payload: Mapping[str, Any], title_override: Any = None
) -> str:
    lines: list[str] = []
    skip_keys: set[str] = set()

    if title_override is not None:
        lines.append(f"<b>{format_value(title_override)}</b>")
        if "title" in payload:
            skip_keys.add("title")
    elif "title" in payload:
        lines.append(f"<b>{format_value(payload.get('title'))}</b>")
        skip_keys.add("title")

    for key, value in payload.items():
        if key in skip_keys:
            continue
        lines.extend(_render_entry(str(key), value, 0))

    return "\n".join(lines).strip("\n")


def _close_tags(stack: list[tuple[str, str]]) -> str:
    return "".join(f"</{name}>" for name, _ in reversed(stack))


def _open_tags(stack: list[tuple[str, str]]) -> str:
    return "".join(open_tag for _, open_tag in stack)


def _split_html_fragment(fragment: str, max_length: int) -> list[str]:
    tokens = _TOKEN_RE.findall(fragment)
    if not tokens:
        return []

    chunks: list[str] = []
    buf = ""
    buf_has_content = False
    stack: list[tuple[str, str]] = []
    index = 0

    def flush() -> None:
        nonlocal buf, buf_has_content
        if buf_has_content:
            chunks.append(buf + _close_tags(stack))
        buf = _open_tags(stack)
        buf_has_content = False

    while index < len(tokens):
        token = tokens[index]
        tag_match = _TAG_RE.fullmatch(token)
        is_entity = token.startswith("&") and token.endswith(";")

        if tag_match is not None:
            is_closing = tag_match.group(1) == "/"
            tag_name = tag_match.group(2).lower()
            attrs = tag_match.group(3)

            if is_closing:
                # Un cierre siempre cabe: al abrir se reservó su longitud.
                buf += token
                if stack and stack[-1][0] == tag_name:
                    stack.pop()
                index += 1
                continue

            is_void = tag_name in _VOID_TAGS or attrs.rstrip().endswith("/")
            if is_void:
                if len(buf) + len(token) + len(_close_tags(stack)) <= max_length:
                    buf += token
                    buf_has_content = True
                    index += 1
                    continue
                if buf_has_content:
                    flush()
                    continue
                if not buf_has_content and len(token) + len(_close_tags(stack)) > max_length:
                    raise ValueError(
                        "max_length es demasiado pequeño para mantener etiquetas HTML"
                    )
                buf += token
                buf_has_content = True
                index += 1
                continue

            new_stack = stack + [(tag_name, token)]
            if len(buf) + len(token) + len(_close_tags(new_stack)) <= max_length:
                buf += token
                stack = new_stack
                index += 1
                continue
            if buf_has_content:
                flush()
                continue
            raise ValueError(
                "max_length es demasiado pequeño para mantener etiquetas HTML"
            )

        # Texto plano o entidad HTML.
        available = max_length - len(buf) - len(_close_tags(stack))
        if len(token) <= available:
            buf += token
            buf_has_content = True
            index += 1
            continue

        if is_entity:
            if buf_has_content:
                flush()
                continue
            raise ValueError(
                "max_length es demasiado pequeño para mantener entidades HTML"
            )

        # Token de texto plano que no cabe completo: cortar de forma segura.
        if available <= 0:
            if buf_has_content:
                flush()
                continue
            raise ValueError(
                "max_length es demasiado pequeño para el contenido del mensaje"
            )

        prefix = token[:available]
        newline_pos = prefix.rfind("\n")
        if newline_pos > 0:
            take = newline_pos + 1
        else:
            space_pos = max(prefix.rfind(" "), prefix.rfind("\t"))
            take = space_pos + 1 if space_pos > 0 else available
        buf += token[:take]
        buf_has_content = True
        tokens[index] = token[take:]
        flush()

    if buf_has_content:
        chunks.append(buf + _close_tags(stack))
    return chunks


def split_html_message(
    text: str,
    max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH,
) -> list[str]:
    """Trocea HTML de Telegram respetando ``max_length``.

    - Nunca corta una etiqueta HTML ni una entidad (``&amp;``, ``&lt;``...).
    - Cierra las etiquetas abiertas al final de cada trozo y las reabre al
      inicio del siguiente para que cada mensaje sea HTML válido.
    - Prefiere saltos de línea y espacios como puntos de corte.
    """

    if not isinstance(text, str):
        raise TypeError("text debe ser str")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise ValueError("max_length debe ser un entero")
    if max_length < MIN_MESSAGE_LENGTH:
        raise ValueError(
            f"max_length debe ser >= {MIN_MESSAGE_LENGTH} caracteres"
        )
    if not text:
        return []
    if len(text) <= max_length:
        return [text]
    return _split_html_fragment(text, max_length)


# Alias corto para consumidores externos.
split_message = split_html_message


def format_payload(
    payload: Mapping[str, Any],
    max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH,
    *,
    title: Any = None,
) -> list[str]:
    """Convierte un payload ``dict`` en uno o más mensajes Telegram HTML.

    Soporta tanto el contrato ``NotificationPayload`` (``title``, ``messages``,
    ``warnings``, ``failed_tickers``) como diccionarios arbitrarios anidados.
    Devuelve una lista de trozos, cada uno ``<= max_length``.
    """

    if not isinstance(payload, Mapping):
        raise TypeError("payload debe ser un Mapping/dict")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise ValueError("max_length debe ser un entero")
    if max_length < MIN_MESSAGE_LENGTH:
        raise ValueError(
            f"max_length debe ser >= {MIN_MESSAGE_LENGTH} caracteres"
        )

    if _looks_like_notification(payload):
        rendered = _render_notification(payload, title)
    else:
        rendered = _render_generic(payload, title)

    if not rendered.strip():
        return []
    return split_html_message(rendered, max_length=max_length)


# Alias descriptivo usado por algunos consumidores.
format_telegram_messages = format_payload


__all__ = [
    "MAX_MESSAGE_LENGTH",
    "MIN_MESSAGE_LENGTH",
    "NA_VALUE",
    "TELEGRAM_MAX_MESSAGE_LENGTH",
    "escape_html",
    "format_bullet_lines",
    "format_payload",
    "format_spanish_decimal",
    "format_spanish_pct",
    "format_telegram_messages",
    "format_value",
    "split_html_message",
    "split_message",
]
