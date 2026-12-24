"""Herramienta manual de solo lectura para obtener ``TELEGRAM_CHAT_ID``.

Uso (desde la raíz del repositorio)::

    .\\.venv\\Scripts\\python.exe scripts\\check_telegram.py

Lee ``TELEGRAM_BOT_TOKEN`` desde ``.env`` (o ``os.environ``) mediante
``load_settings``; si no está definido lo pide con ``getpass``. Nunca imprime
ni registra el token, ni siquiera en excepciones. Llama a ``getMe`` y
``getUpdates`` de la Bot API y muestra los chats encontrados.
"""

from __future__ import annotations

import getpass
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402
from pydantic import SecretStr  # noqa: E402

from src.config import load_settings  # noqa: E402
from src.utils import redact_secrets  # noqa: E402

TELEGRAM_API_BASE = "https://api.telegram.org"
DEFAULT_TIMEOUT = 10.0
_UPDATE_MESSAGE_KEYS = (
    "message",
    "edited_message",
    "channel_post",
    "edited_channel_post",
    "my_chat_member",
    "chat_member",
    "chat_join_request",
)


class TelegramCheckError(RuntimeError):
    """Error de la comprobación de Telegram (nunca contiene el token)."""


def _raw_token(bot_token: str | SecretStr) -> str:
    if isinstance(bot_token, SecretStr):
        return bot_token.get_secret_value().strip()
    return str(bot_token or "").strip()


def _safe_json(response: httpx.Response) -> dict[str, Any] | None:
    try:
        data = response.json()
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _chat_name(chat: dict[str, Any]) -> str | None:
    title = chat.get("title")
    if isinstance(title, str) and title.strip():
        return title.strip()
    parts = [
        part.strip()
        for part in (chat.get("first_name"), chat.get("last_name"))
        if isinstance(part, str) and part.strip()
    ]
    if parts:
        return " ".join(parts)
    username = chat.get("username")
    if isinstance(username, str) and username.strip():
        return f"@{username.strip().lstrip('@')}"
    return None


def _extract_chats_from_updates(updates: list[Any]) -> list[dict[str, Any]]:
    chats: dict[str, dict[str, Any]] = {}
    for update in updates:
        if not isinstance(update, dict):
            continue
        candidates: list[dict[str, Any]] = []
        for key in _UPDATE_MESSAGE_KEYS:
            value = update.get(key)
            if isinstance(value, dict):
                candidates.append(value)
        callback = update.get("callback_query")
        if isinstance(callback, dict) and isinstance(callback.get("message"), dict):
            candidates.append(callback["message"])
        if isinstance(update.get("chat"), dict):
            direct: dict[str, Any] = {"chat": update["chat"]}
            if isinstance(update.get("date"), int):
                direct["date"] = update["date"]
            candidates.append(direct)

        for item in candidates:
            chat = item.get("chat")
            if not isinstance(chat, dict):
                continue
            chat_id = chat.get("id")
            if chat_id is None:
                continue
            raw_date = item.get("date")
            date_value = raw_date if isinstance(raw_date, int) else None
            key = str(chat_id)
            new_name = _chat_name(chat)
            new_username = chat.get("username")
            new_type = chat.get("type")
            existing = chats.get(key)
            if existing is None:
                chats[key] = {
                    "chat_id": key,
                    "type": new_type if isinstance(new_type, str) else None,
                    "name": new_name,
                    "username": (
                        new_username if isinstance(new_username, str) else None
                    ),
                    "date": date_value,
                }
            else:
                if date_value is not None and (
                    existing["date"] is None or date_value > existing["date"]
                ):
                    existing["date"] = date_value
                for field, value in (
                    ("type", new_type),
                    ("name", new_name),
                    ("username", new_username),
                ):
                    if existing.get(field) is None and isinstance(value, str):
                        existing[field] = value
    return list(chats.values())


def fetch_telegram_chat_ids(
    bot_token: str | SecretStr,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    client: httpx.Client | None = None,
    api_base: str = TELEGRAM_API_BASE,
) -> dict[str, Any]:
    """Consulta ``getMe`` y ``getUpdates`` y devuelve bot y chats encontrados.

    Resultado: ``{"bot_id", "bot_username", "bot_first_name", "chat_ids",
    "chats"}``; cada chat incluye ``chat_id`` (str), ``type``, ``name``,
    ``username`` y ``date`` (epoch). Acepta ``transport``/``client`` para
    pruebas offline. Cualquier error se lanza como ``TelegramCheckError`` con
    el token redactado.
    """

    token = _raw_token(bot_token)
    if not token:
        raise TelegramCheckError("TELEGRAM_BOT_TOKEN no configurado.")
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
        if timeout <= 0:
            raise ValueError("timeout debe ser > 0")
    if transport is not None and client is not None:
        raise ValueError("No se puede inyectar transport y client a la vez")

    base = api_base.rstrip("/")
    owns_client = client is None
    http_client = (
        client
        if client is not None
        else httpx.Client(timeout=timeout, transport=transport)
    )

    def redact(text: str) -> str:
        return redact_secrets(text, [token])

    def call(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{base}/bot{token}/{method}"
        try:
            response = http_client.get(url, params=params, timeout=timeout)
        except httpx.TimeoutException:
            raise TelegramCheckError(
                redact(f"Timeout al llamar a Telegram ({method}).")
            ) from None
        except httpx.HTTPError as exc:
            raise TelegramCheckError(
                redact(f"Error de red al llamar a Telegram ({method}): {exc}")
            ) from None
        status = response.status_code
        data = _safe_json(response)
        if not (200 <= status < 300):
            description: str | None = None
            if isinstance(data, dict) and data.get("description") is not None:
                description = redact(str(data.get("description")))
            if description is None:
                try:
                    body = response.text
                except Exception:  # pragma: no cover - cuerpo defensivo
                    body = ""
                description = redact(body[:300]) if body else f"HTTP {status}"
            raise TelegramCheckError(
                redact(f"Telegram API error {status} ({method}): {description}")
            )
        if data is None:
            raise TelegramCheckError(
                redact(
                    f"Respuesta inválida de Telegram en {method} (se esperaba JSON)."
                )
            )
        if data.get("ok") is not True:
            raw_desc = data.get("description")
            description = (
                redact(str(raw_desc)) if raw_desc is not None else "ok=false"
            )
            raise TelegramCheckError(
                redact(f"Telegram rechazó {method}: {description}")
            )
        return data

    try:
        me_payload = call("getMe")
        me = me_payload.get("result")
        if not isinstance(me, dict):
            raise TelegramCheckError(
                "Respuesta inválida de Telegram en getMe (falta result)."
            )
        updates_payload = call("getUpdates", params={"timeout": 0})
        updates = updates_payload.get("result")
        if not isinstance(updates, list):
            raise TelegramCheckError(
                "Respuesta inválida de Telegram en getUpdates "
                "(result no es una lista)."
            )
        chats = _extract_chats_from_updates(updates)
        return {
            "bot_id": me.get("id"),
            "bot_username": me.get("username"),
            "bot_first_name": me.get("first_name"),
            "chat_ids": [chat["chat_id"] for chat in chats],
            "chats": chats,
        }
    finally:
        if owns_client:
            http_client.close()


def _format_date(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return "N/A"
    try:
        return datetime.fromtimestamp(value, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    except (OverflowError, OSError, ValueError):
        return "N/A"


def format_report(result: dict[str, Any]) -> str:
    """Construye el informe legible (sin token) para consola."""

    username = result.get("bot_username")
    first_name = result.get("bot_first_name")
    bot_id = result.get("bot_id")
    has_username = isinstance(username, str) and bool(username.strip())
    bot_label = (
        f"@{username.strip().lstrip('@')}"
        if has_username
        else (str(first_name) if first_name else "bot sin username")
    )
    lines = [
        f"Bot: {bot_label}"
        + (f" (id={bot_id})" if bot_id is not None else "")
    ]
    chats = result.get("chats")
    if not isinstance(chats, list) or not chats:
        lines.append("No se encontraron chats en getUpdates.")
        target = bot_label if has_username else "el bot"
        lines.append(
            f"Abre Telegram, busca {target}, pulsa Start y envía \"hola\" "
            "al bot; después vuelve a ejecutar este script."
        )
        return "\n".join(lines)

    lines.append(f"Chats encontrados ({len(chats)}):")
    for chat in chats:
        if not isinstance(chat, dict):
            continue
        chat_id = chat.get("chat_id", "N/A")
        chat_type = chat.get("type") or "N/A"
        name = chat.get("name") or "N/A"
        chat_username = chat.get("username")
        user_part = (
            f" (@{chat_username.strip().lstrip('@')})"
            if isinstance(chat_username, str) and chat_username.strip()
            else ""
        )
        lines.append(
            f"- chat_id={chat_id} | tipo={chat_type} | nombre={name}"
            f"{user_part} | fecha={_format_date(chat.get('date'))}"
        )
    lines.append("")
    lines.append(
        "Copia el chat_id adecuado en tu .env como "
        "TELEGRAM_CHAT_ID=<chat_id>."
    )
    return "\n".join(lines)


def _load_token_from_env() -> str:
    env_candidates = [Path.cwd() / ".env", REPO_ROOT / ".env"]
    for env_path in env_candidates:
        if env_path.is_file():
            try:
                settings = load_settings(env_file=env_path)
            except Exception:
                return ""
            return settings.telegram_bot_token.get_secret_value().strip()
    try:
        settings = load_settings()
    except Exception:
        return ""
    return settings.telegram_bot_token.get_secret_value().strip()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in {"-h", "--help"}:
        print(
            "Uso: python scripts/check_telegram.py\n"
            "Lee TELEGRAM_BOT_TOKEN desde .env/os.environ o lo pide con getpass "
            "si falta, consulta getMe/getUpdates y muestra los chat.id "
            "disponibles."
        )
        return 0

    token = _load_token_from_env()
    if not token:
        try:
            token = getpass.getpass(
                "TELEGRAM_BOT_TOKEN (no se mostrará): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("No se proporcionó TELEGRAM_BOT_TOKEN.", file=sys.stderr)
            return 1
    if not token:
        print("TELEGRAM_BOT_TOKEN no configurado.", file=sys.stderr)
        return 1

    try:
        result = fetch_telegram_chat_ids(token, timeout=DEFAULT_TIMEOUT)
    except Exception as exc:
        print(
            f"Error: {redact_secrets(str(exc), [token])}",
            file=sys.stderr,
        )
        return 1
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_TIMEOUT",
    "TELEGRAM_API_BASE",
    "TelegramCheckError",
    "fetch_telegram_chat_ids",
    "format_report",
    "main",
]
