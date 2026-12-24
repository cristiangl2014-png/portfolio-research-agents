"""Utilidades comunes: escritura atómica y logging con redacción de secretos."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TextIO

from pydantic import SecretStr

# Nombres de variables de entorno que nunca deben aparecer en claro en logs.
SECRET_ENV_NAMES: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "FMP_API_KEY",
    "FINNHUB_API_KEY",
    "TWELVE_DATA_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
)

REDACTED = "***REDACTED***"
DEFAULT_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

# Longitud mínima para considerar un valor como secreto redactable. Evita
# sustituir cadenas vacías o de un solo carácter por todo el texto.
_MIN_SECRET_LENGTH = 3

# Patrones de respaldo para secretos embebidos en URLs/mensajes aunque el valor
# exacto no se haya registrado explícitamente.
_TELEGRAM_BOT_URL_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]+")
_BEARER_RE = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/-]+=*")
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api_key|apikey|api-key|token|access_token|secret|key)=)[^&\s\"']+"
)


def _raw_secret(value: str | SecretStr) -> str:
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    return str(value)


def redact_secrets(text: str, secrets: Iterable[str | SecretStr] = ()) -> str:
    """Sustituye valores secretos conocidos por ``***REDACTED***``.

    También redacta patrones comunes (token de bot de Telegram en URLs,
    cabeceras ``Bearer`` y parámetros de query tipo ``api_key=``) como defensa
    en profundidad. La función es idempotente y segura con valores vacíos.
    """

    if text is None:
        return ""
    result = str(text)

    values: set[str] = set()
    for secret in secrets:
        raw = _raw_secret(secret).strip()
        if len(raw) >= _MIN_SECRET_LENGTH:
            values.add(raw)

    # Primero los secretos más largos para evitar sustituciones parciales.
    for raw in sorted(values, key=len, reverse=True):
        result = result.replace(raw, REDACTED)

    result = _TELEGRAM_BOT_URL_RE.sub(f"bot{REDACTED}", result)
    result = _BEARER_RE.sub(rf"\1 {REDACTED}", result)
    result = _QUERY_SECRET_RE.sub(rf"\1{REDACTED}", result)
    return result


def collect_env_secrets(
    env: Mapping[str, str] | None = None,
    names: Iterable[str] = SECRET_ENV_NAMES,
) -> list[str]:
    """Devuelve los valores no vacíos de las variables de entorno secretas."""

    source = os.environ if env is None else env
    values: list[str] = []
    for name in names:
        raw = source.get(name)
        if raw:
            cleaned = str(raw).strip()
            if cleaned:
                values.append(cleaned)
    return values


class SecretRedactionFilter(logging.Filter):
    """Filtro de logging que redacta secretos en mensajes, args y trazas.

    Por defecto recoge los valores actuales de ``SECRET_ENV_NAMES`` desde
    ``os.environ`` (o desde el mapeo ``env`` inyectado) además de los secretos
    explícitos pasados en ``secrets``.
    """

    def __init__(
        self,
        name: str = "",
        *,
        secrets: Iterable[str | SecretStr] = (),
        env: Mapping[str, str] | None = None,
        env_names: Iterable[str] = SECRET_ENV_NAMES,
        include_env: bool = True,
    ) -> None:
        super().__init__(name)
        self._static_secrets = [_raw_secret(s).strip() for s in secrets]
        self._env = env
        self._env_names = tuple(env_names)
        self._include_env = include_env

    def _all_secrets(self) -> list[str]:
        values = [s for s in self._static_secrets if s]
        if self._include_env:
            values.extend(collect_env_secrets(self._env, self._env_names))
        return values

    def filter(self, record: logging.LogRecord) -> bool:
        secrets = self._all_secrets()
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - formateo defensivo
            message = str(record.msg)
        record.msg = redact_secrets(message, secrets)
        record.args = ()

        if record.exc_info:
            try:
                exc_text = logging.Formatter().formatException(record.exc_info)
            except Exception:  # pragma: no cover - formateo defensivo
                exc_text = str(record.exc_info)
            record.exc_text = redact_secrets(exc_text, secrets)
        if record.stack_info:
            record.stack_info = redact_secrets(record.stack_info, secrets)
        return True


# Alias corto por compatibilidad de uso.
RedactingFilter = SecretRedactionFilter


def configure_logging(
    level: int = logging.INFO,
    *,
    secrets: Iterable[str | SecretStr] = (),
    logger_name: str | None = None,
    stream: TextIO | None = None,
    fmt: str = DEFAULT_LOG_FORMAT,
    env: Mapping[str, str] | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configura un logger con el filtro de redacción aplicado a sus handlers."""

    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    if logger is not logging.getLogger():
        # Evita duplicar cada registro en el handler raíz cuando el logger
        # nombrado ya escribe en su propio StreamHandler.
        logger.propagate = False

    if force:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)

    if not logger.handlers:
        handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
        handler.setFormatter(logging.Formatter(fmt))
        logger.addHandler(handler)

    redaction_filter = SecretRedactionFilter(secrets=secrets, env=env)
    for handler in logger.handlers:
        if not any(isinstance(f, SecretRedactionFilter) for f in handler.filters):
            handler.addFilter(redaction_filter)
    if not any(isinstance(f, SecretRedactionFilter) for f in logger.filters):
        logger.addFilter(redaction_filter)
    return logger


def get_logger(
    name: str,
    *,
    level: int | None = None,
    secrets: Iterable[str | SecretStr] = (),
    env: Mapping[str, str] | None = None,
) -> logging.Logger:
    """Devuelve un logger con filtro de redacción (sin duplicar handlers)."""

    logger = configure_logging(
        level if level is not None else logging.INFO,
        secrets=secrets,
        logger_name=name,
        env=env,
    )
    return logger


def atomic_write_text(
    path: Path | str,
    content: str,
    *,
    encoding: str = "utf-8",
) -> Path:
    """Escribe texto de forma atómica (temporal en el mismo directorio + replace)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def atomic_write_json(
    path: Path | str,
    data: Any,
    *,
    indent: int | None = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    encoding: str = "utf-8",
) -> Path:
    """Serializa ``data`` a JSON UTF-8 y lo persiste atómicamente.

    La serialización se hace antes de abrir el archivo temporal para que un
    error de tipo/JSON no deje residuos ni altere el archivo previo.
    """

    content = json.dumps(
        data,
        indent=indent,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
    )
    if not content.endswith("\n"):
        content += "\n"
    return atomic_write_text(path, content, encoding=encoding)


def atomic_write_bytes(
    path: Path | str,
    data: bytes,
) -> Path:
    """Escribe bytes de forma atómica (temporal en el mismo directorio + replace)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def read_json(path: Path | str) -> Any:
    """Lee un JSON UTF-8 desde disco."""

    return json.loads(Path(path).read_text(encoding="utf-8"))
