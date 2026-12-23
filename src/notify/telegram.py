"""Cliente síncrono mínimo de Telegram Bot API con reintentos y redacción."""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx
from pydantic import SecretStr

from src.utils import redact_secrets

logger = logging.getLogger(__name__)

DEFAULT_API_BASE = "https://api.telegram.org"
DEFAULT_TIMEOUT = 10.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE = 0.5
DEFAULT_BACKOFF_FACTOR = 2.0
DEFAULT_MAX_BACKOFF = 30.0


class TelegramError(RuntimeError):
    """Error base del notificador Telegram (siempre sin secretos)."""


class TelegramConfigError(TelegramError):
    """Falta configuración obligatoria (token o chat id)."""


class TelegramAPIError(TelegramError):
    """Respuesta de error de la Bot API (con metadatos no sensibles)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        description: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.description = description


def _raw(value: str | SecretStr | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, SecretStr):
        return value.get_secret_value().strip()
    return str(value).strip()


def _safe_json(response: httpx.Response) -> dict[str, Any] | None:
    try:
        data = response.json()
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


class TelegramClient:
    """Cliente síncrono para ``sendMessage`` de Telegram.

    - Timeout explícito en cada petición.
    - Reintentos con backoff exponencial ante HTTP 429 y 5xx (respeta
      ``retry_after`` del JSON de Telegram si está presente).
    - El token nunca aparece en ``repr``, logs ni excepciones.
    - ``dry_run=True`` devuelve el payload sin realizar llamadas de red.
    """

    def __init__(
        self,
        bot_token: str | SecretStr,
        chat_id: str | SecretStr | int | None = None,
        *,
        timeout: float | httpx.Timeout = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        max_backoff: float = DEFAULT_MAX_BACKOFF,
        jitter: float = 0.0,
        api_base: str = DEFAULT_API_BASE,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        dry_run: bool = False,
    ) -> None:
        if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
            if timeout <= 0:
                raise ValueError("timeout debe ser > 0")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries debe ser un entero >= 0")
        if backoff_base < 0 or backoff_factor <= 0 or max_backoff < 0 or jitter < 0:
            raise ValueError("parámetros de backoff inválidos")

        self._token = SecretStr(_raw(bot_token))
        self._chat_id = SecretStr(_raw(chat_id))
        self._timeout: float | httpx.Timeout = timeout
        self._max_retries = max_retries
        self._backoff_base = float(backoff_base)
        self._backoff_factor = float(backoff_factor)
        self._max_backoff = float(max_backoff)
        self._jitter = float(jitter)
        self._api_base = api_base.rstrip("/")
        self._sleep = sleeper
        self._dry_run = bool(dry_run)

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            self._client = httpx.Client(timeout=timeout, transport=transport)
            self._owns_client = True

    # ------------------------------------------------------------------
    # Representación segura
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            "TelegramClient("
            f"api_base={self._api_base!r}, timeout={self._timeout!r}, "
            f"max_retries={self._max_retries}, dry_run={self._dry_run}, "
            "bot_token=SecretStr('**********'), chat_id=SecretStr('**********'))"
        )

    __str__ = __repr__

    # ------------------------------------------------------------------
    # Utilidades internas
    # ------------------------------------------------------------------
    def _redact(self, text: str) -> str:
        secrets = [
            self._token.get_secret_value(),
            self._chat_id.get_secret_value(),
        ]
        return redact_secrets(text, secrets)

    def _require_token(self) -> str:
        token = self._token.get_secret_value()
        if not token:
            raise TelegramConfigError("TELEGRAM_BOT_TOKEN no configurado.")
        return token

    def _resolve_chat_id(
        self, override: str | SecretStr | int | None
    ) -> str:
        chat_id = _raw(override) if override is not None else self._chat_id.get_secret_value()
        if not chat_id:
            raise TelegramConfigError("TELEGRAM_CHAT_ID no configurado.")
        return chat_id

    def _backoff_delay(self, attempt: int) -> float:
        delay = self._backoff_base * (self._backoff_factor ** attempt)
        if self._max_backoff > 0:
            delay = min(delay, self._max_backoff)
        if self._jitter > 0:
            delay += random.uniform(0.0, self._jitter)
        return max(0.0, delay)

    @staticmethod
    def _extract_retry_after(
        response: httpx.Response, data: dict[str, Any] | None
    ) -> float | None:
        candidates: list[Any] = []
        if isinstance(data, dict):
            if "retry_after" in data:
                candidates.append(data.get("retry_after"))
            params = data.get("parameters")
            if isinstance(params, dict) and "retry_after" in params:
                candidates.append(params.get("retry_after"))
        try:
            header = response.headers.get("Retry-After")
        except Exception:  # pragma: no cover - cabeceras defensivas
            header = None
        if header is not None:
            candidates.append(header)

        for value in candidates:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number) and number >= 0:
                return number
        return None

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    @classmethod
    def from_settings(
        cls,
        settings: Any,
        **kwargs: Any,
    ) -> TelegramClient:
        """Crea el cliente a partir de ``src.config.Settings``."""

        return cls(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
            **kwargs,
        )

    def send_message(
        self,
        text: str,
        *,
        chat_id: str | SecretStr | int | None = None,
        parse_mode: str | None = "HTML",
        disable_web_page_preview: bool = True,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        """Envía un mensaje (o devuelve el payload si ``dry_run``).

        En modo real devuelve el JSON de respuesta de Telegram.
        En ``dry_run`` devuelve exactamente el payload que se habría enviado.
        """

        effective_dry_run = self._dry_run if dry_run is None else bool(dry_run)
        resolved_chat_id = self._resolve_chat_id(chat_id)

        payload: dict[str, Any] = {
            "chat_id": resolved_chat_id,
            "text": text,
            "disable_web_page_preview": bool(disable_web_page_preview),
        }
        if parse_mode is not None:
            payload["parse_mode"] = parse_mode

        if effective_dry_run:
            return payload

        token = self._require_token()
        # La URL solo vive en esta variable local; nunca se registra ni se
        # incluye en excepciones.
        url = f"{self._api_base}/bot{token}/sendMessage"
        total_attempts = self._max_retries + 1
        last_message = "Error desconocido de Telegram"
        last_status: int | None = None
        last_retry_after: float | None = None

        for attempt in range(total_attempts):
            response: httpx.Response | None = None
            transport_detail: str | None = None
            try:
                response = self._client.post(
                    url, json=payload, timeout=self._timeout
                )
            except httpx.TimeoutException as exc:
                transport_detail = self._redact(
                    f"Timeout de Telegram tras {self._timeout}: {exc}"
                )
            except httpx.HTTPError as exc:
                transport_detail = self._redact(
                    f"Error de transporte con Telegram: {exc}"
                )

            if transport_detail is not None:
                last_message = transport_detail
                if attempt < self._max_retries:
                    delay = self._backoff_delay(attempt)
                    logger.warning(
                        "Fallo transitorio de Telegram (intento %d/%d); "
                        "reintentando en %.2fs",
                        attempt + 1,
                        total_attempts,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise TelegramError(transport_detail)

            assert response is not None  # garantizado si no hubo excepción
            status = response.status_code
            data = _safe_json(response)

            if 200 <= status < 300:
                if data is None:
                    raise TelegramAPIError(
                        "Respuesta inválida de Telegram (se esperaba JSON).",
                        status_code=status,
                    )
                if data.get("ok") is False:
                    description = self._redact(
                        str(data.get("description") or "respuesta ok=false")
                    )
                    raise TelegramAPIError(
                        f"Telegram rechazó el mensaje: {description}",
                        status_code=status,
                        description=description,
                    )
                return data

            retry_after = self._extract_retry_after(response, data)
            description: str | None = None
            if isinstance(data, dict) and data.get("description") is not None:
                description = self._redact(str(data.get("description")))
            if description is None:
                body_text = ""
                try:
                    body_text = response.text
                except Exception:  # pragma: no cover - cuerpo defensivo
                    body_text = ""
                description = (
                    self._redact(body_text[:300])
                    if body_text
                    else f"HTTP {status}"
                )

            last_status = status
            last_retry_after = retry_after
            last_message = self._redact(
                f"Telegram API error {status}: {description}"
            )
            retryable = status == 429 or 500 <= status < 600

            if retryable and attempt < self._max_retries:
                if status == 429 and retry_after is not None:
                    delay = retry_after
                else:
                    delay = self._backoff_delay(attempt)
                logger.warning(
                    "Telegram respondió HTTP %d (intento %d/%d); "
                    "reintentando en %.2fs",
                    status,
                    attempt + 1,
                    total_attempts,
                    delay,
                )
                self._sleep(delay)
                continue

            raise TelegramAPIError(
                last_message,
                status_code=status,
                retry_after=retry_after,
                description=description,
            )

        # Inalcanzable salvo configuración extrema; se mantiene por seguridad.
        raise TelegramAPIError(
            last_message,
            status_code=last_status,
            retry_after=last_retry_after,
        )

    def send_messages(
        self,
        messages: Sequence[str],
        *,
        chat_id: str | SecretStr | int | None = None,
        parse_mode: str | None = "HTML",
        disable_web_page_preview: bool = True,
        dry_run: bool | None = None,
        delay_between: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Envía mensajes secuencialmente (nunca en paralelo)."""

        effective_dry_run = self._dry_run if dry_run is None else bool(dry_run)
        results: list[dict[str, Any]] = []
        for index, message in enumerate(messages):
            if index > 0 and delay_between > 0 and not effective_dry_run:
                self._sleep(delay_between)
            results.append(
                self.send_message(
                    message,
                    chat_id=chat_id,
                    parse_mode=parse_mode,
                    disable_web_page_preview=disable_web_page_preview,
                    dry_run=dry_run,
                )
            )
        return results

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> TelegramClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def send_telegram_message(
    text: str,
    *,
    bot_token: str | SecretStr,
    chat_id: str | SecretStr | int,
    dry_run: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Atajo funcional de un solo envío."""

    with TelegramClient(bot_token=bot_token, chat_id=chat_id, **kwargs) as client:
        return client.send_message(text, dry_run=dry_run)


__all__ = [
    "DEFAULT_API_BASE",
    "DEFAULT_BACKOFF_BASE",
    "DEFAULT_BACKOFF_FACTOR",
    "DEFAULT_MAX_BACKOFF",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TIMEOUT",
    "TelegramAPIError",
    "TelegramClient",
    "TelegramConfigError",
    "TelegramError",
    "send_telegram_message",
]
