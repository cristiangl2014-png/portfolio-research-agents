"""Cliente LLM síncrono sobre ``httpx`` con cadena de fallback y redacción.

- Sin SDKs externos ni IDs de modelo hardcodeados: los proveedores y modelos
  provienen de ``LLMProviderConfig`` (``Settings.configured_llm_providers()``).
- Ejecución estrictamente secuencial con ``min_interval_seconds`` configurable.
- Reintentos con backoff exponencial (+ jitter) ante HTTP 429 (respetando
  ``Retry-After`` en segundos), HTTP 5xx, timeouts y errores de transporte.
- Fallback automático en el orden recibido de proveedores.
- Ninguna API key aparece en excepciones, ``repr`` ni logs.
- ``transport``/``client``, ``sleeper`` y ``clock`` son inyectables para tests
  100% offline.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from src.config import (
    LLMProviderConfig,
    ModelsConfig,
    Settings,
    load_settings,
)
from src.utils import get_logger, redact_secrets

DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE = 0.5
DEFAULT_BACKOFF_FACTOR = 2.0
DEFAULT_MAX_BACKOFF = 30.0
DEFAULT_JITTER = 0.25
ERROR_BODY_SNIPPET_CHARS = 600

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"

_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_DAILY_QUOTA_LIMIT_ZERO_RE = re.compile(
    r"""limit["']?\s*:\s*0(?![\d.])""", re.IGNORECASE
)

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Error base del cliente LLM (siempre sin secretos)."""


class LLMConfigError(LLMError):
    """Configuración inválida o ausente (p. ej., sin proveedores)."""


class LLMProviderError(LLMError):
    """Fallo de un proveedor concreto (mensaje ya redactado)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        retry_after: float | None = None,
        daily_quota: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retry_after = retry_after
        self.daily_quota = daily_quota


class LLMAllProvidersError(LLMError):
    """Todos los proveedores de la cadena fallaron."""

    def __init__(
        self,
        message: str,
        *,
        errors: Sequence[LLMProviderError] = (),
    ) -> None:
        super().__init__(message)
        self.errors = tuple(errors)


class LLMResponse(BaseModel):
    """Respuesta normalizada de un proveedor LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    provider: str
    model: str
    usage: dict[str, int] | None = None


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"constante JSON no permitida: {value}")


def _json_candidates(text: str) -> list[str]:
    stripped = text.strip()
    candidates: list[str] = []
    if stripped:
        candidates.append(stripped)
    for match in _FENCED_BLOCK_RE.finditer(text):
        block = match.group(1).strip()
        if block and block not in candidates:
            candidates.append(block)
    if stripped:
        starts = [pos for pos in (stripped.find("{"), stripped.find("[")) if pos != -1]
        if starts:
            start = min(starts)
            end = max(stripped.rfind("}"), stripped.rfind("]"))
            if end > start:
                sub = stripped[start : end + 1]
                if sub not in candidates:
                    candidates.append(sub)
    return candidates


def _extract_json_value(text: str) -> Any:
    last_error: Exception | None = None
    for candidate in _json_candidates(text):
        try:
            return json.loads(candidate, parse_constant=_reject_json_constant)
        except (ValueError, TypeError) as exc:
            last_error = exc
    raise ValueError(f"JSON inválido: {last_error}")


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _is_daily_quota_exhausted(body: str) -> bool:
    """True si un cuerpo HTTP 429 evidencia cuota diaria agotada."""

    if not body:
        return False
    lower = body.lower()
    if "perday" in lower:
        return True
    return _DAILY_QUOTA_LIMIT_ZERO_RE.search(lower) is not None


class _RateLimiter:
    """Estado global de espaciado mínimo entre peticiones LLM secuenciales."""

    def __init__(
        self,
        min_interval_seconds: float = 0.0,
        *,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(float(min_interval_seconds)):
            raise ValueError("min_interval_seconds debe ser finito")
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds debe ser >= 0")
        self._min_interval_seconds = float(min_interval_seconds)
        self._sleep = sleeper
        self._clock = clock
        self._last_call_at: float | None = None

    @property
    def min_interval_seconds(self) -> float:
        return self._min_interval_seconds

    def wait(self) -> None:
        if self._min_interval_seconds > 0 and self._last_call_at is not None:
            elapsed = self._clock() - self._last_call_at
            remaining = self._min_interval_seconds - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_call_at = self._clock()


class LLMClient:
    """Cliente síncrono con fallback secuencial Gemini -> Groq -> OpenRouter.

    Los proveedores se reciben como ``LLMProviderConfig`` (o se obtienen de
    ``Settings.configured_llm_providers()``). Nunca se hardcodean IDs de
    modelo. El cliente es estrictamente secuencial y puede inyectarse con
    ``transport``/``client`` para pruebas offline.
    """

    def __init__(
        self,
        providers: Sequence[LLMProviderConfig] | None = None,
        *,
        settings: Settings | None = None,
        timeout: float | httpx.Timeout = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        max_backoff: float = DEFAULT_MAX_BACKOFF,
        jitter: float = DEFAULT_JITTER,
        min_interval_seconds: float = 0.0,
        openrouter_title: str | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rate_limiter: _RateLimiter | None = None,
        daily_quota_blocked: set[tuple[str, str]] | None = None,
    ) -> None:
        if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
            if not math.isfinite(float(timeout)) or float(timeout) <= 0:
                raise ValueError("timeout debe ser > 0")
        elif not isinstance(timeout, httpx.Timeout):
            raise ValueError("timeout debe ser numérico o httpx.Timeout")
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
        ):
            raise ValueError("max_retries debe ser un entero >= 0")
        for name, value in (
            ("backoff_base", backoff_base),
            ("backoff_factor", backoff_factor),
            ("max_backoff", max_backoff),
            ("jitter", jitter),
            ("min_interval_seconds", min_interval_seconds),
        ):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} debe ser finito")
        if backoff_base < 0 or backoff_factor <= 0 or max_backoff < 0 or jitter < 0:
            raise ValueError("parámetros de backoff inválidos")
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds debe ser >= 0")
        if transport is not None and client is not None:
            raise ValueError("No se puede inyectar transport y client a la vez")

        if providers is not None:
            resolved = list(providers)
        else:
            source_settings = settings if settings is not None else load_settings()
            resolved = source_settings.configured_llm_providers()
        for provider in resolved:
            if not isinstance(provider, LLMProviderConfig):
                raise TypeError("providers debe contener LLMProviderConfig")

        self._providers: tuple[LLMProviderConfig, ...] = tuple(resolved)
        self._secrets: list[str] = [
            provider.api_key.get_secret_value().strip()
            for provider in self._providers
            if provider.api_key.get_secret_value().strip()
        ]
        self._timeout: float | httpx.Timeout = timeout
        self._max_retries = max_retries
        self._backoff_base = float(backoff_base)
        self._backoff_factor = float(backoff_factor)
        self._max_backoff = float(max_backoff)
        self._jitter = float(jitter)
        self._min_interval_seconds = float(min_interval_seconds)
        self._openrouter_title = (
            openrouter_title.strip() if isinstance(openrouter_title, str) else ""
        )
        self._sleep = sleeper
        self._clock = clock
        self._rate_limiter = (
            rate_limiter
            if rate_limiter is not None
            else _RateLimiter(
                self._min_interval_seconds,
                sleeper=sleeper,
                clock=clock,
            )
        )
        self._daily_quota_blocked: set[tuple[str, str]] = (
            daily_quota_blocked if daily_quota_blocked is not None else set()
        )
        self._logger = get_logger(__name__, secrets=self._secrets)

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            self._client = httpx.Client(timeout=timeout, transport=transport)
            self._owns_client = True

    def __repr__(self) -> str:
        providers = ", ".join(
            f"{provider.name}:{provider.model}" for provider in self._providers
        )
        return (
            "LLMClient("
            f"providers=[{providers}], timeout={self._timeout!r}, "
            f"max_retries={self._max_retries}, "
            f"min_interval_seconds={self._min_interval_seconds})"
        )

    __str__ = __repr__

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Utilidades internas
    # ------------------------------------------------------------------
    def _redact(self, text: str) -> str:
        return redact_secrets(text, self._secrets)

    def _ensure_providers(self) -> None:
        if not self._providers:
            raise LLMConfigError(
                "No hay proveedores LLM configurados: define API keys y modelos "
                "(GEMINI_*, GROQ_*, OPENROUTER_*) en el entorno o .env."
            )

    @staticmethod
    def _validate_generation_args(temperature: float, max_tokens: int) -> None:
        if not math.isfinite(float(temperature)) or temperature < 0:
            raise ValueError("temperature debe ser un número finito >= 0")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise ValueError("max_tokens debe ser un entero > 0")
        if max_tokens <= 0:
            raise ValueError("max_tokens debe ser un entero > 0")

    def _backoff_delay(self, attempt: int) -> float:
        delay = self._backoff_base * (self._backoff_factor ** attempt)
        if self._max_backoff > 0:
            delay = min(delay, self._max_backoff)
        if self._jitter > 0:
            delay += random.uniform(0.0, self._jitter)
        return max(0.0, delay)

    def _respect_min_interval(self) -> None:
        self._rate_limiter.wait()

    @staticmethod
    def _retry_after_seconds(response: httpx.Response) -> float | None:
        header = response.headers.get("Retry-After")
        if header is None:
            return None
        try:
            value = float(header.strip())
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value < 0:
            return None
        return value

    @staticmethod
    def _safe_response_text(response: httpx.Response) -> str:
        try:
            return response.text
        except Exception:  # pragma: no cover - cuerpo defensivo
            return ""

    def _safe_snippet(self, response: httpx.Response) -> str:
        text = self._safe_response_text(response)
        if not text:
            return f"HTTP {response.status_code}"
        return self._redact(text)[:ERROR_BODY_SNIPPET_CHARS]

    @staticmethod
    def _gemini_empty_diagnostics(data: dict[str, Any]) -> str:
        """Resumen redactable de por qué Gemini devolvió texto vacío."""

        candidates = data.get("candidates")
        first = (
            candidates[0]
            if isinstance(candidates, list)
            and candidates
            and isinstance(candidates[0], dict)
            else {}
        )
        finish_reason = first.get("finishReason")
        block_reason = None
        prompt_feedback = data.get("promptFeedback")
        if isinstance(prompt_feedback, dict):
            block_reason = prompt_feedback.get("blockReason")
        if block_reason is None:
            block_reason = data.get("blockReason")
        usage_metadata = data.get("usageMetadata")
        usage_summary: dict[str, Any] = {}
        if isinstance(usage_metadata, dict):
            for key, value in usage_metadata.items():
                int_value = _int_or_none(value)
                if int_value is not None:
                    usage_summary[str(key)] = int_value
                elif isinstance(value, str):
                    usage_summary[str(key)] = value
        usage_text = (
            json.dumps(usage_summary, ensure_ascii=False, sort_keys=True)
            if usage_summary
            else "N/A"
        )
        return (
            f"finishReason={finish_reason if finish_reason is not None else 'N/A'}; "
            f"blockReason={block_reason if block_reason is not None else 'N/A'}; "
            f"usageMetadata={usage_text}"
        )

    def _build_request(
        self,
        provider: LLMProviderConfig,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        api_key = provider.api_key.get_secret_value().strip()
        if provider.name == "gemini":
            url = (
                f"{GEMINI_API_BASE}/models/{quote(provider.model, safe='')}"
                ":generateContent"
            )
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            }
            payload: dict[str, Any] = {
                "contents": [
                    {"role": "user", "parts": [{"text": user_prompt}]}
                ],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_tokens,
                },
            }
            if system_prompt:
                payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
            return url, headers, payload

        if provider.name == "groq":
            url = GROQ_CHAT_COMPLETIONS_URL
        elif provider.name == "openrouter":
            url = OPENROUTER_CHAT_COMPLETIONS_URL
        else:  # pragma: no cover - Literal ya restringe el nombre
            raise LLMConfigError(f"Proveedor LLM no soportado: {provider.name}")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        if provider.name == "openrouter" and self._openrouter_title:
            headers["X-Title"] = self._openrouter_title
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        payload = {
            "model": provider.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        return url, headers, payload


    def _parse_response(
        self,
        provider: LLMProviderConfig,
        response: httpx.Response,
    ) -> LLMResponse:
        try:
            data = response.json()
        except (ValueError, TypeError):
            raise LLMProviderError(
                self._redact(
                    f"Proveedor LLM '{provider.name}' devolvió una respuesta no JSON."
                ),
                provider=provider.name,
                status_code=response.status_code,
            ) from None
        if not isinstance(data, dict):
            raise LLMProviderError(
                self._redact(
                    f"Proveedor LLM '{provider.name}' devolvió un JSON no objeto."
                ),
                provider=provider.name,
                status_code=response.status_code,
            )

        text = ""
        usage: dict[str, int] | None = None
        if provider.name == "gemini":
            candidates = data.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                diagnostics = self._gemini_empty_diagnostics(data)
                raise LLMProviderError(
                    self._redact(
                        f"Proveedor LLM '{provider.name}' devolvió una respuesta "
                        f"sin candidatos. Diagnóstico Gemini: {diagnostics}"
                    ),
                    provider=provider.name,
                    status_code=response.status_code,
                )
            first = candidates[0]
            content = first.get("content") if isinstance(first, dict) else None
            parts = content.get("parts") if isinstance(content, dict) else None
            if not isinstance(parts, list):
                parts = []
            chunks: list[str] = []
            for part in parts:
                if not isinstance(part, dict) or part.get("thought") is True:
                    continue
                part_text = part.get("text")
                if isinstance(part_text, str):
                    chunks.append(part_text)
            text = "".join(chunks)
            raw_usage = data.get("usageMetadata")
            if isinstance(raw_usage, dict):
                mapped: dict[str, int] = {}
                for source_key, target_key in (
                    ("promptTokenCount", "prompt_tokens"),
                    ("candidatesTokenCount", "completion_tokens"),
                    ("totalTokenCount", "total_tokens"),
                ):
                    value = _int_or_none(raw_usage.get(source_key))
                    if value is not None:
                        mapped[target_key] = value
                usage = mapped or None
        else:
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise LLMProviderError(
                    self._redact(
                        f"Proveedor LLM '{provider.name}' devolvió una respuesta "
                        "sin choices."
                    ),
                    provider=provider.name,
                    status_code=response.status_code,
                )
            first_choice = choices[0]
            message = (
                first_choice.get("message")
                if isinstance(first_choice, dict)
                else None
            )
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                chunks = []
                for item in content:
                    if isinstance(item, dict):
                        item_text = item.get("text")
                        if isinstance(item_text, str):
                            chunks.append(item_text)
                text = "".join(chunks)
            raw_usage = data.get("usage")
            if isinstance(raw_usage, dict):
                mapped = {}
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    value = _int_or_none(raw_usage.get(key))
                    if value is not None:
                        mapped[key] = value
                usage = mapped or None

        if not text.strip():
            empty_detail = ""
            if provider.name == "gemini":
                empty_detail = (
                    " Diagnóstico Gemini: "
                    f"{self._gemini_empty_diagnostics(data)}"
                )
            raise LLMProviderError(
                self._redact(
                    f"Proveedor LLM '{provider.name}' devolvió texto vacío."
                    f"{empty_detail}"
                ),
                provider=provider.name,
                status_code=response.status_code,
            )
        return LLMResponse(
            text=text,
            provider=provider.name,
            model=provider.model,
            usage=usage,
        )

    def _complete_text(
        self,
        provider: LLMProviderConfig,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        url, headers, payload = self._build_request(
            provider,
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        total_attempts = self._max_retries + 1
        last_error: LLMProviderError | None = None
        for attempt in range(total_attempts):
            self._respect_min_interval()
            response: httpx.Response | None = None
            transport_detail: str | None = None
            try:
                response = self._client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self._timeout,
                )
            except httpx.TimeoutException as exc:
                transport_detail = self._redact(
                    f"timeout tras {self._timeout}: {exc}"
                )
            except httpx.HTTPError as exc:
                transport_detail = self._redact(f"error de transporte: {exc}")

            if transport_detail is not None:
                last_error = LLMProviderError(
                    self._redact(
                        f"Proveedor LLM '{provider.name}': {transport_detail}"
                    ),
                    provider=provider.name,
                )
                if attempt < self._max_retries:
                    delay = self._backoff_delay(attempt)
                    self._logger.warning(
                        "Proveedor LLM '%s': %s (intento %d/%d); "
                        "reintentando en %.2fs",
                        provider.name,
                        transport_detail,
                        attempt + 1,
                        total_attempts,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise last_error from None

            assert response is not None
            status = response.status_code
            if 200 <= status < 300:
                return self._parse_response(provider, response)

            safe_body = self._safe_response_text(response)
            daily_quota_exhausted = (
                status == 429 and _is_daily_quota_exhausted(safe_body)
            )
            detail = self._safe_snippet(response)
            retry_after = (
                self._retry_after_seconds(response) if status == 429 else None
            )
            last_error = LLMProviderError(
                self._redact(
                    f"Proveedor LLM '{provider.name}' respondió HTTP "
                    f"{status}: {detail}"
                ),
                provider=provider.name,
                status_code=status,
                retry_after=retry_after,
                daily_quota=daily_quota_exhausted,
            )
            if daily_quota_exhausted:
                pair = (provider.name, provider.model)
                already_marked = pair in self._daily_quota_blocked
                self._daily_quota_blocked.add(pair)
                if not already_marked:
                    self._logger.warning(
                        "Proveedor LLM '%s' (%s) respondió HTTP 429 con cuota "
                        "diaria agotada; se omite en esta sesión y se pasa al "
                        "siguiente proveedor de la cadena.",
                        provider.name,
                        provider.model,
                    )
                raise last_error from None
            retryable = status == 429 or 500 <= status < 600
            if retryable and attempt < self._max_retries:
                if status == 429 and retry_after is not None:
                    delay = retry_after
                else:
                    delay = self._backoff_delay(attempt)
                self._logger.warning(
                    "Proveedor LLM '%s' respondió HTTP %d (intento %d/%d); "
                    "reintentando en %.2fs",
                    provider.name,
                    status,
                    attempt + 1,
                    total_attempts,
                    delay,
                )
                self._sleep(delay)
                continue
            raise last_error from None

        if last_error is not None:  # pragma: no cover - defensivo
            raise last_error
        raise LLMProviderError(  # pragma: no cover - defensivo
            f"Proveedor LLM '{provider.name}' falló sin detalle.",
            provider=provider.name,
        )

    def _format_all_failed(self, errors: Sequence[LLMProviderError]) -> str:
        details = "; ".join(
            f"{error.provider or 'desconocido'}: {error}" for error in errors
        )
        return self._redact(f"Todos los proveedores LLM fallaron: {details}")

    def _build_repair_prompt(
        self,
        *,
        user_prompt: str,
        previous_text: str,
        error_message: str,
    ) -> str:
        safe_previous = self._redact(previous_text)
        return (
            f"{user_prompt}\n\n"
            "--- CORRECCIÓN REQUERIDA ---\n"
            "Tu respuesta anterior no pudo parsearse o validarse como el JSON "
            "solicitado.\n"
            f"Respuesta anterior:\n{safe_previous}\n\n"
            f"Error de validación:\n{error_message}\n\n"
            "Devuelve ÚNICAMENTE un JSON válido conforme al esquema pedido, "
            "sin texto adicional."
        )

    @staticmethod
    def _parse_and_validate(text: str, schema: type[T]) -> T:
        payload = _extract_json_value(text)
        return schema.model_validate(payload)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> LLMResponse:
        """Genera texto libre recorriendo la cadena de proveedores en orden."""

        self._validate_generation_args(temperature, max_tokens)
        self._ensure_providers()
        errors: list[LLMProviderError] = []
        for provider in self._providers:
            if (provider.name, provider.model) in self._daily_quota_blocked:
                errors.append(
                    LLMProviderError(
                        self._redact(
                            f"Proveedor LLM '{provider.name}' ({provider.model}) "
                            "omitido: cuota diaria agotada en esta sesión."
                        ),
                        provider=provider.name,
                        status_code=429,
                        daily_quota=True,
                    )
                )
                continue
            try:
                return self._complete_text(
                    provider,
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except LLMProviderError as exc:
                errors.append(exc)
                if not exc.daily_quota:
                    self._logger.warning(
                        "Proveedor LLM '%s' agotado; se continúa con el siguiente "
                        "proveedor de la cadena. Detalle: %s",
                        provider.name,
                        exc,
                    )
        raise LLMAllProvidersError(self._format_all_failed(errors), errors=errors)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2000,
    ) -> tuple[T, LLMResponse]:
        """Genera JSON validado con ``schema`` (Pydantic v2).

        Si el parseo o la validación fallan, realiza exactamente 1 reintento
        en el mismo proveedor pasándole el error de validación; si vuelve a
        fallar, pasa al siguiente proveedor de la cadena.
        """

        self._validate_generation_args(temperature, max_tokens)
        if not isinstance(schema, type) or not issubclass(schema, BaseModel):
            raise TypeError("schema debe ser una subclase de pydantic.BaseModel")
        self._ensure_providers()
        errors: list[LLMProviderError] = []
        for provider in self._providers:
            if (provider.name, provider.model) in self._daily_quota_blocked:
                errors.append(
                    LLMProviderError(
                        self._redact(
                            f"Proveedor LLM '{provider.name}' ({provider.model}) "
                            "omitido: cuota diaria agotada en esta sesión."
                        ),
                        provider=provider.name,
                        status_code=429,
                        daily_quota=True,
                    )
                )
                continue
            try:
                return self._generate_json_with_provider(
                    provider,
                    system_prompt,
                    user_prompt,
                    schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except LLMProviderError as exc:
                errors.append(exc)
                if not exc.daily_quota:
                    self._logger.warning(
                        "Proveedor LLM '%s' agotado; se continúa con el siguiente "
                        "proveedor de la cadena. Detalle: %s",
                        provider.name,
                        exc,
                    )
        raise LLMAllProvidersError(self._format_all_failed(errors), errors=errors)

    def _generate_json_with_provider(
        self,
        provider: LLMProviderConfig,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        *,
        temperature: float,
        max_tokens: int,
    ) -> tuple[T, LLMResponse]:
        response = self._complete_text(
            provider,
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        try:
            parsed = self._parse_and_validate(response.text, schema)
            return parsed, response
        except (ValueError, ValidationError, TypeError) as first_exc:
            error_message = (
                self._redact(str(first_exc)).strip()
                or first_exc.__class__.__name__
            )
            repair_prompt = self._build_repair_prompt(
                user_prompt=user_prompt,
                previous_text=response.text,
                error_message=error_message,
            )
            repair_response = self._complete_text(
                provider,
                system_prompt,
                repair_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            try:
                parsed = self._parse_and_validate(repair_response.text, schema)
            except (ValueError, ValidationError, TypeError) as second_exc:
                second_message = (
                    self._redact(str(second_exc)).strip()
                    or second_exc.__class__.__name__
                )
                raise LLMProviderError(
                    self._redact(
                        f"Proveedor LLM '{provider.name}' devolvió JSON inválido "
                        f"tras un reintento de corrección: {second_message}"
                    ),
                    provider=provider.name,
                ) from None
            return parsed, repair_response


class LLMRouter:
    """Enrutador ``role -> LLMClient`` con cliente HTTP y rate limit compartidos.

    Cada rol mantiene su propia cadena ordenada de proveedores/modelos, pero
    todos los clientes comparten el mismo ``httpx.Client``/transporte, el
    ``sleeper``, el ``clock`` y el estado global de ``min_interval_seconds``
    para no superar el RPM al saltar entre roles en llamadas consecutivas.
    """

    def __init__(
        self,
        role_providers: Mapping[str, Sequence[LLMProviderConfig]] | None = None,
        *,
        settings: Settings | None = None,
        models_config: ModelsConfig | None = None,
        node_roles: Mapping[str, str] | None = None,
        timeout: float | httpx.Timeout = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        max_backoff: float = DEFAULT_MAX_BACKOFF,
        jitter: float = DEFAULT_JITTER,
        min_interval_seconds: float = 0.0,
        openrouter_title: str | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if role_providers is None:
            if settings is None or models_config is None:
                raise LLMConfigError(
                    "LLMRouter requiere role_providers o settings + models_config."
                )
            try:
                role_providers = settings.resolve_all_role_providers(models_config)
            except ValueError as exc:
                raise LLMConfigError(str(exc)) from exc
            if node_roles is None:
                node_roles = dict(models_config.node_roles)
        if not isinstance(role_providers, Mapping) or not role_providers:
            raise LLMConfigError(
                "LLMRouter necesita al menos un rol con proveedores configurados."
            )
        if transport is not None and client is not None:
            raise ValueError("No se puede inyectar transport y client a la vez")

        self._min_interval_seconds = float(min_interval_seconds)
        limiter = _RateLimiter(
            self._min_interval_seconds,
            sleeper=sleeper,
            clock=clock,
        )
        self._node_roles: dict[str, str] = {
            str(node): str(role) for node, role in dict(node_roles or {}).items()
        }
        self._owns_client = client is None
        shared_client = (
            client
            if client is not None
            else httpx.Client(timeout=timeout, transport=transport)
        )
        daily_quota_blocked: set[tuple[str, str]] = set()
        clients: dict[str, LLMClient] = {}
        try:
            for role, providers in role_providers.items():
                role_name = str(role).strip()
                if not role_name:
                    raise LLMConfigError("El nombre de rol no puede estar vacío.")
                if not providers:
                    raise LLMConfigError(
                        f"El rol LLM '{role_name}' no tiene proveedores configurados."
                    )
                clients[role_name] = LLMClient(
                    providers,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_base=backoff_base,
                    backoff_factor=backoff_factor,
                    max_backoff=max_backoff,
                    jitter=jitter,
                    min_interval_seconds=self._min_interval_seconds,
                    openrouter_title=openrouter_title,
                    client=shared_client,
                    sleeper=sleeper,
                    clock=clock,
                    rate_limiter=limiter,
                    daily_quota_blocked=daily_quota_blocked,
                )
        except BaseException:
            if self._owns_client:
                shared_client.close()
            raise

        self._roles: dict[str, LLMClient] = clients
        self._shared_client = shared_client
        self._limiter = limiter
        self._daily_quota_blocked = daily_quota_blocked
        self._closed = False

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        models_config: ModelsConfig,
        *,
        node_roles: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> LLMRouter:
        """Construye un router desde ``Settings`` + ``ModelsConfig`` (YAML)."""

        try:
            role_providers = settings.resolve_all_role_providers(models_config)
        except ValueError as exc:
            raise LLMConfigError(str(exc)) from exc
        return cls(
            role_providers,
            node_roles=(
                dict(models_config.node_roles)
                if node_roles is None
                else node_roles
            ),
            **kwargs,
        )

    @property
    def role_names(self) -> list[str]:
        return list(self._roles)

    @property
    def roles(self) -> dict[str, LLMClient]:
        return dict(self._roles)

    @property
    def node_roles(self) -> dict[str, str]:
        return dict(self._node_roles)

    def __repr__(self) -> str:
        roles = ", ".join(
            f"{role}=["
            + ", ".join(
                f"{provider.name}:{provider.model}"
                for provider in client._providers
            )
            + "]"
            for role, client in self._roles.items()
        )
        return (
            f"LLMRouter(roles={{{roles}}}, node_roles={self._node_roles!r}, "
            f"min_interval_seconds={self._min_interval_seconds})"
        )

    __str__ = __repr__

    def for_role(self, role: str) -> LLMClient:
        try:
            return self._roles[role]
        except KeyError:
            available = ", ".join(sorted(self._roles))
            raise LLMConfigError(
                f"Rol LLM no configurado en LLMRouter: '{role}'. "
                f"Roles disponibles: {available or 'N/A'}."
            ) from None

    client_for_role = for_role

    def for_node(self, node: str) -> LLMClient:
        role = self._node_roles.get(node)
        if role is None:
            raise LLMConfigError(
                f"Nodo '{node}' sin rol asignado en LLMRouter.node_roles."
            )
        return self.for_role(role)

    client_for_node = for_node

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            self._shared_client.close()

    def __enter__(self) -> LLMRouter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "DEFAULT_BACKOFF_BASE",
    "DEFAULT_BACKOFF_FACTOR",
    "DEFAULT_JITTER",
    "DEFAULT_MAX_BACKOFF",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TIMEOUT",
    "GEMINI_API_BASE",
    "GROQ_CHAT_COMPLETIONS_URL",
    "LLMAllProvidersError",
    "LLMClient",
    "LLMConfigError",
    "LLMError",
    "LLMProviderError",
    "LLMResponse",
    "LLMRouter",
    "OPENROUTER_CHAT_COMPLETIONS_URL",
]
