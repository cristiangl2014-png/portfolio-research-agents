"""Carga y validación de configuración (entorno/.env + cartera YAML)."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values, find_dotenv
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from src.utils import SECRET_ENV_NAMES

logger = logging.getLogger(__name__)

WEIGHT_TOTAL_MAX_PCT = 100.5
WEIGHT_TOTAL_TARGET_PCT = 100.0
WEIGHT_WARNING_TOLERANCE_PCT = 0.01


def _empty_secret() -> SecretStr:
    return SecretStr("")


def _secret_field(env_name: str) -> Any:
    return Field(
        default_factory=_empty_secret,
        validation_alias=AliasChoices(env_name, env_name.lower()),
    )


def _optional_field(env_name: str) -> Any:
    return Field(
        default=None,
        validation_alias=AliasChoices(env_name, env_name.lower()),
    )


class LLMProviderConfig(BaseModel):
    """Proveedor LLM listo para usar (clave y modelo definidos por entorno)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Literal["gemini", "groq", "openrouter"]
    api_key: SecretStr
    model: str

    @field_validator("api_key", mode="before")
    @classmethod
    def _coerce_api_key(cls, value: Any) -> str:
        if isinstance(value, SecretStr):
            return value.get_secret_value().strip()
        if value is None:
            return ""
        return str(value).strip()


class Settings(BaseModel):
    """Credenciales y parámetros leídos de variables de entorno.

    Los secretos se almacenan como ``SecretStr``: nunca aparecen en
    ``repr``/``str``/logs. Los IDs de modelo no tienen valor por defecto
    (prohibido hardcodearlos): si faltan, el proveedor se omite.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore", frozen=True)

    gemini_api_key: SecretStr = _secret_field("GEMINI_API_KEY")
    groq_api_key: SecretStr = _secret_field("GROQ_API_KEY")
    openrouter_api_key: SecretStr = _secret_field("OPENROUTER_API_KEY")

    # IDs de modelo: sin valores por defecto (se leen exclusivamente del entorno).
    gemini_model: str | None = _optional_field("GEMINI_MODEL")
    groq_model: str | None = _optional_field("GROQ_MODEL")
    openrouter_model: str | None = _optional_field("OPENROUTER_MODEL")

    fmp_api_key: SecretStr = _secret_field("FMP_API_KEY")
    finnhub_api_key: SecretStr = _secret_field("FINNHUB_API_KEY")
    twelve_data_api_key: SecretStr = _secret_field("TWELVE_DATA_API_KEY")

    sec_user_agent: str | None = _optional_field("SEC_USER_AGENT")

    telegram_bot_token: SecretStr = _secret_field("TELEGRAM_BOT_TOKEN")
    telegram_chat_id: SecretStr = _secret_field("TELEGRAM_CHAT_ID")

    @field_validator(
        "gemini_api_key",
        "groq_api_key",
        "openrouter_api_key",
        "fmp_api_key",
        "finnhub_api_key",
        "twelve_data_api_key",
        "telegram_bot_token",
        "telegram_chat_id",
        mode="before",
    )
    @classmethod
    def _clean_secret(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, SecretStr):
            return value.get_secret_value().strip()
        return str(value).strip()

    @field_validator(
        "gemini_model",
        "groq_model",
        "openrouter_model",
        "sec_user_agent",
        mode="before",
    )
    @classmethod
    def _clean_optional_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text if text else None

    @classmethod
    def from_env(
        cls,
        env_file: Path | str | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> Settings:
        """Construye ``Settings`` desde entorno/.env.

        - Si se pasa ``env``, se usa exactamente ese mapeo (útil en tests).
        - Si se pasa ``env_file``, se lee ese archivo y se superponen las
          variables reales de ``os.environ`` (el entorno gana).
        - Sin argumentos, carga ``.env`` si existe (buscado desde el cwd) y
          superpone ``os.environ``.
        """

        if env is not None:
            raw: dict[str, str] = {
                str(key): str(value)
                for key, value in env.items()
                if value is not None
            }
            return cls.model_validate(raw)

        file_values: dict[str, Any] = {}
        if env_file is not None:
            path = Path(env_file)
            if not path.is_file():
                raise FileNotFoundError(f"Archivo .env no encontrado: {path}")
            file_values = dotenv_values(path, encoding="utf-8")
        else:
            auto_path = find_dotenv(usecwd=True)
            if auto_path:
                file_values = dotenv_values(auto_path, encoding="utf-8")

        merged: dict[str, str] = {
            str(key): str(value)
            for key, value in file_values.items()
            if value is not None
        }
        merged.update(
            {str(key): str(value) for key, value in os.environ.items()}
        )
        return cls.model_validate(merged)

    def secret_values(self) -> list[str]:
        """Valores secretos no vacíos (para el filtro de redacción de logs)."""

        values: list[str] = []
        for field_name in (
            "gemini_api_key",
            "groq_api_key",
            "openrouter_api_key",
            "fmp_api_key",
            "finnhub_api_key",
            "twelve_data_api_key",
            "telegram_bot_token",
            "telegram_chat_id",
        ):
            raw = getattr(self, field_name).get_secret_value().strip()
            if raw:
                values.append(raw)
        return values

    @property
    def has_telegram_config(self) -> bool:
        return bool(
            self.telegram_bot_token.get_secret_value().strip()
            and self.telegram_chat_id.get_secret_value().strip()
        )

    def llm_provider_warnings(self) -> list[str]:
        """Avisos estructurados (sin secretos) para proveedores omitidos."""

        warnings: list[str] = []
        for name, secret_field, model_field in _LLM_PROVIDER_SPECS:
            has_key = bool(getattr(self, secret_field).get_secret_value().strip())
            has_model = bool(getattr(self, model_field))
            if has_key and has_model:
                continue
            missing: list[str] = []
            if not has_key:
                missing.append("API key")
            if not has_model:
                missing.append("modelo")
            warnings.append(
                f"Proveedor LLM '{name}' omitido de la cadena de fallback: "
                f"falta {' y '.join(missing)}."
            )
        return warnings

    def configured_llm_providers(self) -> list[LLMProviderConfig]:
        """Cadena secuencial configurada: Gemini -> Groq -> OpenRouter.

        Omite con warning estructurado (nunca excepción) los proveedores a los
        que les falte API key o ID de modelo. No se registran valores secretos.
        """

        for warning in self.llm_provider_warnings():
            logger.warning("%s", warning)

        providers: list[LLMProviderConfig] = []
        for name, secret_field, model_field in _LLM_PROVIDER_SPECS:
            raw_key = getattr(self, secret_field).get_secret_value().strip()
            model = getattr(self, model_field)
            if raw_key and model:
                providers.append(
                    LLMProviderConfig(
                        name=name,
                        api_key=SecretStr(raw_key),
                        model=model,
                    )
                )
        return providers

    def available_llm_provider_names(self) -> list[str]:
        return [provider.name for provider in self.configured_llm_providers()]


_LLM_PROVIDER_SPECS: tuple[tuple[Literal["gemini", "groq", "openrouter"], str, str], ...] = (
    ("gemini", "gemini_api_key", "gemini_model"),
    ("groq", "groq_api_key", "groq_model"),
    ("openrouter", "openrouter_api_key", "openrouter_model"),
)


def load_settings(
    env_file: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Settings:
    """Alias funcional de ``Settings.from_env``."""

    return Settings.from_env(env_file, env=env)


class PortfolioMeta(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = "Cartera"
    base_currency_note: str | None = None
    max_debate_rounds: int = Field(default=2, ge=1, le=2)

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, value: Any) -> str:
        if value is None:
            return "Cartera"
        text = str(value).strip()
        return text if text else "Cartera"


class DailyCadence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    use_llm: bool = False
    price_move_alert_pct: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    drawdown_52w_alert_pct: float = Field(
        default=20.0, ge=0, le=100, allow_inf_nan=False
    )


class WeeklyCadence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    use_llm: bool = False


class QuarterlyCadence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    use_llm: bool = True
    trigger_on_new_filing: bool = True


class CadenceConfig(BaseModel):
    """Cadencias válidas: solo ``daily``, ``weekly`` y ``quarterly``."""

    model_config = ConfigDict(extra="forbid")

    daily: DailyCadence = Field(default_factory=DailyCadence)
    weekly: WeeklyCadence = Field(default_factory=WeeklyCadence)
    quarterly: QuarterlyCadence = Field(default_factory=QuarterlyCadence)


class PositionConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ticker: str
    name: str | None = None
    asset_type: Literal["equity_us", "equity_intl", "etf"]
    region: str | None = None
    exchange: str | None = None
    target_weight_pct: float = Field(ge=0, allow_inf_nan=False)
    thesis_notes: str = ""
    invalidation_criteria: list[str] = Field(default_factory=list)

    @field_validator("ticker", mode="before")
    @classmethod
    def _ticker_non_empty(cls, value: Any) -> str:
        if value is None:
            raise ValueError("ticker no puede estar vacío")
        text = str(value).strip()
        if not text:
            raise ValueError("ticker no puede estar vacío")
        return text

    @field_validator("invalidation_criteria", mode="before")
    @classmethod
    def _criteria_none_to_empty(cls, value: Any) -> Any:
        if value is None:
            return []
        return value


class AlertsConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    telegram_enabled: bool = True
    send_on_data_errors: bool = True
    send_heartbeat_when_no_alerts: bool = False


class PortfolioConfig(BaseModel):
    """Configuración de cartera validada (compatible con portfolio.example.yaml)."""

    model_config = ConfigDict(extra="forbid")

    portfolio: PortfolioMeta = Field(default_factory=PortfolioMeta)
    cadence: CadenceConfig = Field(default_factory=CadenceConfig)
    positions: list[PositionConfig] = Field(min_length=1)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)

    @property
    def total_weight_pct(self) -> float:
        return round(
            sum(position.target_weight_pct for position in self.positions), 6
        )

    @model_validator(mode="after")
    def _validate_weights(self) -> PortfolioConfig:
        total = self.total_weight_pct
        if total > WEIGHT_TOTAL_MAX_PCT + 1e-9:
            raise ValueError(
                f"La suma de target_weight_pct es {total:.2f}% y supera el "
                f"máximo permitido de {WEIGHT_TOTAL_MAX_PCT}%."
            )
        if abs(total - WEIGHT_TOTAL_TARGET_PCT) > WEIGHT_WARNING_TOLERANCE_PCT:
            logger.warning(
                "La suma de target_weight_pct es %.2f%% (se esperaba 100%%); "
                "revisa los pesos objetivo de la cartera.",
                total,
            )
        return self


def parse_portfolio_yaml(text: str) -> PortfolioConfig:
    """Valida texto YAML de cartera."""

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML de cartera inválido: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError("La configuración YAML de cartera debe ser un mapeo.")
    return PortfolioConfig.model_validate(data)


def load_portfolio_config(path: Path | str) -> PortfolioConfig:
    """Lee y valida un archivo YAML de cartera (UTF-8)."""

    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    return parse_portfolio_yaml(text)


def load_portfolio_text(text: str) -> PortfolioConfig:
    return parse_portfolio_yaml(text)


__all__ = [
    "AlertsConfig",
    "CadenceConfig",
    "DailyCadence",
    "LLMProviderConfig",
    "PortfolioConfig",
    "PortfolioMeta",
    "PositionConfig",
    "QuarterlyCadence",
    "SECRET_ENV_NAMES",
    "Settings",
    "WEIGHT_TOTAL_MAX_PCT",
    "WEIGHT_TOTAL_TARGET_PCT",
    "WeeklyCadence",
    "load_portfolio_config",
    "load_portfolio_text",
    "load_settings",
    "parse_portfolio_yaml",
]
