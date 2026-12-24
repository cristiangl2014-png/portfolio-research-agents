"""Memoria persistente por ticker para el agente Gestor.

- ``MemoryEntry`` valida y conserva ``None`` (nunca lo convierte en ``0``).
- Persistencia atómica por ticker en ``<base_dir>/<TICKER_SANITIZADO>.json``
  (lista cronológica ascendente, sin perder historial) y un Markdown legible
  ``<base_dir>/<TICKER_SANITIZADO>.md`` actualizado en cada append.
- ``load_history`` devuelve las entradas **más recientes primero**.
- ``render_history_context`` no inventa datos: sin historial devuelve
  exactamente ``"Sin evaluaciones previas registradas."``.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.utils import atomic_write_json, atomic_write_text, read_json

Cadence = Literal["daily", "weekly", "quarterly"]
Action = Literal["RUIDO", "VIGILAR", "PROFUNDIZAR", "REVISAR_TESIS"]

EMPTY_HISTORY_CONTEXT = "Sin evaluaciones previas registradas."
NA_VALUE = "N/A"
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Z0-9_-]+")


class MemoryStoreError(RuntimeError):
    """Error al leer o validar el historial persistido."""


def normalize_ticker(ticker: str) -> str:
    """Normaliza un ticker a mayúsculas sin espacios (``"itx.mc"`` -> ``"ITX.MC"``)."""

    if ticker is None:
        raise ValueError("ticker no puede estar vacío")
    text = str(ticker).strip().upper()
    if not text:
        raise ValueError("ticker no puede estar vacío")
    return text


def sanitize_ticker_filename(ticker: str) -> str:
    """Convierte un ticker en nombre de archivo seguro para Windows.

    Ejemplos: ``ITX.MC`` -> ``ITX_MC``, ``CSPX.L`` -> ``CSPX_L``.
    """

    normalized = normalize_ticker(ticker)
    sanitized = _UNSAFE_FILENAME_RE.sub("_", normalized).strip("_")
    return sanitized or "TICKER"


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_utc_timestamp(value: Any) -> str:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("recorded_at_utc no puede estar vacío")
        parse_text = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(parse_text)
        except ValueError as exc:
            raise ValueError(f"recorded_at_utc inválido: {text}") from exc
    else:
        raise ValueError("recorded_at_utc debe ser una cadena ISO-8601 UTC")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_timestamp(value: str) -> datetime:
    parse_text = value[:-1] + "+00:00" if value.endswith("Z") else value
    dt = datetime.fromisoformat(parse_text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class MemoryEntry(BaseModel):
    """Entrada de memoria de una evaluación de tesis (solo datos no sensibles)."""

    model_config = ConfigDict(extra="forbid")

    ticker: str
    recorded_at_utc: str = Field(default_factory=_now_utc_iso)
    cadence: Cadence
    action: Action
    thesis_summary: str
    key_bull_points: list[str] = Field(default_factory=list)
    key_bear_points: list[str] = Field(default_factory=list)
    dcf_intrinsic: float | None = None
    price_at_review: float | None = None
    data_quality: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    llm_provider_used: str | None = None
    llm_model_used: str | None = None

    @field_validator("ticker", mode="before")
    @classmethod
    def _normalize_ticker(cls, value: Any) -> str:
        return normalize_ticker(value)

    @field_validator("recorded_at_utc", mode="before")
    @classmethod
    def _normalize_recorded_at(cls, value: Any) -> str:
        return _normalize_utc_timestamp(value)

    @field_validator("key_bull_points", "key_bear_points", "missing_fields", mode="before")
    @classmethod
    def _none_list_to_empty(cls, value: Any) -> Any:
        if value is None:
            return []
        return value

    @field_validator("dcf_intrinsic", "price_at_review", mode="before")
    @classmethod
    def _preserve_none_and_reject_non_finite(cls, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("debe ser un número finito o null")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("debe ser un número finito o null") from exc
        if not math.isfinite(number):
            raise ValueError("debe ser un número finito o null")
        return number

    @field_validator("data_quality", "llm_provider_used", "llm_model_used", mode="before")
    @classmethod
    def _none_if_blank(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text if text else None


def _format_number(value: float | None) -> str:
    if value is None:
        return NA_VALUE
    return str(value)


def _format_points_inline(points: list[str]) -> str:
    if not points:
        return "Ninguno"
    return "; ".join(str(point) for point in points)


def _sort_chronologically(entries: list[MemoryEntry]) -> list[MemoryEntry]:
    # sorted es estable: ante timestamps iguales preserva el orden de append.
    return sorted(entries, key=lambda entry: _parse_timestamp(entry.recorded_at_utc))


class MemoryStore:
    """Almacén de historial por ticker con escritura atómica JSON + Markdown."""

    def __init__(self, base_dir: Path | str = "memory") -> None:
        self._base_dir = Path(base_dir)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def json_path(self, ticker: str) -> Path:
        return self._base_dir / f"{sanitize_ticker_filename(ticker)}.json"

    def markdown_path(self, ticker: str) -> Path:
        return self._base_dir / f"{sanitize_ticker_filename(ticker)}.md"

    def _load_entries(self, ticker: str) -> list[MemoryEntry]:
        path = self.json_path(ticker)
        if not path.is_file():
            return []
        normalized = normalize_ticker(ticker)
        try:
            raw = read_json(path)
        except (OSError, ValueError) as exc:
            raise MemoryStoreError(
                f"No se pudo leer el historial JSON de {normalized}: {exc}"
            ) from exc
        if not isinstance(raw, list):
            raise MemoryStoreError(
                f"El historial de {normalized} debe ser una lista JSON."
            )
        entries: list[MemoryEntry] = []
        for index, item in enumerate(raw):
            try:
                entries.append(MemoryEntry.model_validate(item))
            except ValidationError as exc:
                raise MemoryStoreError(
                    f"Entrada {index} inválida en el historial de {normalized}: {exc}"
                ) from exc
        return _sort_chronologically(entries)

    def append_entry(self, entry: MemoryEntry) -> Path:
        """Añade una entrada sin perder historial y actualiza JSON + Markdown.

        El JSON se escribe primero de forma atómica (orden cronológico
        ascendente) y después el Markdown derivado. Devuelve la ruta del JSON.
        """

        if not isinstance(entry, MemoryEntry):
            raise TypeError("entry debe ser una instancia de MemoryEntry")
        entries = self._load_entries(entry.ticker)
        entries.append(entry)
        entries = _sort_chronologically(entries)

        json_path = self.json_path(entry.ticker)
        payload = [item.model_dump(mode="json") for item in entries]
        atomic_write_json(json_path, payload, indent=2, ensure_ascii=False)

        md_path = self.markdown_path(entry.ticker)
        markdown = self._render_markdown(entry.ticker, entries)
        atomic_write_text(md_path, markdown, encoding="utf-8")
        return json_path

    def load_history(self, ticker: str, limit: int = 5) -> list[MemoryEntry]:
        """Devuelve el historial de ``ticker`` con los **más recientes primero**."""

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit debe ser un entero")
        if limit <= 0:
            return []
        entries = self._load_entries(ticker)
        newest_first = list(reversed(entries))
        return newest_first[:limit]

    def render_history_context(self, ticker: str, limit: int = 3) -> str:
        """Texto compacto para el agente Gestor (más recientes primero).

        Si no hay historial devuelve exactamente
        ``"Sin evaluaciones previas registradas."``; nunca inventa datos.
        """

        normalized = normalize_ticker(ticker)
        history = self.load_history(normalized, limit=limit)
        if not history:
            return EMPTY_HISTORY_CONTEXT
        lines = [
            f"Historial de evaluaciones para {normalized} "
            f"({len(history)} más recientes primero):"
        ]
        for index, entry in enumerate(history, start=1):
            lines.append("")
            lines.append(
                f"{index}. {entry.recorded_at_utc} | cadencia: {entry.cadence} "
                f"| acción: {entry.action}"
            )
            lines.append(
                f"   Resumen de tesis: {entry.thesis_summary or NA_VALUE}"
            )
            lines.append(
                f"   Puntos positivos: {_format_points_inline(entry.key_bull_points)}"
            )
            lines.append(
                f"   Puntos negativos: {_format_points_inline(entry.key_bear_points)}"
            )
            lines.append(
                f"   DCF intrínseco: {_format_number(entry.dcf_intrinsic)} | "
                f"Precio en revisión: {_format_number(entry.price_at_review)} | "
                f"Calidad de datos: {entry.data_quality or NA_VALUE}"
            )
            lines.append(
                f"   Campos faltantes: {_format_points_inline(entry.missing_fields)}"
            )
            lines.append(
                f"   LLM: {entry.llm_provider_used or NA_VALUE} "
                f"({entry.llm_model_used or NA_VALUE})"
            )
        return "\n".join(lines)

    def _render_markdown(
        self,
        ticker: str,
        entries: list[MemoryEntry],
    ) -> str:
        normalized = normalize_ticker(ticker)
        lines = [f"# Historial de evaluaciones — {normalized}", ""]
        # Entradas más recientes primero, coherente con load_history.
        for entry in reversed(entries):
            lines.append(f"## {entry.recorded_at_utc} — {entry.action}")
            lines.append("")
            lines.append(f"- **Cadencia:** {entry.cadence}")
            lines.append(f"- **Acción:** {entry.action}")
            lines.append(
                f"- **DCF intrínseco:** {_format_number(entry.dcf_intrinsic)}"
            )
            lines.append(
                f"- **Precio en revisión:** {_format_number(entry.price_at_review)}"
            )
            lines.append(
                f"- **Calidad de datos:** {entry.data_quality or NA_VALUE}"
            )
            missing = (
                ", ".join(str(item) for item in entry.missing_fields)
                if entry.missing_fields
                else "Ninguno"
            )
            lines.append(f"- **Campos faltantes:** {missing}")
            lines.append(
                f"- **LLM proveedor:** {entry.llm_provider_used or NA_VALUE}"
            )
            lines.append(f"- **LLM modelo:** {entry.llm_model_used or NA_VALUE}")
            lines.append("")
            lines.append("### Resumen de tesis")
            lines.append("")
            lines.append(entry.thesis_summary or NA_VALUE)
            lines.append("")
            lines.append("### Puntos positivos")
            lines.append("")
            if entry.key_bull_points:
                lines.extend(f"- {point}" for point in entry.key_bull_points)
            else:
                lines.append("- Ninguno")
            lines.append("")
            lines.append("### Puntos negativos")
            lines.append("")
            if entry.key_bear_points:
                lines.extend(f"- {point}" for point in entry.key_bear_points)
            else:
                lines.append("- Ninguno")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "Action",
    "Cadence",
    "EMPTY_HISTORY_CONTEXT",
    "MemoryEntry",
    "MemoryStore",
    "MemoryStoreError",
    "normalize_ticker",
    "sanitize_ticker_filename",
]
