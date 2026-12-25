"""CLI principal del pipeline de investigación de cartera.

Códigos de salida documentados:
- ``0``: todos los tickers seleccionados se procesaron correctamente.
- ``1``: al menos un ticker falló (Capa 0, LLM, memoria o notificación) o no
  había tickers válidos. El lote continúa siempre con el siguiente ticker.
- ``2``: error de argumentos o de configuración de cartera.

Seguridad: se configura logging con redacción de secretos; al LLM solo se le
pasan ``ticker``, ``target_weight_pct``, ``thesis_notes``, el snapshot de Capa 0
y el historial de ``MemoryStore`` (nunca rutas locales, tokens ni importes).
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents.graph import run_committee
from src.agents.llm_client import LLMClient, LLMRouter
from src.agents.schemas import CommitteeReport, ManagerDecision
from src.config import (
    DEFAULT_WATCHLIST_PATH,
    PortfolioConfig,
    PositionConfig,
    Settings,
    WatchlistConfig,
    WatchlistItem,
    load_models_config,
    load_portfolio_config,
    load_settings,
    load_watchlist_config,
)
from src.data.router import fetch_ticker_bundle
from src.memory.store import MemoryEntry, MemoryStore
from src.notify.formatter import (
    NA_VALUE,
    TELEGRAM_MAX_MESSAGE_LENGTH,
    escape_html,
    format_bullet_lines,
    format_spanish_decimal,
    format_spanish_pct,
    split_html_message,
)
from src.notify.telegram import TelegramClient, TelegramError
from src.quant.schemas import TickerSnapshot
from src.quant.snapshot import build_snapshot
from src.utils import configure_logging, redact_secrets

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config/portfolio.local.yaml")
DEFAULT_MODELS_CONFIG_PATH = Path("config/models.yaml")
DEFAULT_CADENCE = "weekly"
DEFAULT_MODE = "portfolio"
SCOUT_DRAWDOWN_SIGNAL_PCT = -15.0
DEFAULT_MIN_LLM_INTERVAL = 4.0
DEFAULT_MEMORY_DIR = Path("memory")
DEFAULT_CACHE_DIR = Path("data/cache")
MEMORY_EMPTY_TEXT = "Sin evaluaciones previas registradas."
_MEMORY_ARROW_NA_RE = re.compile(
    r"\s*(?:=>|->|=&gt;|→)\s*N/A\b\.?",
    re.IGNORECASE,
)


def _reconfigure_stdio_utf8() -> None:
    """Reconfigura stdout/stderr a UTF-8 tolerante si el stream lo permite.

    Evita ``UnicodeEncodeError`` en consolas Windows cp1252 y tolera streams
    de pytest/``StringIO`` que no implementan ``reconfigure``.
    """

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            continue


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta Capa 0 y el comité multi-agente por ticker. "
            "Usa --dry-run para previsualizar sin enviar a Telegram."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Ruta del YAML de cartera (por defecto "
            "config/portfolio.local.yaml si existe)."
        ),
    )
    parser.add_argument(
        "--cadence",
        choices=("daily", "weekly", "quarterly"),
        default=DEFAULT_CADENCE,
        help="Cadencia del comité (default: weekly).",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default=None,
        help="CSV opcional de tickers a procesar (ej. MSFT,ITX.MC).",
    )
    parser.add_argument(
        "--mode",
        choices=("portfolio", "scout"),
        default=DEFAULT_MODE,
        help="Modo de ejecución: cartera normal o Scout con watchlist (default: portfolio).",
    )
    parser.add_argument(
        "--watchlist",
        type=Path,
        default=DEFAULT_WATCHLIST_PATH,
        help="YAML de candidatas para --mode scout (default: config/watchlist.yaml).",
    )
    parser.add_argument(
        "--include-etfs",
        action="store_true",
        help="Incluye ETFs en cadencia daily (por defecto se omiten para ahorrar cuota).",
    )
    parser.add_argument(
        "--debate-rounds",
        type=int,
        choices=(1, 2),
        default=None,
        help="Override opcional de rondas de debate (1 o 2).",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=DEFAULT_MODELS_CONFIG_PATH,
        help=(
            "Ruta de config/models.yaml con enrutamiento de modelos por rol "
            "(default: config/models.yaml si existe)."
        ),
    )
    parser.add_argument(
        "--single-model",
        "--ignore-models-yaml",
        dest="single_model",
        action="store_true",
        help=(
            "Ignora config/models.yaml y usa la cadena LLM legacy única "
            "(solo pruebas rápidas)."
        ),
    )
    parser.add_argument(
        "--min-llm-interval",
        type=float,
        default=DEFAULT_MIN_LLM_INTERVAL,
        help="Segundos mínimos entre llamadas LLM secuenciales (default: 4.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="No envía a Telegram; imprime vista previa HTML/texto y resumen.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Solo ejecuta Capa 0 y muestra tabla de calidad/campos/DCF.",
    )
    parser.add_argument(
        "--skip-memory-write",
        action="store_true",
        help="No escribe entradas en MemoryStore.",
    )
    parser.add_argument(
        "--notify-ruido",
        action="store_true",
        help="Envía también alertas con acción RUIDO (por defecto se omiten).",
    )
    parser.add_argument(
        "--memory-dir",
        type=Path,
        default=DEFAULT_MEMORY_DIR,
        help="Directorio de memoria persistente (default: memory).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directorio de caché de Capa 0 (default: data/cache).",
    )
    return parser


def _safe_error(exc: BaseException, settings: Settings) -> str:
    return redact_secrets(
        f"{type(exc).__name__}: {exc}",
        settings.secret_values(),
    )


def _resolve_config_path(config_arg: Path | None) -> Path:
    if config_arg is not None:
        path = Path(config_arg)
        if not path.is_file():
            raise FileNotFoundError(
                f"Archivo de configuración no encontrado: {path}. "
                "Usa --config <ruta> con un YAML de cartera válido."
            )
        return path
    if DEFAULT_CONFIG_PATH.is_file():
        return DEFAULT_CONFIG_PATH
    raise FileNotFoundError(
        "No se encontró config/portfolio.local.yaml. "
        "Crea tu cartera local o indica una ruta con --config <ruta>."
    )


def _select_positions(
    config: PortfolioConfig,
    tickers_csv: str | None,
) -> tuple[list[PositionConfig], list[str]]:
    if not tickers_csv:
        return list(config.positions), []

    requested: list[str] = []
    for raw in tickers_csv.split(","):
        ticker = raw.strip().upper()
        if ticker and ticker not in requested:
            requested.append(ticker)
    if not requested:
        raise ValueError("--tickers no contiene tickers válidos.")

    by_ticker = {position.ticker.upper(): position for position in config.positions}
    selected: list[PositionConfig] = []
    unknown: list[str] = []
    for ticker in requested:
        position = by_ticker.get(ticker)
        if position is None:
            unknown.append(ticker)
        else:
            selected.append(position)
    return selected, unknown


def _api_keys_from_settings(settings: Settings) -> dict[str, str]:
    mapping = {
        "FMP_API_KEY": settings.fmp_api_key.get_secret_value().strip(),
        "FINNHUB_API_KEY": settings.finnhub_api_key.get_secret_value().strip(),
        "TWELVE_DATA_API_KEY": settings.twelve_data_api_key.get_secret_value().strip(),
    }
    return {key: value for key, value in mapping.items() if value}


def _load_snapshot(
    position: PositionConfig | WatchlistItem,
    settings: Settings,
    cache_dir: Path,
    *,
    risk_free_rate_by_currency: Mapping[str, float] | None = None,
) -> TickerSnapshot:
    bundle = fetch_ticker_bundle(
        position.ticker,
        position.asset_type,
        sec_user_agent=settings.sec_user_agent,
        api_keys=_api_keys_from_settings(settings),
        cache_dir=Path(cache_dir),
    )
    return build_snapshot(
        bundle,
        risk_free_rate_by_currency=(
            dict(risk_free_rate_by_currency) if risk_free_rate_by_currency else None
        ),
    )


def _load_risk_free_rate_map(args: argparse.Namespace) -> dict[str, float]:
    """Lee ``risk_free_rate_by_currency`` de ``config/models.yaml`` si existe."""

    models_path = (
        Path(args.models_config)
        if getattr(args, "models_config", None) is not None
        else DEFAULT_MODELS_CONFIG_PATH
    )
    if not models_path.is_file():
        return {}
    try:
        models_config = load_models_config(models_path)
    except Exception:
        return {}
    return dict(models_config.risk_free_rate_by_currency)


def _resolve_debate_rounds(args: argparse.Namespace, config: PortfolioConfig) -> int:
    if args.cadence == "daily":
        return 1
    if args.debate_rounds is not None:
        return int(args.debate_rounds)
    if args.cadence == "weekly":
        return 1
    return int(config.portfolio.max_debate_rounds)


def _format_skip_llm_table(snapshots: Sequence[TickerSnapshot]) -> str:
    lines = [
        "Resumen Capa 0 (--skip-llm):",
        "Ticker      Calidad       DCF intrinseco       Precio  Campos faltantes",
    ]
    for snapshot in snapshots:
        dcf_value = (
            snapshot.dcf.intrinsic_value_per_share
            if snapshot.dcf is not None
            else None
        )
        dcf_text = f"{dcf_value:.2f}" if dcf_value is not None else "N/A"
        price = snapshot.market.current_price
        price_text = f"{price:.2f}" if price is not None else "N/A"
        missing = (
            ", ".join(snapshot.missing_fields)
            if snapshot.missing_fields
            else "Ninguno"
        )
        lines.append(
            f"{snapshot.metadata.ticker:<10}  {snapshot.data_quality:<10}  "
            f"{dcf_text:>15}  {price_text:>10}  {missing}"
        )
    return "\n".join(lines)


def _report_summary_line(report: CommitteeReport) -> str:
    decision = report.manager_decision
    confidence = decision.confidence if decision is not None else "N/A"
    rationale = decision.rationale if decision is not None else (report.error or "N/A")
    return (
        f"{report.ticker}: accion={report.action} | confianza={confidence} | "
        f"calidad={report.data_quality} | llm_calls={report.llm_calls} | "
        f"resumen={rationale}"
    )


def _format_decimal(value: Any, decimals: int = 2) -> str:
    return format_spanish_decimal(value, decimals)


def _format_amount(value: Any, currency: Any, decimals: int = 2) -> str:
    text = _format_decimal(value, decimals)
    if text == NA_VALUE:
        return NA_VALUE
    ccy = str(currency).strip() if currency is not None else ""
    return f"{text} {ccy}" if ccy else text


def _format_compact_amount(value: Any, currency: Any) -> str:
    """Formatea magnitudes grandes en ``mil M`` o ``M`` con coma española."""

    if value is None or isinstance(value, bool):
        return NA_VALUE
    try:
        number = float(value)
    except (TypeError, ValueError):
        return NA_VALUE
    if not math.isfinite(number):
        return NA_VALUE
    magnitude = abs(number)
    ccy = str(currency).strip() if currency is not None else ""
    if magnitude >= 1_000_000_000:
        text = _format_decimal(magnitude / 1_000_000_000, 2)
        compact = f"{text} mil M"
    elif magnitude >= 1_000_000:
        text = _format_decimal(magnitude / 1_000_000, 2)
        compact = f"{text} M"
    else:
        return _format_amount(magnitude, ccy)
    return f"{compact} {ccy}" if ccy else compact


def _format_pct(value: Any, decimals: int = 2) -> str:
    text = _format_decimal(value, decimals)
    return NA_VALUE if text == NA_VALUE else f"{text}%"


def _format_multiple(value: Any, decimals: int = 1) -> str:
    text = _format_decimal(value, decimals)
    return NA_VALUE if text == NA_VALUE else f"{text}x"


_ACTION_PRESENTATION: dict[str, tuple[str, str]] = {
    "MANTENER": ("🟢", "Mantener"),
    "VIGILAR": ("🟢", "Vigilar"),
    "RUIDO": ("⚪", "Ruido"),
    "PROFUNDIZAR": ("🟡", "Profundizar"),
    "REVISAR_TESIS": ("🔴", "Revisar tesis"),
}
_CADENCE_LABELS = {
    "daily": "Diario",
    "weekly": "Semanal",
    "quarterly": "Trimestral",
}
_FIELD_NOTE_LABELS = {
    "short_term_investments": "inversiones a corto plazo",
    "cash_and_equivalents": "efectivo y equivalentes",
    "cash_and_st_investments": "efectivo e inversiones",
    "total_debt": "deuda total",
    "net_debt": "deuda neta",
    "total_equity": "patrimonio neto",
    "shares_diluted": "acciones diluidas",
    "revenue_ttm": "ingresos TTM",
    "revenue_fy_latest": "ingresos del último ejercicio",
    "operating_income_ttm": "beneficio operativo TTM",
    "operating_income_fy_latest": "beneficio operativo del último ejercicio",
    "net_income_ttm": "beneficio neto TTM",
    "net_income_fy_latest": "beneficio neto del último ejercicio",
    "free_cash_flow_ttm": "flujo de caja libre TTM",
    "free_cash_flow_fy_latest": "flujo de caja libre del último ejercicio",
    "eps_ttm": "beneficio por acción TTM",
    "eps_fy_latest": "beneficio por acción del último ejercicio",
    "current_price": "precio actual",
    "market_cap": "capitalización",
    "shares_outstanding": "acciones en circulación",
    "drawdown_52w_pct": "caída 52 semanas",
    "volatility_1y_pct": "volatilidad 1 año",
    "beta": "beta",
    "return_1y_pct": "retorno 1 año",
    "pe_forward": "PER forward",
    "ev_to_ebitda": "EV/EBITDA",
    "fcf_yield_pct": "FCF yield",
    "operating_margin_pct": "margen operativo",
    "net_margin_pct": "margen neto",
    "fcf_margin_pct": "margen de flujo de caja libre",
    "expense_ratio_pct": "TER",
    "aum": "patrimonio",
    "category": "categoría",
    "fund_family": "gestora",
    "yield_pct": "rendimiento",
    "top_holdings": "principales posiciones",
}
_EDGAR_PCT_RE = re.compile(r"\((\d+(?:[.,]\d+)?)\s*%\)")
_ANY_PCT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_CURRENCY_FIELD_RE = re.compile(r"reporting_currency\s*=\s*([A-Za-z]{2,5})")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_FIELD_PATH_RE = re.compile(
    r"\b(?:fundamentals|market|ratios|etf_metrics|metadata|dcf|macro)\.[A-Za-z0-9_]+\b"
)
_KEY_VALUE_RE = re.compile(r"\b[A-Za-z0-9_.]+=(?:[^\s,;)]+)")
_TAG_RE = re.compile(r"<[^>]+>")
_PAREN_RE = re.compile(r"\([^)]*\)")
_SNAKE_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?\s*%?")


def _extract_pct_text(text: str, *, decimals: int = 1) -> str | None:
    match = _EDGAR_PCT_RE.search(text) or _ANY_PCT_RE.search(text)
    if match is None:
        return None
    raw = match.group(1).replace(",", ".")
    try:
        value = float(raw)
    except ValueError:
        return None
    formatted = format_spanish_pct(value, decimals)
    return None if formatted == NA_VALUE else formatted


def _sanitize_generic_note(text: str) -> str | None:
    cleaned = str(text).strip()
    if not cleaned:
        return None
    cleaned = _KEY_VALUE_RE.sub(" ", cleaned)
    cleaned = _TAG_RE.sub(" ", cleaned)
    cleaned = _DATE_RE.sub(" ", cleaned)
    cleaned = _PAREN_RE.sub(" ", cleaned)
    cleaned = _FIELD_PATH_RE.sub(
        lambda match: match.group(0).rsplit(".", 1)[-1].replace("_", " "),
        cleaned,
    )
    cleaned = _SNAKE_TOKEN_RE.sub(
        lambda match: match.group(0).replace("_", " "),
        cleaned,
    )
    cleaned = _NUMBER_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" :;,.-")
    if not cleaned:
        return None
    cleaned = cleaned[0].upper() + cleaned[1:]
    if not cleaned.endswith("."):
        cleaned += "."
    return cleaned


def _translate_warning_note(warning: Any, *, fallback_currency: str | None) -> str | None:
    text = str(warning).strip() if warning is not None else ""
    if not text:
        return None
    lower = text.lower()
    if "info_total_debt_vs_edgar_fy" in lower:
        pct = _extract_pct_text(text)
        return (
            f"Deuda difiere entre SEC y Yahoo ({pct})."
            if pct
            else "Deuda difiere entre SEC y Yahoo."
        )
    if "info_total_cash_vs_edgar_fy" in lower:
        pct = _extract_pct_text(text)
        return (
            f"Efectivo difiere entre SEC y Yahoo ({pct})."
            if pct
            else "Efectivo difiere entre SEC y Yahoo."
        )
    if "risk_free_rate_currency_mismatch" in lower:
        match = _CURRENCY_FIELD_RE.search(text)
        currency = (
            match.group(1).upper()
            if match is not None
            else (fallback_currency or "la divisa de reporte")
        )
        return f"DCF en {currency} usa bono 10Y de EE. UU."
    if "capex atípico" in lower or "capex atipico" in lower:
        pct = _extract_pct_text(text)
        return (
            f"CapEx elevado ({pct} del flujo operativo)."
            if pct
            else "CapEx elevado frente al flujo operativo."
        )
    if "short_term_investments" in lower and "ausente" in lower:
        return "Faltan inversiones a corto plazo; la deuda neta usa solo efectivo."
    return _sanitize_generic_note(text)


def _translate_missing_field_note(field: Any) -> str | None:
    text = str(field).strip() if field is not None else ""
    if not text:
        return None
    if text in ("etf_metrics.aum", "etf_metrics.category"):
        return "Faltan patrimonio y categoría en la fuente."
    if text == "fundamentals.shares_diluted":
        return "Faltan acciones diluidas en la fuente."
    if "." in text and " " not in text:
        tail = text.rsplit(".", 1)[-1]
        label = _FIELD_NOTE_LABELS.get(tail)
        if label is None:
            label = re.sub(r"_", " ", tail).strip()
            label = re.sub(
                r"\b(?:pct|ttm|fy_latest|latest|52w|1y)\b",
                " ",
                label,
                flags=re.IGNORECASE,
            )
            label = re.sub(r"\s+", " ", label).strip() or tail.replace("_", " ")
        return f"Falta {label} en la fuente."
    base = text.split("(", 1)[0].strip()
    label = _FIELD_NOTE_LABELS.get(base)
    if label is None:
        sanitized = _sanitize_generic_note(base)
        if sanitized is None:
            return None
        sanitized = sanitized.rstrip(".")
        sanitized = sanitized[0].lower() + sanitized[1:]
        return f"Falta {sanitized} en la fuente."
    return f"Falta {label} en la fuente."


def _build_report_notes(
    report: CommitteeReport,
    snapshot: TickerSnapshot,
    dcf: Any,
) -> list[str]:
    notes: list[str] = []

    def _add(note: str | None) -> None:
        if note and note not in notes:
            notes.append(note)

    fallback_currency = (
        dcf.currency
        if dcf is not None and getattr(dcf, "currency", None)
        else snapshot.currencies.trading_currency
    )
    for warning in list(snapshot.metadata.reconciliation_warnings):
        _add(
            _translate_warning_note(
                warning, fallback_currency=fallback_currency
            )
        )
    if dcf is not None:
        for warning in list(dcf.warnings):
            _add(
                _translate_warning_note(
                    warning, fallback_currency=fallback_currency
                )
            )
    seen_fields: set[str] = set()
    for field in [*snapshot.missing_fields, *report.missing_fields]:
        key = str(field)
        if key in seen_fields:
            continue
        seen_fields.add(key)
        _add(_translate_missing_field_note(field))
    return notes


def _has_meaningful_memory_comparison(value: Any, cleaned: str) -> bool:
    if value is None:
        return False
    raw = str(value).strip()
    if not raw or raw == NA_VALUE:
        return False
    cleaned_text = str(cleaned).strip()
    if not cleaned_text or cleaned_text in (NA_VALUE, MEMORY_EMPTY_TEXT):
        return False
    lowered = cleaned_text.lower()
    if "sin evaluaciones previas registradas" in lowered:
        return False
    if lowered.startswith("sin historial") or "sin historial previo" in lowered:
        return False
    return True


def _etf_type_label(snapshot: TickerSnapshot) -> str | None:
    etf = snapshot.etf_metrics
    if etf is None or etf.yield_pct is None or isinstance(etf.yield_pct, bool):
        return None
    try:
        yield_value = float(etf.yield_pct)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(yield_value):
        return None
    return "Acumulación" if yield_value == 0.0 else "Distribución"


def _bullet_line(text: str) -> str:
    return f"• {escape_html(text)}"


def _format_financials_period(metadata: Any) -> str:
    basis = metadata.financials_basis
    period = metadata.financials_period_end
    basis_text = str(basis).strip().upper() if basis else ""
    period_text = str(period).strip() if period else ""
    if basis_text and period_text:
        return f"{basis_text} {period_text}"
    return basis_text or period_text or NA_VALUE


def _clean_memory_comparison(value: Any) -> str:
    if value is None:
        return NA_VALUE
    text = str(value).strip()
    if not text:
        return NA_VALUE
    text = _MEMORY_ARROW_NA_RE.sub("", text).strip()
    if MEMORY_EMPTY_TEXT in text:
        return MEMORY_EMPTY_TEXT
    return text or NA_VALUE


def _bullet_lines(items: Sequence[Any] | None, *, limit: int = 3) -> list[str]:
    return format_bullet_lines(items, limit=limit)


def _format_telegram_report_messages(
    report: CommitteeReport,
    snapshot: TickerSnapshot,
    *,
    target_weight_pct: float | None,
    label: str | None = None,
) -> list[str]:
    """Genera la vista previa ejecutiva HTML y escueta para Telegram móvil."""

    decision = report.manager_decision
    dcf = snapshot.dcf
    trading_currency = snapshot.currencies.trading_currency
    dcf_currency = (
        dcf.currency
        if dcf is not None and dcf.currency
        else trading_currency
    )
    intrinsic = dcf.intrinsic_value_per_share if dcf is not None else None
    upside_pct = (
        dcf.assumptions.upside_pct
        if dcf is not None and dcf.assumptions is not None
        else None
    )

    action_key = str(report.action).strip().upper()
    semaforo, action_label = _ACTION_PRESENTATION.get(
        action_key,
        ("⚪", action_key.replace("_", " ").capitalize()),
    )
    ticker_display = f"{label} {report.ticker}" if label else report.ticker
    cadence_label = _CADENCE_LABELS.get(
        str(report.cadence).strip().lower(), str(report.cadence).capitalize()
    )
    confidence = (
        decision.confidence if decision is not None else NA_VALUE
    )
    subtitle_parts = [cadence_label, f"Confianza {confidence}"]
    if report.data_quality in ("partial", "insufficient"):
        subtitle_parts.append("Datos parciales")

    lines: list[str] = [
        f"{semaforo} <b>{escape_html(ticker_display)} · {escape_html(action_label)}</b>",
        escape_html(" · ".join(subtitle_parts)),
        "",
    ]

    if snapshot.metadata.asset_type == "etf":
        etf = snapshot.etf_metrics
        ter = etf.expense_ratio_pct if etf is not None else None
        etf_parts = [
            f"Precio: {_format_amount(snapshot.market.current_price, trading_currency)}"
        ]
        ter_text = format_spanish_pct(ter, 2)
        if ter_text != NA_VALUE:
            etf_parts.append(f"TER: {ter_text}")
        weight_text = format_spanish_pct(target_weight_pct, 1)
        if weight_text != NA_VALUE:
            etf_parts.append(f"Peso: {weight_text}")
        lines.append(_bullet_line(" | ".join(etf_parts)))

        etf_detail_parts: list[str] = []
        etf_type = _etf_type_label(snapshot)
        if etf_type:
            etf_detail_parts.append(f"Tipo: {etf_type}")
        return_1y_text = format_spanish_pct(snapshot.market.return_1y_pct, 1)
        if return_1y_text != NA_VALUE:
            etf_detail_parts.append(f"Retorno 1A: {return_1y_text}")
        drawdown_text = format_spanish_pct(
            snapshot.market.drawdown_52w_pct, 1
        )
        if drawdown_text != NA_VALUE:
            etf_detail_parts.append(f"Caída 52s: {drawdown_text}")
        if etf_detail_parts:
            lines.append(_bullet_line(" | ".join(etf_detail_parts)))
    else:
        price_text = _format_amount(
            snapshot.market.current_price, trading_currency
        )
        dcf_amount_text = _format_amount(intrinsic, dcf_currency)
        upside_text = format_spanish_pct(upside_pct, 1)
        if intrinsic is not None and upside_text != NA_VALUE:
            dcf_segment = f"DCF: {dcf_amount_text} ({upside_text})"
        else:
            dcf_segment = f"DCF: {dcf_amount_text}"
        lines.append(
            _bullet_line(f"Precio: {price_text} | {dcf_segment}")
        )

        assumptions = dcf.assumptions if dcf is not None else None
        if assumptions is not None:
            wacc_text = format_spanish_pct(assumptions.wacc, 1)
            growth_text = format_spanish_pct(
                assumptions.growth_rate_stage1, 1
            )
            terminal_text = format_spanish_pct(
                assumptions.terminal_growth, 1
            )
            lines.append(
                _bullet_line(
                    f"Supuestos: WACC {wacc_text} · crec. {growth_text} "
                    f"→ {terminal_text}"
                )
            )

        ratios = snapshot.ratios
        metric_parts: list[str] = []
        if ratios is not None:
            pe_forward_text = _format_multiple(ratios.pe_forward, 1)
            if pe_forward_text != NA_VALUE:
                metric_parts.append(f"PER fwd: {pe_forward_text}")
            ev_ebitda_text = _format_multiple(ratios.ev_to_ebitda, 1)
            if ev_ebitda_text != NA_VALUE:
                metric_parts.append(f"EV/EBITDA: {ev_ebitda_text}")
            fcf_yield_text = format_spanish_pct(ratios.fcf_yield_pct, 1)
            if fcf_yield_text != NA_VALUE:
                metric_parts.append(f"FCF yield: {fcf_yield_text}")
        if metric_parts:
            lines.append(_bullet_line(" | ".join(metric_parts)))

        balance_parts: list[str] = []
        net_debt_used = (
            assumptions.net_debt_used if assumptions is not None else None
        )
        if net_debt_used is not None and not isinstance(net_debt_used, bool):
            try:
                net_debt_number = float(net_debt_used)
            except (TypeError, ValueError):
                net_debt_number = math.nan
            if math.isfinite(net_debt_number) and net_debt_number != 0:
                if net_debt_number < 0:
                    net_debt_label = "Caja neta"
                    net_debt_amount = abs(net_debt_number)
                else:
                    net_debt_label = "Deuda neta"
                    net_debt_amount = net_debt_number
                compact_amount = _format_compact_amount(
                    net_debt_amount, dcf_currency
                )
                if compact_amount != NA_VALUE:
                    balance_parts.append(
                        f"{net_debt_label}: +{compact_amount}"
                    )
        weight_text = format_spanish_pct(target_weight_pct, 1)
        if weight_text != NA_VALUE:
            balance_parts.append(f"Peso: {weight_text}")
        if balance_parts:
            lines.append(_bullet_line(" | ".join(balance_parts)))

    if decision is not None:
        rationale_text = str(decision.rationale).strip() or NA_VALUE
        lines.extend(["", "<b>Lectura</b>", escape_html(rationale_text)])
        lines.extend(
            [
                "",
                "<b>A favor</b>",
                *_bullet_lines(decision.key_bull_points, limit=3),
                "",
                "<b>En contra</b>",
                *_bullet_lines(decision.key_bear_points, limit=3),
                "",
                "<b>Vigilar</b>",
                *_bullet_lines(decision.next_watchpoints, limit=3),
            ]
        )
    else:
        lines.extend(
            [
                "",
                "<b>Lectura</b>",
                escape_html(
                    "No se pudo completar el comité; revisa los registros."
                ),
            ]
        )

    memory_value = (
        decision.memory_comparison if decision is not None else None
    )
    cleaned_memory = _clean_memory_comparison(memory_value)
    if _has_meaningful_memory_comparison(memory_value, cleaned_memory):
        lines.extend(
            [
                "",
                "<b>Vs. revisión anterior</b>",
                escape_html(cleaned_memory),
            ]
        )

    notes = _build_report_notes(report, snapshot, dcf)
    if notes:
        lines.extend(
            [
                "",
                "<b>Notas</b>",
                *format_bullet_lines(notes, limit=len(notes)),
            ]
        )

    rendered = "\n".join(lines).strip()
    return split_html_message(
        rendered,
        max_length=TELEGRAM_MAX_MESSAGE_LENGTH,
    )


def _send_telegram_messages(settings: Settings, chunks: Sequence[str]) -> list[dict[str, Any]]:
    if not settings.has_telegram_config:
        raise TelegramError(
            "Telegram no configurado: faltan TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID."
        )
    with TelegramClient.from_settings(settings) as client:
        return client.send_messages(list(chunks))


def _write_memory_entry(
    store: MemoryStore,
    report: CommitteeReport,
    snapshot: TickerSnapshot,
) -> None:
    decision = report.manager_decision
    if decision is None:
        return
    entry = MemoryEntry(
        ticker=report.ticker,
        cadence=report.cadence,
        action=decision.action,
        thesis_summary=decision.rationale,
        key_bull_points=list(decision.key_bull_points),
        key_bear_points=list(decision.key_bear_points),
        dcf_intrinsic=(
            snapshot.dcf.intrinsic_value_per_share
            if snapshot.dcf is not None
            else None
        ),
        price_at_review=snapshot.market.current_price,
        data_quality=snapshot.data_quality,
        missing_fields=list(snapshot.missing_fields),
        llm_provider_used=(
            report.providers_used[-1] if report.providers_used else None
        ),
        llm_model_used=report.models_used[-1] if report.models_used else None,
    )
    store.append_entry(entry)


def _configure_llm_backends(
    args: argparse.Namespace,
    settings: Settings,
) -> tuple[LLMClient | None, LLMRouter | None, dict[str, str] | None]:
    models_path = (
        Path(args.models_config)
        if args.models_config is not None
        else DEFAULT_MODELS_CONFIG_PATH
    )
    if not args.single_model and models_path.is_file():
        models_config = load_models_config(models_path)
        llm_router = LLMRouter.from_settings(
            settings,
            models_config,
            min_interval_seconds=float(args.min_llm_interval),
        )
        return None, llm_router, dict(models_config.node_roles)

    if args.single_model and models_path.is_file():
        logger.warning(
            "Modo --single-model: se ignora %s y se usa la cadena "
            "LLM legacy (LLMClient).",
            models_path,
        )
    elif not models_path.is_file():
        logger.warning(
            "No se encontró %s; se usa la cadena LLM legacy (LLMClient).",
            models_path,
        )
    llm_client = LLMClient(
        settings=settings,
        min_interval_seconds=float(args.min_llm_interval),
    )
    return llm_client, None, None


def _scout_signal_reasons(snapshot: TickerSnapshot) -> list[str]:
    """Señales deterministas que justifican gastar LLM en una candidata Scout."""

    reasons: list[str] = []
    dcf = getattr(snapshot, "dcf", None)
    assumptions = getattr(dcf, "assumptions", None) if dcf is not None else None
    upside = (
        getattr(assumptions, "upside_pct", None)
        if assumptions is not None
        else getattr(dcf, "upside_pct", None)
    )
    if upside is not None and not isinstance(upside, bool):
        try:
            upside_number = float(upside)
        except (TypeError, ValueError):
            upside_number = math.nan
        if math.isfinite(upside_number) and upside_number >= 0:
            reasons.append(f"dcf.upside_pct={upside_number:.2f}")

    margin = getattr(dcf, "margin_of_safety_pct", None) if dcf is not None else None
    if margin is not None and not isinstance(margin, bool):
        try:
            margin_number = float(margin)
        except (TypeError, ValueError):
            margin_number = math.nan
        if math.isfinite(margin_number) and margin_number >= 0:
            reasons.append(f"dcf.margin_of_safety_pct={margin_number:.2f}")

    market = getattr(snapshot, "market", None)
    drawdown = getattr(market, "drawdown_52w_pct", None)
    if drawdown is not None and not isinstance(drawdown, bool):
        try:
            drawdown_number = float(drawdown)
        except (TypeError, ValueError):
            drawdown_number = math.nan
        if (
            math.isfinite(drawdown_number)
            and drawdown_number <= SCOUT_DRAWDOWN_SIGNAL_PCT
        ):
            reasons.append(f"drawdown_52w_pct={drawdown_number:.2f}")

    metadata = getattr(snapshot, "metadata", None)
    warnings: list[str] = []
    for attr in ("warnings", "reconciliation_warnings"):
        warnings.extend(str(item).strip() for item in (getattr(metadata, attr, None) or []))
    if dcf is not None:
        warnings.extend(str(item).strip() for item in (getattr(dcf, "warnings", None) or []))
    warnings.extend(
        str(item).strip() for item in (getattr(snapshot, "missing_fields", None) or [])
    )
    warnings = [item for item in warnings if item]
    if warnings:
        reasons.append(f"warnings_evento_calidad={len(warnings)}")

    quality = getattr(snapshot, "data_quality", None)
    if quality and quality != "complete":
        reasons.append(f"data_quality={quality}")
    return reasons


def _scout_discarded_summary_line(ticker: str, snapshot: TickerSnapshot) -> str:
    return (
        f"{ticker}: accion=DESCARTADA_FILTRO | modo=scout | "
        f"calidad={getattr(snapshot, 'data_quality', NA_VALUE)} | "
        "llm_calls=0 | resumen=Sin señales de valoración, drawdown ni "
        "warnings de evento/calidad; 0 llamadas LLM."
    )


def _scout_discarded_report(ticker: str, snapshot: TickerSnapshot) -> CommitteeReport:
    decision = ManagerDecision(
        action="RUIDO",
        confidence="alta",
        rationale=(
            "DESCARTADA_FILTRO: sin señales de valoración, drawdown ni "
            "warnings de evento/calidad; no se ejecutó comité LLM."
        ),
        memory_comparison=MEMORY_EMPTY_TEXT,
        next_watchpoints=["Reevaluar en el próximo Scout semanal."],
        key_bull_points=[],
        key_bear_points=[],
    )
    return CommitteeReport(
        ticker=ticker,
        asset_type=snapshot.metadata.asset_type,
        cadence="weekly",
        metadata=snapshot.metadata,
        data_quality=snapshot.data_quality,
        missing_fields=list(snapshot.missing_fields),
        action="RUIDO",
        manager_decision=decision,
        llm_calls=0,
        providers_used=[],
        models_used=[],
        error=None,
    )


def _log_committee_telemetry(report: CommitteeReport) -> None:
    """Registra telemetría LLM en logs (nunca se muestra en Telegram)."""

    providers = (
        ", ".join(str(item) for item in report.providers_used)
        if report.providers_used
        else NA_VALUE
    )
    models = (
        ", ".join(str(item) for item in report.models_used)
        if report.models_used
        else NA_VALUE
    )
    logger.info(
        "Telemetría comité %s: llm_calls=%d | proveedores=%s | modelos=%s",
        report.ticker,
        report.llm_calls,
        providers,
        models,
    )


def _deliver_telegram_report(
    report: CommitteeReport,
    snapshot: TickerSnapshot,
    *,
    settings: Settings,
    args: argparse.Namespace,
    target_weight_pct: float | None,
    label: str | None = None,
) -> None:
    chunks = _format_telegram_report_messages(
        report,
        snapshot,
        target_weight_pct=target_weight_pct,
        label=label,
    )
    if args.dry_run:
        label_prefix = f"{label} " if label else ""
        print(
            f"[DRY-RUN] Vista previa Telegram {label_prefix}{report.ticker} "
            f"({len(chunks)} mensaje(s)):"
        )
        for chunk in chunks:
            print(chunk)
        return
    try:
        _send_telegram_messages(settings, chunks)
    except Exception as exc:
        error_text = _safe_error(exc, settings)
        logger.warning(
            "No se pudo enviar Telegram para %s: %s",
            report.ticker,
            error_text,
        )


def _select_watchlist_items(
    config: WatchlistConfig,
    tickers_csv: str | None,
) -> tuple[list[WatchlistItem], list[str]]:
    if not tickers_csv:
        return list(config.watchlist), []
    requested: list[str] = []
    for raw in tickers_csv.split(","):
        ticker = raw.strip().upper()
        if ticker and ticker not in requested:
            requested.append(ticker)
    if not requested:
        raise ValueError("--tickers no contiene tickers válidos.")
    by_ticker = {item.ticker.upper(): item for item in config.watchlist}
    selected: list[WatchlistItem] = []
    unknown: list[str] = []
    for ticker in requested:
        item = by_ticker.get(ticker)
        if item is None:
            unknown.append(ticker)
        else:
            selected.append(item)
    return selected, unknown


def _run_scout_mode(args: argparse.Namespace, settings: Settings) -> int:
    try:
        watchlist_config = load_watchlist_config(args.watchlist)
        active_items = [
            item for item in watchlist_config.watchlist if item.active
        ]
        if not active_items:
            print(
                "Scout desactivado: no hay candidatas activas en la watchlist."
            )
            return 0
        active_config = watchlist_config.model_copy(
            update={"watchlist": active_items}
        )
        selected, unknown_tickers = _select_watchlist_items(
            active_config, args.tickers
        )
    except (OSError, ValueError) as exc:
        print(
            redact_secrets(
                f"Error de configuración de watchlist: {exc}",
                settings.secret_values(),
            ),
            file=sys.stderr,
        )
        return 2
    except Exception as exc:  # pragma: no cover - YAML/validación defensiva
        print(
            redact_secrets(
                f"Error de configuración de watchlist: {type(exc).__name__}: {exc}",
                settings.secret_values(),
            ),
            file=sys.stderr,
        )
        return 2

    failures: list[dict[str, str]] = [
        {
            "ticker": ticker,
            "error": "Ticker no encontrado en la watchlist.",
        }
        for ticker in unknown_tickers
    ]
    for failure in failures:
        logger.warning("Ticker %s omitido: %s", failure["ticker"], failure["error"])

    if args.skip_llm:
        snapshots: list[TickerSnapshot] = []
        risk_free_map = _load_risk_free_rate_map(args)
        for candidate in selected:
            try:
                snapshot = _load_snapshot(
                    candidate,
                    settings,
                    args.cache_dir,
                    risk_free_rate_by_currency=risk_free_map,
                )
            except Exception as exc:
                error_text = _safe_error(exc, settings)
                failures.append({"ticker": candidate.ticker, "error": error_text})
                logger.error("Capa 0 falló para %s: %s", candidate.ticker, error_text)
                continue
            snapshots.append(snapshot)
        if snapshots:
            print(_format_skip_llm_table(snapshots))
        for failure in failures:
            print(f"FALLO {failure['ticker']}: {failure['error']}", file=sys.stderr)
        return 0 if snapshots and not failures else 1

    memory_store = MemoryStore(args.memory_dir)
    rounds = int(args.debate_rounds) if args.debate_rounds is not None else 1
    reports: list[CommitteeReport] = []
    discarded_lines: list[str] = []
    processed = 0
    risk_free_map = _load_risk_free_rate_map(args)
    llm_client: LLMClient | None = None
    llm_router: LLMRouter | None = None
    node_roles: dict[str, str] | None = None
    llm_ready = False

    try:
        for candidate in selected:
            try:
                snapshot = _load_snapshot(
                    candidate,
                    settings,
                    args.cache_dir,
                    risk_free_rate_by_currency=risk_free_map,
                )
            except Exception as exc:
                error_text = _safe_error(exc, settings)
                failures.append({"ticker": candidate.ticker, "error": error_text})
                logger.error("Capa 0 falló para %s: %s", candidate.ticker, error_text)
                continue

            signal_reasons = _scout_signal_reasons(snapshot)
            if not signal_reasons:
                discarded_lines.append(
                    _scout_discarded_summary_line(candidate.ticker, snapshot)
                )
                if args.notify_ruido:
                    _deliver_telegram_report(
                        _scout_discarded_report(candidate.ticker, snapshot),
                        snapshot,
                        settings=settings,
                        args=args,
                        target_weight_pct=None,
                        label="SCOUT",
                    )
                continue

            if not llm_ready:
                try:
                    llm_client, llm_router, node_roles = _configure_llm_backends(
                        args, settings
                    )
                except Exception as exc:
                    error_text = _safe_error(exc, settings)
                    print(
                        redact_secrets(
                            f"Error de configuración LLM: {error_text}",
                            settings.secret_values(),
                        ),
                        file=sys.stderr,
                    )
                    return 2
                llm_ready = True

            try:
                report = run_committee(
                    snapshot,
                    cadence="weekly",
                    llm_client=llm_client,
                    llm_router=llm_router,
                    node_roles=node_roles,
                    memory_store=memory_store,
                    ticker=candidate.ticker,
                    target_weight_pct=None,
                    thesis_notes=candidate.thesis_notes,
                    debate_rounds=rounds,
                )
            except Exception as exc:
                error_text = _safe_error(exc, settings)
                failures.append({"ticker": candidate.ticker, "error": error_text})
                logger.error("Comité falló para %s: %s", candidate.ticker, error_text)
                continue
            _log_committee_telemetry(report)

            if report.error or report.manager_decision is None:
                failure_error = report.error or "El comité no produjo ManagerDecision."
                failures.append({"ticker": candidate.ticker, "error": failure_error})
                logger.error(
                    "Comité sin decisión para %s: %s",
                    candidate.ticker,
                    failure_error,
                )
                reports.append(report)
                continue

            processed += 1
            reports.append(report)

            if not args.skip_memory_write:
                try:
                    _write_memory_entry(memory_store, report, snapshot)
                except Exception as exc:
                    error_text = _safe_error(exc, settings)
                    logger.warning(
                        "No se pudo escribir memoria de %s: %s",
                        candidate.ticker,
                        error_text,
                    )

            should_notify = not (
                report.action == "RUIDO" and not args.notify_ruido
            )
            if not should_notify:
                logger.info(
                    "Notificación Telegram omitida para %s (acción RUIDO).",
                    report.ticker,
                )
                continue
            _deliver_telegram_report(
                report,
                snapshot,
                settings=settings,
                args=args,
                target_weight_pct=None,
                label="SCOUT",
            )
    finally:
        if llm_router is not None:
            llm_router.close()
        if llm_client is not None:
            llm_client.close()

    for report in reports:
        print(_report_summary_line(report))
    for line in discarded_lines:
        print(line)
    for failure in failures:
        print(f"FALLO {failure['ticker']}: {failure['error']}", file=sys.stderr)

    if not failures and (processed > 0 or discarded_lines):
        return 0
    if not reports and not discarded_lines and not failures:
        print("No se procesó ningún candidato Scout.", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    _reconfigure_stdio_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)

    if (
        isinstance(args.min_llm_interval, bool)
        or not math.isfinite(float(args.min_llm_interval))
        or float(args.min_llm_interval) < 0
    ):
        print(
            "Error: --min-llm-interval debe ser un número finito >= 0.",
            file=sys.stderr,
        )
        return 2

    try:
        settings = load_settings()
    except Exception as exc:  # pragma: no cover - error de entorno defensivo
        print(f"Error cargando entorno/.env: {type(exc).__name__}", file=sys.stderr)
        return 2

    configure_logging(level=logging.INFO, secrets=settings.secret_values())

    if args.mode == "scout":
        return _run_scout_mode(args, settings)

    try:
        config_path = _resolve_config_path(args.config)
        config = load_portfolio_config(config_path)
        selected, unknown_tickers = _select_positions(config, args.tickers)
    except (OSError, ValueError) as exc:
        print(
            redact_secrets(f"Error de configuración: {exc}", settings.secret_values()),
            file=sys.stderr,
        )
        return 2
    except Exception as exc:  # pragma: no cover - YAML/validación defensiva
        print(
            redact_secrets(
                f"Error de configuración: {type(exc).__name__}: {exc}",
                settings.secret_values(),
            ),
            file=sys.stderr,
        )
        return 2

    failures: list[dict[str, str]] = [
        {
            "ticker": ticker,
            "error": "Ticker no encontrado en la configuración de cartera.",
        }
        for ticker in unknown_tickers
    ]
    for failure in failures:
        logger.warning("Ticker %s omitido: %s", failure["ticker"], failure["error"])

    omitted_etfs: list[str] = []
    if args.cadence == "daily" and not args.include_etfs:
        kept_positions: list[PositionConfig] = []
        for position in selected:
            if position.asset_type == "etf":
                omitted_etfs.append(position.ticker)
                print(
                    f"Aviso: ETF {position.ticker} omitido en cadencia daily "
                    "(usa --include-etfs para incluirlo)."
                )
            else:
                kept_positions.append(position)
        selected = kept_positions

    if args.skip_llm:
        snapshots: list[TickerSnapshot] = []
        risk_free_map = _load_risk_free_rate_map(args)
        for position in selected:
            try:
                snapshot = _load_snapshot(
                    position,
                    settings,
                    args.cache_dir,
                    risk_free_rate_by_currency=risk_free_map,
                )
            except Exception as exc:
                error_text = _safe_error(exc, settings)
                failures.append({"ticker": position.ticker, "error": error_text})
                logger.error("Capa 0 falló para %s: %s", position.ticker, error_text)
                continue
            snapshots.append(snapshot)
        if snapshots:
            print(_format_skip_llm_table(snapshots))
        for failure in failures:
            print(f"FALLO {failure['ticker']}: {failure['error']}", file=sys.stderr)
        return 0 if (snapshots or omitted_etfs) and not failures else 1

    if not selected:
        for failure in failures:
            print(f"FALLO {failure['ticker']}: {failure['error']}", file=sys.stderr)
        return 0 if omitted_etfs and not failures else 1

    memory_store = MemoryStore(args.memory_dir)
    rounds = _resolve_debate_rounds(args, config)
    reports: list[CommitteeReport] = []
    processed = 0
    risk_free_map = _load_risk_free_rate_map(args)
    llm_client: LLMClient | None = None
    llm_router: LLMRouter | None = None
    node_roles: dict[str, str] | None = None
    if not args.skip_llm:
        try:
            llm_client, llm_router, node_roles = _configure_llm_backends(
                args, settings
            )
        except Exception as exc:
            error_text = _safe_error(exc, settings)
            print(
                redact_secrets(
                    f"Error de configuración LLM: {error_text}",
                    settings.secret_values(),
                ),
                file=sys.stderr,
            )
            return 2

    try:
        for position in selected:
            try:
                snapshot = _load_snapshot(
                    position,
                    settings,
                    args.cache_dir,
                    risk_free_rate_by_currency=risk_free_map,
                )
            except Exception as exc:
                error_text = _safe_error(exc, settings)
                failures.append({"ticker": position.ticker, "error": error_text})
                logger.error("Capa 0 falló para %s: %s", position.ticker, error_text)
                continue

            try:
                report = run_committee(
                    snapshot,
                    cadence=args.cadence,
                    llm_client=llm_client,
                    llm_router=llm_router,
                    node_roles=node_roles,
                    memory_store=memory_store,
                    ticker=position.ticker,
                    target_weight_pct=position.target_weight_pct,
                    thesis_notes=position.thesis_notes,
                    debate_rounds=rounds,
                    price_move_alert_pct=config.cadence.daily.price_move_alert_pct,
                    drawdown_52w_alert_pct=config.cadence.daily.drawdown_52w_alert_pct,
                )
            except Exception as exc:
                error_text = _safe_error(exc, settings)
                failures.append({"ticker": position.ticker, "error": error_text})
                logger.error("Comité falló para %s: %s", position.ticker, error_text)
                continue
            _log_committee_telemetry(report)

            if report.error or report.manager_decision is None:
                failure_error = report.error or "El comité no produjo ManagerDecision."
                failures.append(
                    {"ticker": position.ticker, "error": failure_error}
                )
                logger.error("Comité sin decisión para %s: %s", position.ticker, failure_error)
                reports.append(report)
                continue

            processed += 1
            reports.append(report)

            if not args.skip_memory_write:
                try:
                    _write_memory_entry(memory_store, report, snapshot)
                except Exception as exc:
                    error_text = _safe_error(exc, settings)
                    logger.warning(
                        "No se pudo escribir memoria de %s: %s",
                        position.ticker,
                        error_text,
                    )

            should_notify = not (
                report.action == "RUIDO" and not args.notify_ruido
            )
            if not should_notify:
                logger.info(
                    "Notificación Telegram omitida para %s (acción RUIDO).",
                    report.ticker,
                )
                continue

            _deliver_telegram_report(
                report,
                snapshot,
                settings=settings,
                args=args,
                target_weight_pct=position.target_weight_pct,
            )
    finally:
        if llm_router is not None:
            llm_router.close()
        if llm_client is not None:
            llm_client.close()

    for report in reports:
        print(_report_summary_line(report))
    for failure in failures:
        print(f"FALLO {failure['ticker']}: {failure['error']}", file=sys.stderr)

    if not reports and not failures and not omitted_etfs:
        print("No se procesó ningún ticker.", file=sys.stderr)
        return 1
    return 0 if not failures and (processed > 0 or omitted_etfs) else 1


__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_CADENCE",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_MEMORY_DIR",
    "DEFAULT_MIN_LLM_INTERVAL",
    "DEFAULT_MODELS_CONFIG_PATH",
    "DEFAULT_MODE",
    "DEFAULT_WATCHLIST_PATH",
    "SCOUT_DRAWDOWN_SIGNAL_PCT",
    "build_parser",
    "main",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
