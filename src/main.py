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
    format_spanish_decimal,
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
) -> TickerSnapshot:
    bundle = fetch_ticker_bundle(
        position.ticker,
        position.asset_type,
        sec_user_agent=settings.sec_user_agent,
        api_keys=_api_keys_from_settings(settings),
        cache_dir=Path(cache_dir),
    )
    return build_snapshot(bundle)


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


def _bullet_lines(items: Sequence[Any] | None, *, limit: int) -> list[str]:
    rendered: list[str] = []
    for item in list(items or [])[:limit]:
        text = str(item).strip() if item is not None else ""
        if text:
            rendered.append(f"• {escape_html(text)}")
    return rendered or ["• Ninguno"]


def _format_telegram_report_messages(
    report: CommitteeReport,
    snapshot: TickerSnapshot,
    *,
    target_weight_pct: float | None,
    label: str | None = None,
) -> list[str]:
    """Genera la vista previa HTML estructurada y escueta para Telegram móvil."""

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

    label_prefix = f"{label} " if label else ""
    lines: list[str] = [
        f"<b>Comité {escape_html(label_prefix + report.ticker)} — "
        f"{escape_html(report.cadence)}</b>",
        f"• <b>Acción</b>: {escape_html(report.action)}",
        "• <b>Confianza</b>: "
        f"{escape_html(decision.confidence if decision is not None else NA_VALUE)}",
        f"• <b>Calidad datos</b>: {escape_html(report.data_quality)}",
        "",
        "<b>Cifras Capa 0</b>",
        "• <b>Precio actual</b>: "
        f"{escape_html(_format_amount(snapshot.market.current_price, trading_currency))}",
        "• <b>DCF intrínseco</b>: "
        f"{escape_html(_format_amount(intrinsic, dcf_currency))}",
        f"• <b>Upside DCF</b>: {escape_html(_format_pct(upside_pct))}",
    ]

    if snapshot.metadata.asset_type == "etf":
        etf = snapshot.etf_metrics
        ter = etf.expense_ratio_pct if etf is not None else None
        yield_pct = etf.yield_pct if etf is not None else None
        lines.append(f"• <b>TER</b>: {escape_html(_format_pct(ter))}")
        lines.append(
            f"• <b>Yield</b>: {escape_html(_format_pct(yield_pct))}"
        )
    else:
        net_debt_assumptions = (
            dcf.assumptions if dcf is not None else None
        )
        net_debt_used = (
            net_debt_assumptions.net_debt_used
            if net_debt_assumptions is not None
            else None
        )
        if net_debt_used is not None:
            try:
                net_debt_number = float(net_debt_used)
            except (TypeError, ValueError):
                net_debt_number = None
            if (
                net_debt_number is not None
                and math.isfinite(net_debt_number)
                and net_debt_number != 0
            ):
                if net_debt_number < 0:
                    net_debt_label = "Caja neta"
                    net_debt_amount = abs(net_debt_number)
                else:
                    net_debt_label = "Deuda neta"
                    net_debt_amount = net_debt_number
                lines.append(
                    f"• <b>{net_debt_label}</b>: "
                    f"{escape_html(_format_compact_amount(net_debt_amount, dcf_currency))}"
                )
        lines.append(
            "• <b>Periodo financiero</b>: "
            f"{escape_html(_format_financials_period(snapshot.metadata))}"
        )

    lines.append(
        f"• <b>Peso objetivo</b>: {escape_html(_format_pct(target_weight_pct, 1))}"
    )

    rationale = (
        decision.rationale
        if decision is not None
        else (report.error or NA_VALUE)
    )
    summary_text = str(rationale).strip() or NA_VALUE
    lines.extend(["", "<b>Resumen</b>", escape_html(summary_text)])

    bull_points = decision.key_bull_points if decision is not None else []
    bear_points = decision.key_bear_points if decision is not None else []
    lines.extend(
        ["", "<b>A favor (Bull)</b>", *_bullet_lines(bull_points, limit=5)]
    )
    lines.extend(
        ["", "<b>En contra (Bear)</b>", *_bullet_lines(bear_points, limit=5)]
    )

    memory_value = (
        decision.memory_comparison if decision is not None else NA_VALUE
    )
    lines.extend(
        [
            "",
            "<b>Memoria previa</b>",
            escape_html(_clean_memory_comparison(memory_value)),
        ]
    )

    watchpoints = decision.next_watchpoints if decision is not None else []
    lines.extend(
        [
            "",
            "<b>Próximos puntos a vigilar</b>",
            *_bullet_lines(watchpoints, limit=5),
        ]
    )

    reconciliation_warnings = list(snapshot.metadata.reconciliation_warnings)
    dcf_warnings = list(dcf.warnings) if dcf is not None else []
    missing_fields = (
        list(snapshot.missing_fields)
        if snapshot.missing_fields
        else list(report.missing_fields)
    )
    alert_lines: list[str] = []
    for warning in reconciliation_warnings:
        text = str(warning).strip()
        if text:
            alert_lines.append(
                f"• <b>Reconciliación</b>: {escape_html(text)}"
            )
    for warning in dcf_warnings:
        text = str(warning).strip()
        if text:
            alert_lines.append(f"• <b>DCF</b>: {escape_html(text)}")
    if missing_fields:
        alert_lines.append(
            "• <b>Campos faltantes</b>: "
            f"{escape_html(', '.join(str(item) for item in missing_fields))}"
        )
    if alert_lines:
        lines.extend(["", "<b>Alertas / faltantes</b>", *alert_lines])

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
    lines.append(
        f"• <b>LLM</b>: llm_calls={report.llm_calls} | "
        f"proveedores={escape_html(providers)} | "
        f"modelos={escape_html(models)}"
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
        selected, unknown_tickers = _select_watchlist_items(
            watchlist_config, args.tickers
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
        for candidate in selected:
            try:
                snapshot = _load_snapshot(candidate, settings, args.cache_dir)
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
    llm_client: LLMClient | None = None
    llm_router: LLMRouter | None = None
    node_roles: dict[str, str] | None = None
    llm_ready = False

    try:
        for candidate in selected:
            try:
                snapshot = _load_snapshot(candidate, settings, args.cache_dir)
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
        for position in selected:
            try:
                snapshot = _load_snapshot(position, settings, args.cache_dir)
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
                snapshot = _load_snapshot(position, settings, args.cache_dir)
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
