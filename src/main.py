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
from src.agents.schemas import CommitteeReport
from src.config import (
    PortfolioConfig,
    PositionConfig,
    Settings,
    load_models_config,
    load_portfolio_config,
    load_settings,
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
    position: PositionConfig,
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

    lines: list[str] = [
        f"<b>Comité {escape_html(report.ticker)} — {escape_html(report.cadence)}</b>",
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
        return 0 if snapshots and not failures else 1

    memory_store = MemoryStore(args.memory_dir)
    rounds = _resolve_debate_rounds(args, config)
    reports: list[CommitteeReport] = []
    processed = 0
    llm_client: LLMClient | None = None
    llm_router: LLMRouter | None = None
    node_roles: dict[str, str] | None = None
    if not args.skip_llm:
        models_path = (
            Path(args.models_config)
            if args.models_config is not None
            else DEFAULT_MODELS_CONFIG_PATH
        )
        if not args.single_model and models_path.is_file():
            try:
                models_config = load_models_config(models_path)
                llm_router = LLMRouter.from_settings(
                    settings,
                    models_config,
                    min_interval_seconds=float(args.min_llm_interval),
                )
                node_roles = dict(models_config.node_roles)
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
        else:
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

            chunks = _format_telegram_report_messages(
                report,
                snapshot,
                target_weight_pct=position.target_weight_pct,
            )
            if args.dry_run:
                print(
                    f"[DRY-RUN] Vista previa Telegram {report.ticker} "
                    f"({len(chunks)} mensaje(s)):"
                )
                for chunk in chunks:
                    print(chunk)
            else:
                try:
                    _send_telegram_messages(settings, chunks)
                except Exception as exc:
                    error_text = _safe_error(exc, settings)
                    logger.warning(
                        "No se pudo enviar Telegram para %s: %s",
                        position.ticker,
                        error_text,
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

    if not reports and not failures:
        print("No se procesó ningún ticker.", file=sys.stderr)
        return 1
    return 0 if processed > 0 and not failures else 1


__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_CADENCE",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_MEMORY_DIR",
    "DEFAULT_MIN_LLM_INTERVAL",
    "DEFAULT_MODELS_CONFIG_PATH",
    "build_parser",
    "main",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
