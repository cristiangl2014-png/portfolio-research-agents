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
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents.graph import run_committee
from src.agents.llm_client import LLMClient
from src.agents.schemas import CommitteeReport
from src.config import (
    PortfolioConfig,
    PositionConfig,
    Settings,
    load_portfolio_config,
    load_settings,
)
from src.data.router import fetch_ticker_bundle
from src.memory.store import MemoryEntry, MemoryStore
from src.notify.formatter import format_payload
from src.notify.telegram import TelegramClient, TelegramError
from src.quant.schemas import TickerSnapshot
from src.quant.snapshot import build_snapshot
from src.utils import configure_logging, redact_secrets

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config/portfolio.local.yaml")
DEFAULT_CADENCE = "weekly"
DEFAULT_MIN_LLM_INTERVAL = 4.0
DEFAULT_MEMORY_DIR = Path("memory")
DEFAULT_CACHE_DIR = Path("data/cache")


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


def _build_notification_payload(
    report: CommitteeReport,
    *,
    dry_run: bool,
) -> dict[str, Any]:
    decision = report.manager_decision
    message = {
        "ticker": report.ticker,
        "accion": report.action,
        "confianza": decision.confidence if decision is not None else "N/A",
        "calidad_datos": report.data_quality,
        "campos_faltantes": report.missing_fields or "Ninguno",
        "resumen": decision.rationale if decision is not None else report.error or "N/A",
        "comparacion_memoria": (
            decision.memory_comparison if decision is not None else "N/A"
        ),
        "puntos_clave_bull": (
            decision.key_bull_points if decision is not None else []
        ),
        "puntos_clave_bear": (
            decision.key_bear_points if decision is not None else []
        ),
        "siguientes_observaciones": (
            decision.next_watchpoints if decision is not None else []
        ),
        "llamadas_llm": report.llm_calls,
        "proveedores_usados": report.providers_used or "N/A",
        "modelos_usados": report.models_used or "N/A",
    }
    return {
        "title": f"Comité {report.ticker} — {report.cadence}",
        "run_mode": "dry_run" if dry_run else "live",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "messages": [message],
        "warnings": list(report.metadata.reconciliation_warnings),
        "failed_tickers": [],
    }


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
    if not args.skip_llm:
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

            payload = _build_notification_payload(report, dry_run=args.dry_run)
            chunks = format_payload(payload)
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
    "build_parser",
    "main",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
