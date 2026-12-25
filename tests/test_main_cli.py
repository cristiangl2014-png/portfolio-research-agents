"""Tests offline de la CLI `src/main.py` (sin red ni Telegram real)."""

from __future__ import annotations

import copy
import io
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from src import main as main_module
from src.agents.llm_client import LLMAllProvidersError, LLMResponse
from src.agents.schemas import (
    CommitteeReport,
    DebateArgument,
    FundamentalAnalysisOutput,
    ManagerDecision,
    NewsTriageOutput,
)
from src.config import Settings
from src.memory.store import MemoryStore
from src.notify.formatter import format_payload
from src.quant.snapshot import build_snapshot

FIXTURES = Path(__file__).parent / "fixtures" / "layer0"
DUMMY_TELEGRAM_TOKEN = "123456:TEST-ONLY-DUMMY-TOKEN"


class _FakeLLMClient:
    def __init__(
        self,
        *,
        triage_material: bool = True,
        manager_action: str = "VIGILAR",
        manager_rationale: str = "Resumen de decisión de prueba.",
        memory_comparison: str = "Sin historial previo.",
        key_bull_points: list[str] | None = None,
        key_bear_points: list[str] | None = None,
        next_watchpoints: list[str] | None = None,
    ) -> None:
        self.triage_material = triage_material
        self.manager_action = manager_action
        self.manager_rationale = manager_rationale
        self.memory_comparison = memory_comparison
        self.key_bull_points = (
            list(key_bull_points)
            if key_bull_points is not None
            else ["Bull clave."]
        )
        self.key_bear_points = (
            list(key_bear_points)
            if key_bear_points is not None
            else ["Bear clave."]
        )
        self.next_watchpoints = (
            list(next_watchpoints)
            if next_watchpoints is not None
            else ["Observar próximos resultados."]
        )
        self.calls: list[SimpleNamespace] = []
        self.closed = False

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[Any],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2000,
    ):
        self.calls.append(
            SimpleNamespace(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema=schema,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        response = LLMResponse(text="{}", provider="fake", model="fake-model")
        if schema is NewsTriageOutput:
            parsed = NewsTriageOutput(
                has_material_event=self.triage_material,
                material_headlines=(),
                summary=(
                    "Evento material simulado."
                    if self.triage_material
                    else "Sin evento material, solo ruido."
                ),
            )
        elif schema is FundamentalAnalysisOutput:
            parsed = FundamentalAnalysisOutput(
                period_summary="Periodo de prueba.",
                strengths=["Fortaleza de prueba."],
                red_flags=["Riesgo de prueba."],
                data_caveats=["N/A si falta un dato."],
            )
        elif schema is DebateArgument:
            is_bear = "Abogado del Diablo" in system_prompt
            parsed = DebateArgument(
                side="bear" if is_bear else "bull",
                thesis_points=["Punto de prueba."],
                evidence_cited=["market.current_price"],
                biggest_risk_or_catalyst="Riesgo o catalizador de prueba.",
            )
        elif schema is ManagerDecision:
            parsed = ManagerDecision(
                action=self.manager_action,
                confidence="media",
                rationale=self.manager_rationale,
                memory_comparison=self.memory_comparison,
                next_watchpoints=list(self.next_watchpoints),
                key_bull_points=list(self.key_bull_points),
                key_bear_points=list(self.key_bear_points),
            )
        else:  # pragma: no cover
            raise AssertionError(f"schema no esperado: {schema}")
        return parsed, response

    def close(self) -> None:
        self.closed = True


class _FakeTelegramClient:
    instances: list["_FakeTelegramClient"] = []

    def __init__(self) -> None:
        self.sent: list[list[str]] = []

    @classmethod
    def from_settings(cls, settings: Settings) -> "_FakeTelegramClient":
        instance = cls()
        cls.instances.append(instance)
        return instance

    def __enter__(self) -> "_FakeTelegramClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def send_messages(self, messages: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        self.sent.append(list(messages))
        return [{"ok": True} for _ in messages]


def _write_config(tmp_path: Path, positions: list[dict[str, Any]]) -> Path:
    data = {
        "portfolio": {
            "name": "Cartera Test",
            "base_currency_note": "EUR",
            "max_debate_rounds": 2,
        },
        "cadence": {
            "daily": {
                "enabled": True,
                "use_llm": False,
                "price_move_alert_pct": 5.0,
                "drawdown_52w_alert_pct": 20.0,
            },
            "weekly": {"enabled": True, "use_llm": False},
            "quarterly": {
                "enabled": True,
                "use_llm": True,
                "trigger_on_new_filing": True,
            },
        },
        "positions": positions,
        "alerts": {
            "telegram_enabled": True,
            "send_on_data_errors": True,
            "send_heartbeat_when_no_alerts": False,
        },
    }
    path = tmp_path / "portfolio.test.yaml"
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _position(ticker: str, asset_type: str = "equity_us", weight: float = 100.0) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "asset_type": asset_type,
        "target_weight_pct": weight,
        "thesis_notes": "Tesis de prueba sin datos sensibles.",
    }


def _bundle_for(ticker: str, asset_type: str = "equity_us") -> dict[str, Any]:
    bundle = json.loads(
        (FIXTURES / "equity_us_complete.json").read_text(encoding="utf-8")
    )
    bundle = copy.deepcopy(bundle)
    bundle["ticker"] = ticker
    bundle["asset_type"] = asset_type
    return bundle


def _extract_preview(out: str) -> str:
    """Extrae solo el bloque de vista previa Telegram del stdout CLI."""

    lines = out.splitlines()
    preview_lines: list[str] = []
    in_preview = False
    for line in lines:
        if line.startswith("[DRY-RUN] Vista previa Telegram"):
            in_preview = True
            continue
        if in_preview:
            if re.match(r"^[^\n<]+: accion=", line):
                break
            preview_lines.append(line)
    return "\n".join(preview_lines)


def _write_models_yaml(tmp_path: Path, *, risk_free_map: dict[str, float]) -> Path:
    data = {
        "risk_free_rate_by_currency": risk_free_map,
        "roles": {
            "bulk": [{"provider": "gemini", "model": "test-bulk-model"}],
            "critical": [{"provider": "gemini", "model": "test-critical-model"}],
        },
        "node_roles": {
            "triage_news": "bulk",
            "fundamental_analyst": "bulk",
            "debate_bull": "bulk",
            "debate_bear": "critical",
            "manager": "critical",
        },
    }
    path = tmp_path / "models.test.yaml"
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def test_skip_llm_prints_layer0_table_without_llm_or_memory(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_config(
        tmp_path,
        [
            _position("EXUS", weight=60.0),
            _position("EMPTY", asset_type="equity_intl", weight=40.0),
        ],
    )
    settings = Settings.from_env(env={"SEC_USER_AGENT": "Test test@example.com"})
    monkeypatch.setattr(main_module, "load_settings", lambda: settings)

    def fake_fetch(ticker: str, asset_type: str, **kwargs: Any) -> dict[str, Any]:
        if ticker == "EMPTY":
            bundle = _bundle_for(ticker, asset_type)
            bundle["market"] = {}
            bundle["fundamentals"] = {}
            bundle["headlines"] = []
            return bundle
        return _bundle_for(ticker, asset_type)

    monkeypatch.setattr(main_module, "fetch_ticker_bundle", fake_fetch)

    def fail_llm(*args: Any, **kwargs: Any):
        raise AssertionError("--skip-llm no debe crear LLMClient")

    monkeypatch.setattr(main_module, "LLMClient", fail_llm)
    memory_dir = tmp_path / "memory"
    cache_dir = tmp_path / "cache"

    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--skip-llm",
            "--memory-dir",
            str(memory_dir),
            "--cache-dir",
            str(cache_dir),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "Resumen Capa 0 (--skip-llm)" in captured.out
    assert "EXUS" in captured.out and "EMPTY" in captured.out
    assert "complete" in captured.out and "insufficient" in captured.out
    assert "N/A" in captured.out  # DCF ausente del ticker sin datos
    assert not memory_dir.exists()


def test_dry_run_formats_preview_writes_memory_and_never_calls_telegram(
    tmp_path: Path,
    monkeypatch,
    capsys,
    caplog,
) -> None:
    config_path = _write_config(tmp_path, [_position("EXUS")])
    settings = Settings.from_env(
        env={
            "TELEGRAM_BOT_TOKEN": DUMMY_TELEGRAM_TOKEN,
            "TELEGRAM_CHAT_ID": "999999",
        }
    )
    monkeypatch.setattr(main_module, "load_settings", lambda: settings)
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: _bundle_for(ticker, asset_type),
    )
    fake_llm = _FakeLLMClient(triage_material=True, manager_action="PROFUNDIZAR")
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)

    class _ExplodingTelegram:
        @classmethod
        def from_settings(cls, settings: Settings):
            raise AssertionError("--dry-run no debe instanciar TelegramClient")

    monkeypatch.setattr(main_module, "TelegramClient", _ExplodingTelegram)
    memory_dir = tmp_path / "memory"

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="src.main"):
        rc = main_module.main(
            [
                "--config",
                str(config_path),
                "--cadence",
                "weekly",
                "--tickers",
                "EXUS",
                "--dry-run",
                "--single-model",
                "--min-llm-interval",
                "0",
                "--memory-dir",
                str(memory_dir),
                "--cache-dir",
                str(tmp_path / "cache"),
            ]
        )
    captured = capsys.readouterr()
    assert rc == 0
    assert "[DRY-RUN] Vista previa Telegram EXUS" in captured.out
    assert "accion=PROFUNDIZAR" in captured.out
    assert "<b>" in captured.out  # vista previa HTML del formatter
    preview = _extract_preview(captured.out)
    assert "llm_calls" not in preview
    assert "proveedores=" not in preview
    assert "modelos=" not in preview
    assert any(
        "llm_calls=5" in record.getMessage()
        and "proveedores=fake" in record.getMessage()
        and "modelos=fake-model" in record.getMessage()
        for record in caplog.records
    )
    assert DUMMY_TELEGRAM_TOKEN not in captured.out
    assert DUMMY_TELEGRAM_TOKEN not in captured.err
    assert len(fake_llm.calls) == 5  # fundamental + triage + bull + bear + manager
    assert fake_llm.closed is True

    store = MemoryStore(memory_dir)
    history = store.load_history("EXUS")
    assert len(history) == 1
    assert history[0].action == "PROFUNDIZAR"
    assert history[0].thesis_summary
    assert history[0].llm_provider_used == "fake"
    assert history[0].llm_model_used == "fake-model"


def test_ruido_is_suppressed_in_telegram_by_default_and_sent_with_flag(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    _FakeTelegramClient.instances = []
    config_path = _write_config(tmp_path, [_position("EXUS")])
    settings = Settings.from_env(
        env={
            "TELEGRAM_BOT_TOKEN": DUMMY_TELEGRAM_TOKEN,
            "TELEGRAM_CHAT_ID": "999999",
        }
    )
    monkeypatch.setattr(main_module, "load_settings", lambda: settings)
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: _bundle_for(ticker, asset_type),
    )
    fake_llm = _FakeLLMClient(triage_material=False)
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)
    monkeypatch.setattr(main_module, "TelegramClient", _FakeTelegramClient)
    memory_dir = tmp_path / "memory"
    common_args = [
        "--config",
        str(config_path),
        "--cadence",
        "daily",
        "--tickers",
        "EXUS",
        "--single-model",
        "--min-llm-interval",
        "0",
        "--memory-dir",
        str(memory_dir),
        "--cache-dir",
        str(tmp_path / "cache"),
    ]

    rc_default = main_module.main(common_args)
    captured_default = capsys.readouterr()
    assert rc_default == 0
    assert "accion=RUIDO" in captured_default.out
    assert _FakeTelegramClient.instances == []
    assert len(fake_llm.calls) == 1  # solo triaje: ahorro de cuota

    rc_notify = main_module.main([*common_args, "--notify-ruido"])
    capsys.readouterr()
    assert rc_notify == 0
    assert len(_FakeTelegramClient.instances) == 1
    assert len(_FakeTelegramClient.instances[0].sent) == 1


def test_skip_memory_write_does_not_persist_history(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_config(tmp_path, [_position("EXUS")])
    monkeypatch.setattr(main_module, "load_settings", lambda: Settings.from_env(env={}))
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: _bundle_for(ticker, asset_type),
    )
    fake_llm = _FakeLLMClient(manager_action="VIGILAR")
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)
    memory_dir = tmp_path / "memory-should-not-be-written"

    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--dry-run",
            "--single-model",
            "--tickers",
            "EXUS",
            "--skip-memory-write",
            "--min-llm-interval",
            "0",
            "--memory-dir",
            str(memory_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    capsys.readouterr()
    assert rc == 0
    assert not memory_dir.exists() or list(memory_dir.iterdir()) == []


def test_one_ticker_failure_does_not_stop_batch(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_config(
        tmp_path,
        [
            _position("BROKEN", weight=50.0),
            _position("EXUS", weight=50.0),
        ],
    )
    monkeypatch.setattr(main_module, "load_settings", lambda: Settings.from_env(env={}))

    def fake_fetch(ticker: str, asset_type: str, **kwargs: Any) -> dict[str, Any]:
        if ticker == "BROKEN":
            raise RuntimeError("fallo simulado de Capa 0")
        return _bundle_for(ticker, asset_type)

    monkeypatch.setattr(main_module, "fetch_ticker_bundle", fake_fetch)
    fake_llm = _FakeLLMClient(manager_action="VIGILAR")
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)

    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--dry-run",
            "--single-model",
            "--tickers",
            "BROKEN,EXUS",
            "--skip-memory-write",
            "--min-llm-interval",
            "0",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1  # hubo un fallo parcial documentado
    assert "FALLO BROKEN" in captured.err
    assert "fallo simulado de Capa 0" in captured.err
    assert "EXUS: accion=VIGILAR" in captured.out
    assert "[DRY-RUN] Vista previa Telegram EXUS" in captured.out
    assert len(fake_llm.calls) == 5  # solo se ejecutó el comité de EXUS


def test_missing_default_config_returns_error(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main_module, "load_settings", lambda: Settings.from_env(env={}))
    rc = main_module.main(["--skip-llm"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "--config" in captured.err


def test_dry_run_preview_is_structured_html_without_raw_json(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_config(tmp_path, [_position("EXUS", weight=60.0)])
    settings = Settings.from_env(env={})
    monkeypatch.setattr(main_module, "load_settings", lambda: settings)

    def fake_fetch(ticker: str, asset_type: str, **kwargs: Any) -> dict[str, Any]:
        bundle = _bundle_for(ticker, asset_type)
        bundle["financials_period_end"] = "2026-06-30"
        bundle["financials_basis"] = "fy"
        bundle["reconciliation_warnings"] = [
            "Discrepancia <EDGAR> vs yfinance"
        ]
        return bundle

    monkeypatch.setattr(main_module, "fetch_ticker_bundle", fake_fetch)
    fake_llm = _FakeLLMClient(
        triage_material=True,
        manager_action="PROFUNDIZAR",
        manager_rationale="Resumen con <tag> y → seguro.",
        memory_comparison=(
            "Historial de MemoryStore: Sin evaluaciones previas registradas. "
            "=> N/A"
        ),
        key_bull_points=[f"Bull clave {i}." for i in range(1, 8)],
        key_bear_points=[f"Bear clave {i}." for i in range(1, 8)],
        next_watchpoints=[f"Vigilar {i}." for i in range(1, 8)],
    )
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)

    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--cadence",
            "weekly",
            "--tickers",
            "EXUS",
            "--dry-run",
            "--single-model",
            "--skip-memory-write",
            "--min-llm-interval",
            "0",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    out = capsys.readouterr().out
    preview = _extract_preview(out)
    assert rc == 0
    assert "[DRY-RUN] Vista previa Telegram EXUS" in out
    assert '{"accion"' not in preview
    assert re.search(r'\{\s*"', preview) is None

    assert "🟡 <b>EXUS · Profundizar</b>" in preview
    assert "Semanal · Confianza media · Datos parciales" in preview
    assert "<b>Calidad datos</b>" not in preview
    assert "<b>Cifras Capa 0</b>" not in preview
    assert "• Precio: 100,00 USD | DCF: 184,23 USD (84,2 %)" in preview
    assert "• Supuestos: WACC 9,0 % · crec. 8,0 % → 2,5 %" in preview
    assert re.search(r"• PER fwd: \d+,\dx \| EV/EBITDA: \d+,\dx \| FCF yield: \d+,\d %", preview)
    assert "• Deuda neta: +150,00 M USD | Peso: 60,0 %" in preview

    assert "<b>Lectura</b>" in preview
    assert "Resumen con &lt;tag&gt; y → seguro." in preview
    assert "<b>A favor</b>" in preview
    assert "<b>En contra</b>" in preview
    for index in range(1, 4):
        assert f"Bull clave {index}." in preview
        assert f"Bear clave {index}." in preview
    assert "Bull clave 4." not in preview
    assert "Bear clave 4." not in preview
    assert re.search(r"•[^\n]*\n\n•", preview) is None

    assert "<b>Vs. revisión anterior</b>" not in preview
    assert "Sin evaluaciones previas registradas." not in preview
    assert "=> N/A" not in preview

    assert "<b>Vigilar</b>" in preview
    for index in range(1, 4):
        assert f"Vigilar {index}." in preview
    assert "Vigilar 4." not in preview

    assert "<b>Notas</b>" in preview
    assert "Discrepancia vs yfinance." in preview
    assert "<b>Alertas / faltantes</b>" not in preview
    assert "<b>Campos faltantes</b>" not in preview
    assert "short_term_investments" not in preview
    assert "info_total_debt_vs_edgar_fy" not in preview
    assert "risk_free_rate_currency_mismatch" not in preview
    assert "EDGAR=" not in preview
    assert "llm_calls" not in preview
    assert "proveedores=" not in preview
    assert "modelos=" not in preview
    assert "<b>LLM</b>" not in preview
    assert "\n\n•" not in preview.replace("\n\n• Precio", "")


def test_dry_run_etf_preview_shows_compact_lines_and_notes(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_config(
        tmp_path,
        [_position("CSPX.L", asset_type="etf", weight=25.0)],
    )
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )
    etf_bundle = json.loads(
        (FIXTURES / "etf_sample.json").read_text(encoding="utf-8")
    )
    etf_bundle["ticker"] = "CSPX.L"
    etf_bundle["etf_metrics"]["aum"] = None
    etf_bundle["etf_metrics"]["category"] = None

    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: copy.deepcopy(etf_bundle),
    )
    fake_llm = _FakeLLMClient(
        triage_material=True,
        manager_action="VIGILAR",
        key_bull_points=["Diversificación amplia."],
        key_bear_points=["Concentración en tecnológicas."],
    )
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)

    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--cadence",
            "weekly",
            "--tickers",
            "CSPX.L",
            "--dry-run",
            "--single-model",
            "--skip-memory-write",
            "--min-llm-interval",
            "0",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    out = capsys.readouterr().out
    preview = _extract_preview(out)
    assert rc == 0
    assert '{"accion"' not in preview
    assert "🟢 <b>CSPX.L · Vigilar</b>" in preview
    assert "Semanal · Confianza media · Datos parciales" in preview
    assert "• Precio: 620,50 USD | TER: 0,07 % | Peso: 25,0 %" in preview
    assert "• Tipo: Acumulación | Retorno 1A: 16,2 % | Caída 52s: -3,0 %" in preview
    assert "DCF" not in preview
    assert "Periodo financiero" not in preview
    assert "<b>Yield</b>" not in preview
    assert "<b>Alertas / faltantes</b>" not in preview
    assert "<b>Notas</b>" in preview
    assert "Faltan patrimonio y categoría en la fuente." in preview
    assert "etf_metrics.aum" not in preview
    # Un ETF nunca muestra etiqueta de caja/deuda neta societaria.
    assert "Caja neta" not in preview
    assert "Deuda neta" not in preview
    assert "llm_calls" not in preview


def test_main_tolerates_stream_without_reconfigure_and_unicode_arrow(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = _write_config(tmp_path, [_position("EXUS")])
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: _bundle_for(ticker, asset_type),
    )
    fake_llm = _FakeLLMClient(
        manager_action="VIGILAR",
        manager_rationale="Análisis con → y acentos: ñ á é.",
    )
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)

    out = io.StringIO()
    err = io.StringIO()
    assert not hasattr(out, "reconfigure")
    monkeypatch.setattr(main_module.sys, "stdout", out)
    monkeypatch.setattr(main_module.sys, "stderr", err)

    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--dry-run",
            "--single-model",
            "--skip-memory-write",
            "--tickers",
            "EXUS",
            "--min-llm-interval",
            "0",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    assert rc == 0
    assert "→" in out.getvalue()
    assert "ñ á é" in out.getvalue()
    assert err.getvalue() == ""


def test_reconfigure_stdio_utf8_sets_utf8_replace_on_both_streams(
    monkeypatch,
) -> None:
    class _ReconfigurableStream(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[dict[str, str]] = []

        def reconfigure(self, **kwargs: str) -> None:
            self.calls.append(kwargs)

    out = _ReconfigurableStream()
    err = _ReconfigurableStream()
    monkeypatch.setattr(main_module.sys, "stdout", out)
    monkeypatch.setattr(main_module.sys, "stderr", err)

    main_module._reconfigure_stdio_utf8()

    assert out.calls == [{"encoding": "utf-8", "errors": "replace"}]
    assert err.calls == [{"encoding": "utf-8", "errors": "replace"}]


def test_formatter_notification_mapping_message_is_not_raw_json() -> None:
    chunks = format_payload(
        {
            "title": "Comité EXUS",
            "messages": [
                {"accion": "PROFUNDIZAR", "precio": None, "nota": "<b>riesgo</b>"}
            ],
        }
    )
    text = "\n".join(chunks)
    assert '{"accion"' not in text
    assert "<b>accion</b>: PROFUNDIZAR" in text
    assert "<b>precio</b>: N/A" in text
    assert "&lt;b&gt;riesgo&lt;/b&gt;" in text


def test_dry_run_preview_spanish_numbers_and_caja_neta_sign(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_config(tmp_path, [_position("EXUS")])
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )

    def fake_fetch(ticker: str, asset_type: str, **kwargs: Any) -> dict[str, Any]:
        bundle = _bundle_for(ticker, asset_type)
        bundle["market"]["current_price"] = 460.21
        bundle["fundamentals"]["net_debt"] = -150.0
        return bundle

    monkeypatch.setattr(main_module, "fetch_ticker_bundle", fake_fetch)
    fake_llm = _FakeLLMClient(manager_action="VIGILAR")
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)
    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--cadence",
            "weekly",
            "--tickers",
            "EXUS",
            "--dry-run",
            "--single-model",
            "--skip-memory-write",
            "--min-llm-interval",
            "0",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    out = capsys.readouterr().out
    preview = _extract_preview(out)
    assert rc == 0
    assert "🟢 <b>EXUS · Vigilar</b>" in preview
    assert "• Precio: 460,21 USD | DCF: 199,23 USD (-56,7 %)" in preview
    assert "• Caja neta: +150,00 USD | Peso: 100,0 %" in preview
    assert "Deuda neta" not in preview
    assert "Caja neta: -" not in preview
    assert "<b>Precio actual</b>" not in preview
    assert "<b>Upside DCF</b>" not in preview
    assert "<b>Peso objetivo</b>" not in preview
    assert "Caja neta</b>" not in preview


def test_dry_run_preview_compact_caja_neta_in_mil_m(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_config(tmp_path, [_position("EXUS")])
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )

    def fake_fetch(ticker: str, asset_type: str, **kwargs: Any) -> dict[str, Any]:
        bundle = _bundle_for(ticker, asset_type)
        bundle["fundamentals"]["net_debt"] = -20_017_000_000.0
        return bundle

    monkeypatch.setattr(main_module, "fetch_ticker_bundle", fake_fetch)
    fake_llm = _FakeLLMClient(manager_action="VIGILAR")
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)
    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--cadence",
            "weekly",
            "--tickers",
            "EXUS",
            "--dry-run",
            "--single-model",
            "--skip-memory-write",
            "--min-llm-interval",
            "0",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    out = capsys.readouterr().out
    preview = _extract_preview(out)
    assert rc == 0
    assert "• Caja neta: +20,02 mil M USD | Peso: 100,0 %" in preview
    assert "20.017.000.000" not in preview
    assert "Semanal · Confianza media\n" in preview
    assert "Datos parciales" not in preview
    assert "Calidad datos" not in preview
    assert main_module._format_compact_amount(4_865_000_000, "EUR") == "4,87 mil M EUR"


def _report_for_snapshot(
    snapshot: Any,
    *,
    action: str = "PROFUNDIZAR",
    decision: ManagerDecision | None | object = ...,
    error: str | None = None,
) -> CommitteeReport:
    if decision is ...:
        decision_obj: ManagerDecision | None = ManagerDecision(
            action=action,
            confidence="media",
            rationale="Lectura ejecutiva breve.",
            memory_comparison="Sin evaluaciones previas registradas.",
            next_watchpoints=["Vigilar margen."],
            key_bull_points=["Fortaleza."],
            key_bear_points=["Riesgo."],
        )
    else:
        decision_obj = decision  # type: ignore[assignment]
    return CommitteeReport(
        ticker=snapshot.metadata.ticker,
        asset_type=snapshot.metadata.asset_type,
        cadence="weekly",
        metadata=snapshot.metadata,
        data_quality=snapshot.data_quality,
        missing_fields=list(snapshot.missing_fields),
        action=action,
        manager_decision=decision_obj,
        llm_calls=5,
        providers_used=["fake"],
        models_used=["fake-model"],
        error=error,
    )


def test_telegram_semaforo_headers_and_complete_quality_omission() -> None:
    snapshot = build_snapshot(_bundle_for("EXUS"))
    assert snapshot.data_quality == "complete"
    assert main_module._ACTION_PRESENTATION["MANTENER"] == ("🟢", "Mantener")
    for action, expected in (
        ("RUIDO", "⚪ <b>EXUS · Ruido</b>"),
        ("VIGILAR", "🟢 <b>EXUS · Vigilar</b>"),
        ("PROFUNDIZAR", "🟡 <b>EXUS · Profundizar</b>"),
        ("REVISAR_TESIS", "🔴 <b>EXUS · Revisar tesis</b>"),
    ):
        report = _report_for_snapshot(snapshot, action=action)
        chunks = main_module._format_telegram_report_messages(
            report, snapshot, target_weight_pct=5.0
        )
        text = "\n".join(chunks)
        assert expected in text
        assert "Semanal · Confianza media" in text
        assert "Datos parciales" not in text
        assert "Calidad datos" not in text
        assert "<b>Cifras Capa 0</b>" not in text
        assert len(text) <= 4096
        assert all(len(chunk) <= 4096 for chunk in chunks)
        assert re.search(r"•[^\n]*\n\n•", text) is None


def test_telegram_notes_translate_deterministic_warnings_and_strip_codes() -> None:
    bundle = _bundle_for("EXUS")
    bundle["currencies"] = {
        "trading_currency": "EUR",
        "reporting_currency": "EUR",
        "fx_rate_used": None,
        "fx_mismatch": False,
    }
    bundle["fundamentals"]["capex_ttm"] = 90_000_000.0
    bundle["fundamentals"]["shares_diluted"] = None
    bundle["reconciliation_warnings"] = [
        "Discrepancia info_total_debt_vs_edgar_fy: EDGAR=120 vs yahoo=100 (20.0%)",
        "Discrepancia info_total_cash_vs_edgar_fy: EDGAR=80 vs yahoo=100 (25.0%)",
        "Aviso raro foo_bar_baz code=ABC123 987.65",
    ]
    snapshot = build_snapshot(bundle)
    assert snapshot.dcf is not None
    report = _report_for_snapshot(snapshot)
    chunks = main_module._format_telegram_report_messages(
        report, snapshot, target_weight_pct=5.0
    )
    text = "\n".join(chunks)
    assert "<b>Notas</b>" in text
    assert "• Deuda difiere entre SEC y Yahoo (20,0 %)." in text
    assert "• Efectivo difiere entre SEC y Yahoo (25,0 %)." in text
    assert "• DCF en EUR usa bono 10Y de EE. UU." in text
    assert "• CapEx elevado (64,3 % del flujo operativo)." in text
    assert "• Faltan acciones diluidas en la fuente." in text
    assert "• Aviso raro foo bar baz." in text
    for forbidden in (
        "info_total_debt_vs_edgar_fy",
        "info_total_cash_vs_edgar_fy",
        "risk_free_rate_currency_mismatch",
        "reporting_currency",
        "capex atípico",
        "foo_bar_baz",
        "code=",
        "987.65",
        "EDGAR=",
    ):
        assert forbidden not in text
    etf_bundle = _bundle_for("EXUS", asset_type="etf")
    etf_bundle["etf_metrics"] = {
        "expense_ratio_pct": 0.07,
        "aum": None,
        "category": None,
        "fund_family": "Example",
        "yield_pct": 0.0,
        "top_holdings": [],
    }
    etf_bundle["fundamentals"] = None
    etf_snapshot = build_snapshot(etf_bundle)
    etf_report = _report_for_snapshot(etf_snapshot, action="VIGILAR")
    etf_text = "\n".join(
        main_module._format_telegram_report_messages(
            etf_report, etf_snapshot, target_weight_pct=5.0
        )
    )
    assert etf_text.count("Faltan patrimonio y categoría en la fuente.") == 1
    assert "etf_metrics.aum" not in etf_text
    assert "etf_metrics.category" not in etf_text


def test_telegram_committee_error_shows_single_discreet_note() -> None:
    snapshot = build_snapshot(_bundle_for("EXUS"))
    report = _report_for_snapshot(
        snapshot,
        action="VIGILAR",
        decision=None,
        error="detalle interno fallo masivo",
    )
    text = "\n".join(
        main_module._format_telegram_report_messages(
            report, snapshot, target_weight_pct=5.0
        )
    )
    assert text.count("No se pudo completar el comité; revisa los registros.") == 1
    assert "A favor" not in text
    assert "En contra" not in text
    assert "<b>Vigilar</b>" not in text
    assert "Ninguno" not in text
    assert "detalle interno" not in text
    assert "llm_calls" not in text
    assert "proveedores=" not in text
    assert "modelos=" not in text


def test_main_applies_risk_free_rate_by_currency_from_models_yaml(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_config(
        tmp_path, [_position("EXUS", asset_type="equity_intl")]
    )
    bundle = _bundle_for("EXUS", asset_type="equity_intl")
    bundle["currencies"] = {
        "trading_currency": "EUR",
        "reporting_currency": "EUR",
        "fx_rate_used": None,
        "fx_mismatch": False,
    }
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: copy.deepcopy(bundle),
    )
    models_path = _write_models_yaml(tmp_path, risk_free_map={})
    base_args = [
        "--config",
        str(config_path),
        "--models-config",
        str(models_path),
        "--cadence",
        "weekly",
        "--tickers",
        "EXUS",
        "--skip-llm",
        "--memory-dir",
        str(tmp_path / "memory"),
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    rc_default = main_module.main(base_args)
    out_default = capsys.readouterr().out
    snap_default = build_snapshot(copy.deepcopy(bundle))
    assert rc_default == 0
    assert snap_default.dcf is not None
    assert snap_default.dcf.assumptions.risk_free_rate == 4.0
    assert any(
        "risk_free_rate_currency_mismatch" in warning
        for warning in snap_default.dcf.warnings
    )
    assert "risk_free_rate_currency_mismatch" not in out_default
    assert f"{snap_default.dcf.intrinsic_value_per_share:.2f}" in out_default
    assert not main_module._load_risk_free_rate_map(
        SimpleNamespace(models_config=models_path)
    )

    _write_models_yaml(tmp_path, risk_free_map={"EUR": 2.5})
    rc_override = main_module.main(base_args)
    out_override = capsys.readouterr().out
    snap_override = build_snapshot(
        copy.deepcopy(bundle), risk_free_rate_by_currency={"EUR": 2.5}
    )
    assert rc_override == 0
    assert snap_override.dcf is not None
    assert snap_override.dcf.assumptions.risk_free_rate == 2.5
    assert not any(
        "risk_free_rate_currency_mismatch" in warning
        for warning in snap_override.dcf.warnings
    )
    assert "risk_free_rate_currency_mismatch" not in out_override
    expected_override = f"{snap_override.dcf.intrinsic_value_per_share:.2f}"
    expected_default = f"{snap_default.dcf.intrinsic_value_per_share:.2f}"
    assert expected_override != expected_default
    assert expected_override in out_override
    assert main_module._load_risk_free_rate_map(
        SimpleNamespace(models_config=models_path)
    ) == {"EUR": 2.5}


def test_main_uses_models_yaml_router_when_config_exists(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_config(tmp_path, [_position("EXUS")])
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: _bundle_for(ticker, asset_type),
    )
    fake_llm = _FakeLLMClient(manager_action="VIGILAR")
    captured: dict[str, Any] = {}

    class _FakeRouter:
        def __init__(self) -> None:
            self.closed = False

        def for_role(self, role: str) -> _FakeLLMClient:
            return fake_llm

        def for_node(self, node: str) -> _FakeLLMClient:
            return fake_llm

        def close(self) -> None:
            self.closed = True

    fake_router = _FakeRouter()

    class _FakeLLMRouter:
        @classmethod
        def from_settings(cls, settings, models_config, **kwargs):
            captured["models_config"] = models_config
            captured["kwargs"] = kwargs
            return fake_router

        def __init__(self, *args, **kwargs):
            raise AssertionError("main debe usar LLMRouter.from_settings")

    monkeypatch.setattr(main_module, "LLMRouter", _FakeLLMRouter)
    monkeypatch.setattr(
        main_module,
        "LLMClient",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("No debe usarse LLMClient legacy si existe models.yaml")
        ),
    )

    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--cadence",
            "weekly",
            "--tickers",
            "EXUS",
            "--dry-run",
            "--skip-memory-write",
            "--min-llm-interval",
            "0",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "accion=VIGILAR" in out
    assert len(fake_llm.calls) == 5
    assert captured["models_config"].node_roles["debate_bear"] == "critical"
    assert fake_router.closed is True


def test_main_falls_back_to_legacy_llm_client_when_models_yaml_missing(
    tmp_path: Path,
    monkeypatch,
    capsys,
    caplog,
) -> None:
    config_path = _write_config(tmp_path, [_position("EXUS")])
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: _bundle_for(ticker, asset_type),
    )
    fake_llm = _FakeLLMClient(manager_action="VIGILAR")
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)
    monkeypatch.setattr(
        main_module,
        "LLMRouter",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("No debe usarse LLMRouter sin models.yaml")
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.main"):
        rc = main_module.main(
            [
                "--config",
                str(config_path),
                "--models-config",
                str(tmp_path / "missing_models.yaml"),
                "--cadence",
                "weekly",
                "--tickers",
                "EXUS",
                "--dry-run",
                "--skip-memory-write",
                "--min-llm-interval",
                "0",
                "--memory-dir",
                str(tmp_path / "memory"),
                "--cache-dir",
                str(tmp_path / "cache"),
            ]
        )
    capsys.readouterr()
    assert rc == 0
    assert len(fake_llm.calls) == 5
    assert fake_llm.closed is True
    assert any(
        "missing_models.yaml" in record.getMessage()
        and "legacy" in record.getMessage()
        for record in caplog.records
    )
