"""Tests offline de la CLI `src/main.py` (sin red ni Telegram real)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from src import main as main_module
from src.agents.llm_client import LLMAllProvidersError, LLMResponse
from src.agents.schemas import (
    DebateArgument,
    FundamentalAnalysisOutput,
    ManagerDecision,
    NewsTriageOutput,
)
from src.config import Settings
from src.memory.store import MemoryStore

FIXTURES = Path(__file__).parent / "fixtures" / "layer0"
DUMMY_TELEGRAM_TOKEN = "123456:TEST-ONLY-DUMMY-TOKEN"


class _FakeLLMClient:
    def __init__(
        self,
        *,
        triage_material: bool = True,
        manager_action: str = "VIGILAR",
    ) -> None:
        self.triage_material = triage_material
        self.manager_action = manager_action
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
                rationale="Resumen de decisión de prueba.",
                memory_comparison="Sin historial previo.",
                next_watchpoints=["Observar próximos resultados."],
                key_bull_points=["Bull clave."],
                key_bear_points=["Bear clave."],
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

    rc = main_module.main(
        [
            "--config",
            str(config_path),
            "--cadence",
            "weekly",
            "--tickers",
            "EXUS",
            "--dry-run",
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
    assert DUMMY_TELEGRAM_TOKEN not in captured.out
    assert DUMMY_TELEGRAM_TOKEN not in captured.err
    assert len(fake_llm.calls) == 5  # fundamental + triage + bull + bear + manager
    assert fake_llm.closed is True

    store = MemoryStore(memory_dir)
    history = store.load_history("EXUS")
    assert len(history) == 1
    assert history[0].action == "PROFUNDIZAR"
    assert history[0].thesis_summary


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
