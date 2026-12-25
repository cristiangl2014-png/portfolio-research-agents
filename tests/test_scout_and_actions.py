"""Tests offline de #4B: watchlist, Scout, omisión de ETFs en daily y workflow."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from src import main as main_module
from src.agents.llm_client import LLMResponse
from src.agents.schemas import (
    DebateArgument,
    FundamentalAnalysisOutput,
    ManagerDecision,
    NewsTriageOutput,
)
from src.config import Settings, WatchlistConfig, WatchlistItem, load_watchlist_config
from src.memory.store import MemoryStore

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "layer0"
WATCHLIST_PATH = REPO_ROOT / "config" / "watchlist.yaml"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "research.yml"


class _FakeLLMClient:
    def __init__(self, *, weekly: bool = False) -> None:
        self.weekly = weekly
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
                has_material_event=bool(self.weekly),
                material_headlines=[],
                summary="Triaje de prueba.",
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
                action="VIGILAR",
                confidence="media",
                rationale="Decisión Scout de prueba.",
                memory_comparison="Sin evaluaciones previas registradas.",
                next_watchpoints=["Revisar próximo trimestre."],
                key_bull_points=["Bull de prueba."],
                key_bear_points=["Bear de prueba."],
            )
        else:  # pragma: no cover
            raise AssertionError(f"schema no esperado: {schema}")
        return parsed, response

    def close(self) -> None:
        self.closed = True


def _write_portfolio(tmp_path: Path, positions: list[dict[str, Any]]) -> Path:
    data = {
        "portfolio": {"name": "Cartera Test", "max_debate_rounds": 2},
        "cadence": {
            "daily": {"enabled": True, "price_move_alert_pct": 5.0, "drawdown_52w_alert_pct": 20.0},
            "weekly": {"enabled": True},
            "quarterly": {"enabled": True, "use_llm": True, "trigger_on_new_filing": True},
        },
        "positions": positions,
        "alerts": {"telegram_enabled": True},
    }
    path = tmp_path / "portfolio.test.yaml"
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _write_watchlist(tmp_path: Path, tickers: list[str]) -> Path:
    items = [
        {
            "ticker": ticker,
            "asset_type": "equity_us",
            "thesis_notes": "Tesis/disparador de prueba en una línea.",
        }
        for ticker in tickers
    ]
    path = tmp_path / "watchlist.test.yaml"
    path.write_text(
        yaml.safe_dump({"watchlist": items}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _equity_bundle(ticker: str = "ADSK") -> dict[str, Any]:
    bundle = json.loads(
        (FIXTURES / "equity_us_complete.json").read_text(encoding="utf-8")
    )
    bundle = copy.deepcopy(bundle)
    bundle["ticker"] = ticker
    return bundle


def _no_signal_bundle(ticker: str = "ADSK") -> dict[str, Any]:
    bundle = _equity_bundle(ticker)
    bundle["market"]["current_price"] = 300.0
    bundle["market"]["drawdown_52w_pct"] = -5.0
    bundle["fundamentals"]["short_term_investments"] = 10_000_000.0
    bundle["warnings"] = []
    bundle["reconciliation_warnings"] = []
    return bundle


def test_watchlist_yaml_loads_nine_candidates_without_weights() -> None:
    config = load_watchlist_config(WATCHLIST_PATH)
    assert isinstance(config, WatchlistConfig)
    assert len(config.watchlist) == 9
    expected = {
        "ADSK": "equity_us",
        "VRT": "equity_us",
        "ETN": "equity_us",
        "ADBE": "equity_us",
        "CPRT": "equity_us",
        "SU.PA": "equity_intl",
        "MC.PA": "equity_intl",
        "NOVO-B.CO": "equity_intl",
        "BN": "equity_intl",
    }
    assert {item.ticker: item.asset_type for item in config.watchlist} == expected
    for item in config.watchlist:
        assert item.thesis_notes.strip()
        assert "\n" not in item.thesis_notes
        assert "target_weight_pct" not in item.model_dump()
        assert item.active is False


def test_watchlist_active_defaults_true_and_scout_filters_inactive_items(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert WatchlistItem(ticker="ADSK", asset_type="equity_us").active is True
    path = tmp_path / "watchlist.filter.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "watchlist": [
                    {
                        "ticker": "ADSK",
                        "asset_type": "equity_us",
                        "thesis_notes": "Inactiva.",
                        "active": False,
                    },
                    {
                        "ticker": "VRT",
                        "asset_type": "equity_us",
                        "thesis_notes": "Activa.",
                        "active": True,
                    },
                ]
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    fetched: list[str] = []

    def fake_fetch(ticker: str, asset_type: str, **kwargs: Any) -> dict[str, Any]:
        fetched.append(ticker)
        return _equity_bundle(ticker)

    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )
    monkeypatch.setattr(main_module, "fetch_ticker_bundle", fake_fetch)
    memory_dir = tmp_path / "memory-filter"
    rc = main_module.main(
        [
            "--mode",
            "scout",
            "--watchlist",
            str(path),
            "--skip-llm",
            "--memory-dir",
            str(memory_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert fetched == ["VRT"]
    assert "VRT" in captured.out
    assert "ADSK" not in captured.out
    assert not memory_dir.exists()


def test_real_watchlist_disables_scout_with_no_side_effects(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("Scout desactivado no debe instanciar LLM, Telegram ni red")

    monkeypatch.setattr(main_module, "fetch_ticker_bundle", fail)
    monkeypatch.setattr(main_module, "LLMClient", fail)
    monkeypatch.setattr(main_module, "LLMRouter", fail)
    monkeypatch.setattr(main_module, "TelegramClient", fail)
    memory_dir = tmp_path / "memory-scout-disabled"
    cache_dir = tmp_path / "cache-scout-disabled"
    rc = main_module.main(
        [
            "--mode",
            "scout",
            "--watchlist",
            str(WATCHLIST_PATH),
            "--dry-run",
            "--single-model",
            "--memory-dir",
            str(memory_dir),
            "--cache-dir",
            str(cache_dir),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "Scout desactivado: no hay candidatas activas en la watchlist." in captured.out
    assert "ADSK" not in captured.out
    assert "[DRY-RUN]" not in captured.out
    assert captured.err == ""
    assert not memory_dir.exists()
    assert not cache_dir.exists()


def test_daily_omits_etf_without_include_etfs_and_processes_with_flag(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_path = _write_portfolio(
        tmp_path,
        [
            {
                "ticker": "CSPX.L",
                "asset_type": "etf",
                "target_weight_pct": 100.0,
                "thesis_notes": "ETF de prueba.",
            }
        ],
    )
    etf_bundle = json.loads(
        (FIXTURES / "etf_sample.json").read_text(encoding="utf-8")
    )
    etf_bundle["ticker"] = "CSPX.L"
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )

    def fail_fetch(*args: Any, **kwargs: Any):
        raise AssertionError("El ETF no debe consultarse en daily sin --include-etfs")

    def fail_llm(*args: Any, **kwargs: Any):
        raise AssertionError("El ETF omitido no debe crear cliente LLM")

    monkeypatch.setattr(main_module, "fetch_ticker_bundle", fail_fetch)
    monkeypatch.setattr(main_module, "LLMClient", fail_llm)
    memory_dir = tmp_path / "memory-omit"
    base_args = [
        "--config",
        str(config_path),
        "--cadence",
        "daily",
        "--dry-run",
        "--single-model",
        "--skip-memory-write",
        "--min-llm-interval",
        "0",
        "--memory-dir",
        str(memory_dir),
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    rc_omitted = main_module.main(base_args)
    captured_omitted = capsys.readouterr()
    assert rc_omitted == 0
    assert "CSPX.L" in captured_omitted.out
    assert "omitido" in captured_omitted.out.lower()
    assert "--include-etfs" in captured_omitted.out
    assert "[DRY-RUN]" not in captured_omitted.out
    assert not memory_dir.exists()

    fetched: list[str] = []
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: (
            fetched.append(ticker) or copy.deepcopy(etf_bundle)
        ),
    )
    fake_llm = _FakeLLMClient(weekly=False)
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)
    rc_included = main_module.main([*base_args, "--include-etfs"])
    captured_included = capsys.readouterr()
    assert rc_included == 0
    assert fetched == ["CSPX.L"]
    assert "CSPX.L: accion=RUIDO" in captured_included.out
    assert len(fake_llm.calls) == 1
    assert "omitido" not in captured_included.out.lower()


def test_scout_skip_llm_runs_only_layer0_without_llm_memory_or_telegram(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    watchlist_path = _write_watchlist(tmp_path, ["ADSK"])
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: _equity_bundle(ticker),
    )

    def fail_llm(*args: Any, **kwargs: Any):
        raise AssertionError("Scout --skip-llm no debe instanciar LLM")

    def fail_router(*args: Any, **kwargs: Any):
        raise AssertionError("Scout --skip-llm no debe instanciar LLMRouter")

    def fail_telegram(*args: Any, **kwargs: Any):
        raise AssertionError("Scout --skip-llm no debe instanciar Telegram")

    monkeypatch.setattr(main_module, "LLMClient", fail_llm)
    monkeypatch.setattr(main_module, "LLMRouter", fail_router)
    monkeypatch.setattr(main_module, "TelegramClient", fail_telegram)
    memory_dir = tmp_path / "memory-scout-skip-llm"

    rc = main_module.main(
        [
            "--mode",
            "scout",
            "--watchlist",
            str(watchlist_path),
            "--skip-llm",
            "--memory-dir",
            str(memory_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "Resumen Capa 0 (--skip-llm):" in captured.out
    assert "ADSK" in captured.out
    assert "accion=" not in captured.out
    assert "[DRY-RUN]" not in captured.out
    assert not memory_dir.exists()
    assert captured.err == ""


def test_scout_without_signal_has_zero_llm_calls_no_memory_and_no_preview(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    watchlist_path = _write_watchlist(tmp_path, ["ADSK"])
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: _no_signal_bundle(ticker),
    )

    def fail_llm(*args: Any, **kwargs: Any):
        raise AssertionError("Scout sin señal no debe instanciar LLM")

    def fail_router(*args: Any, **kwargs: Any):
        raise AssertionError("Scout sin señal no debe instanciar LLMRouter")

    def fail_telegram(*args: Any, **kwargs: Any):
        raise AssertionError("Scout sin señal no debe instanciar Telegram")

    monkeypatch.setattr(main_module, "LLMClient", fail_llm)
    monkeypatch.setattr(main_module, "LLMRouter", fail_router)
    monkeypatch.setattr(main_module, "TelegramClient", fail_telegram)
    memory_dir = tmp_path / "memory-scout-empty"

    rc = main_module.main(
        [
            "--mode",
            "scout",
            "--watchlist",
            str(watchlist_path),
            "--dry-run",
            "--single-model",
            "--skip-memory-write",
            "--min-llm-interval",
            "0",
            "--memory-dir",
            str(memory_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "ADSK: accion=DESCARTADA_FILTRO" in out
    assert "llm_calls=0" in out
    assert "[DRY-RUN]" not in out
    assert not memory_dir.exists()


@pytest.mark.parametrize("signal_kind", ["upside", "drawdown"])
def test_scout_with_signal_runs_weekly_committee_labels_scout_and_saves_memory(
    signal_kind: str,
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    watchlist_path = _write_watchlist(tmp_path, ["ADSK"])
    bundle = _equity_bundle("ADSK")
    if signal_kind == "drawdown":
        bundle = _no_signal_bundle("ADSK")
        bundle["market"]["drawdown_52w_pct"] = -20.0
    monkeypatch.setattr(
        main_module, "load_settings", lambda: Settings.from_env(env={})
    )
    monkeypatch.setattr(
        main_module,
        "fetch_ticker_bundle",
        lambda ticker, asset_type, **kwargs: copy.deepcopy(bundle),
    )
    fake_llm = _FakeLLMClient(weekly=True)
    monkeypatch.setattr(main_module, "LLMClient", lambda **kwargs: fake_llm)
    memory_dir = tmp_path / f"memory-scout-{signal_kind}"

    rc = main_module.main(
        [
            "--mode",
            "scout",
            "--watchlist",
            str(watchlist_path),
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
    out = capsys.readouterr().out
    assert rc == 0
    assert "ADSK: accion=VIGILAR" in out
    assert "[DRY-RUN] Vista previa Telegram SCOUT ADSK" in out
    preview = out.split("[DRY-RUN] Vista previa Telegram SCOUT ADSK", 1)[1]
    assert "🟢 <b>SCOUT ADSK · Vigilar</b>" in preview
    assert "Semanal · Confianza media" in preview
    assert "DESCARTADA_FILTRO" not in out
    assert len(fake_llm.calls) == 5
    assert fake_llm.closed is True
    history = MemoryStore(memory_dir).load_history("ADSK")
    assert len(history) == 1
    assert history[0].action == "VIGILAR"


def test_research_workflow_yaml_is_valid_and_contains_required_contracts() -> None:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert isinstance(data, dict)
    on_section = data["on"]
    assert "schedule" in on_section
    assert "workflow_dispatch" in on_section
    crons = [entry["cron"] for entry in on_section["schedule"]]
    assert "30 21 * * 1-5" in crons
    assert "0 18 * * 0" in crons
    dispatch_inputs = on_section["workflow_dispatch"]["inputs"]
    assert set(dispatch_inputs["mode"]["options"]) == {
        "daily",
        "weekly",
        "scout",
        "weekly_and_scout",
    }
    assert dispatch_inputs["dry_run"]["type"] == "boolean"
    assert dispatch_inputs["dry_run"]["default"] is True
    assert dispatch_inputs["tickers"]["required"] is False

    assert data["permissions"]["contents"] == "write"
    assert data["concurrency"]["group"] == "research-pipeline"
    assert data["concurrency"]["cancel-in-progress"] is False
    job = data["jobs"]["research"]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == 25

    assert "cron" in text
    assert "workflow_dispatch" in text
    assert "PORTFOLIO_YAML" in text
    assert "if: always()" in text
    assert "[skip ci]" in text
    assert "chmod 600" in text
    assert "GEMINI_MODEL" not in text
    assert "GROQ_MODEL" not in text
    assert "OPENROUTER_MODEL" not in text

    steps = {step.get("name"): step for step in job["steps"]}
    resolve_step = steps["Resolve run options"]
    resolve_run = resolve_step["run"]
    assert 'MODE="weekly"' in resolve_run
    assert 'MODE="weekly_and_scout"' not in resolve_run
    assert "desactivado" in resolve_run.lower()
    run_step = steps["Run research pipeline"]
    assert set(run_step["env"]) == {
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
        "SEC_USER_AGENT",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
    }
    assert "run_portfolio weekly" in run_step["run"]
    assert "run_scout" in run_step["run"]  # invocación manual sigue disponible
    cleanup = steps["Remove local portfolio config"]
    assert cleanup["if"] == "always()"
    assert "rm -f config/portfolio.local.yaml" in cleanup["run"]
    memory_commit = steps["Commit memory changes"]
    assert memory_commit["if"] == "steps.options.outputs.dry_run == 'false'"
    memory_run = memory_commit["run"]
    assert "git config user.name" in memory_run
    assert "git config user.email" in memory_run
    assert "git add -- memory/" in memory_run
    assert "git diff --cached --quiet" in memory_run
    assert memory_run.index("git pull --rebase origin main") < memory_run.index(
        "git push"
    )
    assert "[skip ci]" in memory_run
    assert "git add ." not in memory_run and "git add -A" not in memory_run
