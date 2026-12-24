"""Tests offline del grafo multi-agente determinista y sus prompts."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.agents import prompts
from src.agents.graph import (
    build_committee_graph,
    clamp_debate_rounds,
    run_committee,
)
from src.agents.llm_client import LLMAllProvidersError, LLMResponse
from src.agents.schemas import (
    DebateArgument,
    FundamentalAnalysisOutput,
    ManagerDecision,
    NewsTriageOutput,
)
from src.memory.store import MemoryEntry, MemoryStore
from src.quant.snapshot import build_snapshot

FIXTURES = Path(__file__).parent / "fixtures" / "layer0"


class FakeLLMClient:
    """Cliente LLM falso, secuencial y determinista (sin red)."""

    def __init__(
        self,
        *,
        triage_material: bool = True,
        manager_action: str = "VIGILAR",
        fail_on_schema: type[Any] | None = None,
    ) -> None:
        self.triage_material = triage_material
        self.manager_action = manager_action
        self.fail_on_schema = fail_on_schema
        self.calls: list[SimpleNamespace] = []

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
        if self.fail_on_schema is not None and schema is self.fail_on_schema:
            raise LLMAllProvidersError("fallo total simulado de proveedores")

        response = LLMResponse(text="{}", provider="fake", model="fake-model")
        if schema is NewsTriageOutput:
            parsed = NewsTriageOutput(
                has_material_event=self.triage_material,
                material_headlines=(
                    ["Titular material de prueba"] if self.triage_material else []
                ),
                summary=(
                    "Hay evento material."
                    if self.triage_material
                    else "Solo ruido diario sin evento material."
                ),
            )
        elif schema is FundamentalAnalysisOutput:
            parsed = FundamentalAnalysisOutput(
                period_summary="Periodo FY verificado en el snapshot.",
                strengths=["FCF positivo"],
                red_flags=["CapEx elevado"],
                data_caveats=["Campos faltantes: N/A si no hay datos."],
            )
        elif schema is DebateArgument:
            is_bear = "Abogado del Diablo" in system_prompt
            parsed = DebateArgument(
                side="bear" if is_bear else "bull",
                thesis_points=["Argumento de prueba"],
                evidence_cited=["market.current_price"],
                biggest_risk_or_catalyst=(
                    "Riesgo regulatorio" if is_bear else "Catalizador de crecimiento"
                ),
            )
        elif schema is ManagerDecision:
            parsed = ManagerDecision(
                action=self.manager_action,
                confidence="media",
                rationale="Decisión de prueba basada en el snapshot.",
                memory_comparison="Sin cambios frente a evaluaciones previas.",
                next_watchpoints=["Revisar próximo informe trimestral."],
                key_bull_points=["Punto alcista clave."],
                key_bear_points=["Punto bajista clave."],
            )
        else:  # pragma: no cover - contrato inesperado
            raise AssertionError(f"schema no esperado: {schema}")
        return parsed, response


def _load_snapshot(
    filename: str,
    *,
    headlines: list[dict[str, Any]] | None = None,
    ticker: str | None = None,
):
    bundle = json.loads((FIXTURES / filename).read_text(encoding="utf-8"))
    if headlines is not None:
        bundle["headlines"] = copy.deepcopy(headlines)
    if ticker is not None:
        bundle["ticker"] = ticker
    return build_snapshot(bundle)


def test_prompts_include_mandatory_rules_and_role_constraints() -> None:
    system_prompts = [
        prompts.NEWS_TRIAGE_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_EQUITY_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT,
        prompts.BULL_SYSTEM_PROMPT,
        prompts.BEAR_SYSTEM_PROMPT,
        prompts.MANAGER_SYSTEM_PROMPT,
    ]
    for system_prompt in system_prompts:
        assert "PROHIBIDO calcular ratios, múltiplos, márgenes o DCF" in system_prompt
        assert "N/A" in system_prompt
        assert "null" in system_prompt
        assert "financials_period_end" in system_prompt
        assert "latest_filing_date" in system_prompt
        assert "TTM" in system_prompt
        assert "español" in system_prompt

    bear = prompts.BEAR_SYSTEM_PROMPT
    assert "Abogado del Diablo" in bear
    assert "ESTRICTAMENTE" in bear and "ANTAGÓNICA" in bear
    for keyword in (
        "CapEx",
        "DCF",
        "warnings",
        "concentración",
        "ciclicidad",
        "regulatorios",
        "PROHIBIDA LA COMPLACENCIA",
    ):
        assert keyword in bear

    etf = prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT
    for keyword in (
        "TER",
        "rendimiento",
        "top_holdings",
        "concentración",
        "missing_fields",
        "PROHIBIDO inventar DCF",
    ):
        assert keyword in etf

    manager = prompts.MANAGER_SYSTEM_PROMPT
    assert "MemoryStore" in manager
    assert "peso objetivo" in manager
    assert "ruido diario" in manager


def test_prompts_include_target_weight_units_memory_and_mobile_rules() -> None:
    rules = prompts.ANTI_HALLUCINATION_RULES
    assert "target_weight_pct" in rules
    assert "peso objetivo personal del inversor" in rules
    assert "NO es participación institucional" in rules
    assert "NI consenso de mercado" in rules
    assert "NI riesgo de ventas masivas de fondos" in rules
    assert (
        "PROHIBIDO interpretar target_weight_pct como posicionamiento institucional"
        in rules
    )
    assert 'PROHIBIDO usar "MM"' in rules
    assert '"mil M" o "B"' in rules
    assert "331839000000 = 331,84 mil M USD" in rules
    assert "331.839 MM USD" in rules
    assert "Sin evaluaciones previas registradas." in rules
    assert 'sin añadir "=> N/A" ni sufijos inventados' in rules
    assert "máximo 5 bullets en key_bull_points y key_bear_points" in rules
    assert "máximo 4 en next_watchpoints" in rules

    system_prompts = [
        prompts.NEWS_TRIAGE_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_EQUITY_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT,
        prompts.BULL_SYSTEM_PROMPT,
        prompts.BEAR_SYSTEM_PROMPT,
        prompts.MANAGER_SYSTEM_PROMPT,
    ]
    for system_prompt in system_prompts:
        assert "target_weight_pct" in system_prompt
        assert "mil M" in system_prompt
        assert 'sin añadir "=> N/A"' in system_prompt
        assert "máximo 5 bullets" in system_prompt

    manager = prompts.MANAGER_SYSTEM_PROMPT
    assert "peso objetivo personal del inversor" in manager
    assert "indícalo como N/A explícitamente" not in manager
    assert (
        'escribe literalmente\n"Sin evaluaciones previas registradas." '
        'sin añadir "=> N/A"'
        in manager
    )


def test_daily_without_material_event_short_circuits_to_ruido() -> None:
    snapshot = _load_snapshot("equity_us_complete.json")
    fake = FakeLLMClient(triage_material=False)
    report = run_committee(
        snapshot,
        cadence="daily",
        llm_client=fake,
        memory_store=MemoryStore(Path("unused-memory-not-created")),
        target_weight_pct=10.0,
        thesis_notes="Tesis de prueba",
    )

    assert len(fake.calls) == 1
    assert fake.calls[0].schema is NewsTriageOutput
    assert report.action == "RUIDO"
    assert report.news_triage is not None
    assert report.news_triage.has_material_event is False
    assert report.fundamental_analysis is None
    assert report.debate_rounds == []
    assert report.manager_decision is not None
    assert report.manager_decision.action == "RUIDO"
    assert report.llm_calls == 1
    assert report.providers_used == ["fake"]
    assert report.models_used == ["fake-model"]
    assert report.error is None


def test_daily_material_event_runs_one_debate_round_then_manager() -> None:
    snapshot = _load_snapshot("equity_us_complete.json")
    fake = FakeLLMClient(triage_material=True, manager_action="VIGILAR")

    report = run_committee(
        snapshot,
        cadence="daily",
        llm_client=fake,
        memory_store=MemoryStore(Path("unused-memory-not-created")),
        debate_rounds=2,  # daily siempre se limita a 1 ronda
    )

    assert [call.schema for call in fake.calls] == [
        NewsTriageOutput,
        FundamentalAnalysisOutput,
        DebateArgument,
        DebateArgument,
        ManagerDecision,
    ]
    assert len(report.debate_rounds) == 1
    assert report.llm_calls == 5
    assert report.action == "VIGILAR"


def test_weekly_runs_fundamental_triage_debate_and_manager_with_memory(
    tmp_path: Path,
) -> None:
    snapshot = _load_snapshot("equity_us_complete.json", ticker="EXUS")
    store = MemoryStore(tmp_path / "memory")
    store.append_entry(
        MemoryEntry(
            ticker="EXUS",
            cadence="weekly",
            action="VIGILAR",
            thesis_summary="Tesis previa única 123",
            key_bull_points=["Bull previo"],
            key_bear_points=["Bear previo"],
            data_quality="complete",
        )
    )
    fake = FakeLLMClient(triage_material=True, manager_action="PROFUNDIZAR")

    report = run_committee(
        snapshot,
        cadence="weekly",
        llm_client=fake,
        memory_store=store,
        target_weight_pct=12.5,
        thesis_notes="Nota de tesis permitida",
        debate_rounds=1,
    )

    schemas = [call.schema for call in fake.calls]
    assert schemas == [
        FundamentalAnalysisOutput,
        NewsTriageOutput,
        DebateArgument,
        DebateArgument,
        ManagerDecision,
    ]
    assert "Bearer" not in " ".join(c.system_prompt for c in fake.calls)
    assert all(2500 <= call.max_tokens <= 3500 for call in fake.calls)
    assert report.action == "PROFUNDIZAR"
    assert report.manager_decision is not None
    assert report.manager_decision.action == "PROFUNDIZAR"
    assert len(report.debate_rounds) == 1
    assert report.debate_rounds[0].round == 1
    assert report.debate_rounds[0].bull.side == "bull"
    assert report.debate_rounds[0].bear.side == "bear"
    assert report.llm_calls == 5
    assert report.error is None

    manager_prompt = fake.calls[-1].user_prompt
    assert "Tesis previa única 123" in manager_prompt
    assert "Historial de evaluaciones" in manager_prompt
    assert "Nota de tesis permitida" in manager_prompt
    assert "12.5" in manager_prompt


def test_weekly_without_headlines_skips_news_triage() -> None:
    snapshot = _load_snapshot("equity_us_complete.json", headlines=[])
    fake = FakeLLMClient()
    report = run_committee(
        snapshot,
        cadence="weekly",
        llm_client=fake,
        memory_store=MemoryStore(Path("unused-memory-not-created")),
    )
    assert [call.schema for call in fake.calls] == [
        FundamentalAnalysisOutput,
        DebateArgument,
        DebateArgument,
        ManagerDecision,
    ]
    assert report.news_triage is None
    assert report.llm_calls == 4


def test_quarterly_caps_debate_rounds_at_two() -> None:
    assert clamp_debate_rounds(0) == 1
    assert clamp_debate_rounds(1) == 1
    assert clamp_debate_rounds(2) == 2
    assert clamp_debate_rounds(99) == 2

    snapshot = _load_snapshot("equity_us_complete.json")
    fake = FakeLLMClient()
    report = run_committee(
        snapshot,
        cadence="quarterly",
        llm_client=fake,
        memory_store=MemoryStore(Path("unused-memory-not-created")),
        debate_rounds=9,
    )
    schemas = [call.schema for call in fake.calls]
    assert schemas.count(DebateArgument) == 4
    assert schemas[0] is FundamentalAnalysisOutput
    assert schemas[-1] is ManagerDecision
    assert [r.round for r in report.debate_rounds] == [1, 2]
    assert report.llm_calls == 6
    assert len(fake.calls) == 6


def test_etf_uses_etf_prompt_without_inventing_dcf() -> None:
    snapshot = _load_snapshot("etf_sample.json")
    assert snapshot.metadata.asset_type == "etf"
    assert snapshot.dcf is None
    fake = FakeLLMClient()

    report = run_committee(
        snapshot,
        cadence="quarterly",
        llm_client=fake,
        memory_store=MemoryStore(Path("unused-memory-not-created")),
        debate_rounds=1,
    )

    fundamental_call = fake.calls[0]
    assert fundamental_call.schema is FundamentalAnalysisOutput
    assert fundamental_call.system_prompt == prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT
    assert "ETF" in fundamental_call.system_prompt
    assert "PROHIBIDO inventar DCF" in fundamental_call.system_prompt
    assert "top_holdings" in fundamental_call.system_prompt
    assert "ETF" in fundamental_call.user_prompt
    assert report.fundamental_analysis is not None
    assert report.metadata.asset_type == "etf"


@pytest.mark.parametrize(
    "fail_on_schema",
    [FundamentalAnalysisOutput, ManagerDecision],
)
def test_total_llm_failure_returns_structured_error_without_crashing(
    fail_on_schema: type[Any],
) -> None:
    snapshot = _load_snapshot("equity_us_complete.json")
    fake = FakeLLMClient(fail_on_schema=fail_on_schema)

    report = run_committee(
        snapshot,
        cadence="quarterly",
        llm_client=fake,
        memory_store=MemoryStore(Path("unused-memory-not-created")),
        debate_rounds=1,
    )

    assert report.error is not None
    assert "Fallo total de proveedores LLM" in report.error
    assert report.manager_decision is None
    assert report.action == "VIGILAR"
    if fail_on_schema is FundamentalAnalysisOutput:
        assert report.fundamental_analysis is None
        assert report.llm_calls == 0
    else:
        assert report.fundamental_analysis is not None
        assert report.manager_decision is None
        assert report.llm_calls == 3


def test_build_committee_graph_is_compiled_with_injected_client() -> None:
    fake = FakeLLMClient()
    compiled = build_committee_graph(fake, max_tokens=2600)
    assert hasattr(compiled, "invoke")
    with pytest.raises(TypeError):
        build_committee_graph(object())
