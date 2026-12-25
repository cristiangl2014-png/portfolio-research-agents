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
        provider: str = "fake",
        model: str = "fake-model",
    ) -> None:
        self.triage_material = triage_material
        self.manager_action = manager_action
        self.fail_on_schema = fail_on_schema
        self.provider = provider
        self.model = model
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

        response = LLMResponse(text="{}", provider=self.provider, model=self.model)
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
    assert "máximo 3 puntos cortos en key_bull_points" in rules
    assert "máximo 3 en key_bear_points" in rules
    assert "máximo 3 en next_watchpoints" in rules
    assert "sin repetir ideas ni obviedades" in rules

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
        assert "máximo 3 puntos cortos" in system_prompt

    manager = prompts.MANAGER_SYSTEM_PROMPT
    assert "peso objetivo personal del inversor" in manager
    assert "indícalo como N/A explícitamente" not in manager
    assert (
        'escribe literalmente\n"Sin evaluaciones previas registradas." '
        'sin añadir "=> N/A"'
        in manager
    )
    assert "2–3 frases directas" in manager
    assert "máximo 3 puntos cortos" in manager
    assert "capex_to_ocf >= 50 %" in manager
    assert "PER forward" in manager
    assert "EV/EBITDA" in manager
    assert "FCF yield" in manager
    assert "márgenes" in manager
    assert "REVISAR_TESIS" in manager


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
    assert [call.max_tokens for call in fake.calls] == [3000, 3000, 3000, 8192, 8192]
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


def test_router_assigns_expected_role_to_each_node_and_records_models() -> None:
    from src.config import load_models_config

    models_config = load_models_config(
        Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    )
    assert models_config.node_roles["debate_bear"] == "critical"
    assert models_config.node_roles["manager"] == "critical"
    assert models_config.node_roles["triage_news"] == "bulk"
    assert models_config.node_roles["fundamental_analyst"] == "bulk"
    assert models_config.node_roles["debate_bull"] == "bulk"

    bulk = FakeLLMClient(provider="fake-bulk", model="bulk-model")
    critical = FakeLLMClient(provider="fake-critical", model="critical-model")
    router = {"bulk": bulk, "critical": critical}
    snapshot = _load_snapshot("equity_us_complete.json")
    report = run_committee(
        snapshot,
        cadence="weekly",
        llm_router=router,
        node_roles=models_config.node_roles,
        memory_store=MemoryStore(Path("unused-memory-not-created")),
        debate_rounds=1,
    )

    assert [call.schema for call in bulk.calls] == [
        FundamentalAnalysisOutput,
        NewsTriageOutput,
        DebateArgument,
    ]
    assert [call.schema for call in critical.calls] == [
        DebateArgument,
        ManagerDecision,
    ]
    # Bear y Manager usan el pool critical; Bull/Triage/Fundamental el bulk.
    assert critical.calls[0].schema is DebateArgument
    assert "Abogado del Diablo" in critical.calls[0].system_prompt
    assert [call.schema for call in bulk.calls].count(DebateArgument) == 1
    assert report.llm_calls == 5
    assert report.providers_used == ["fake-bulk", "fake-critical"]
    assert report.models_used == ["bulk-model", "critical-model"]
    assert report.error is None


def test_prompts_include_net_debt_etf_accumulation_lease_and_mos_rules() -> None:
    rules = prompts.ANTI_HALLUCINATION_RULES
    for expected in (
        "caja_neta_positiva",
        "deuda_neta_positiva",
        "la empresa tiene MÁS efectivo que deuda",
        "NO escribir 'caja neta negativa'",
        "lease liabilities",
        "arrendamientos",
        "debt_used",
        "upside_pct",
        "margin_of_safety_pct",
        "PROHIBIDO mezclarlas o intercambiar el porcentaje",
    ):
        assert expected in rules

    etf = prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT
    for expected in (
        "ETF",
        "acumulación",
        "yield 0%",
        "beta",
        "market_cap",
        "shares_outstanding",
    ):
        assert expected in etf
    for system_prompt in (
        prompts.NEWS_TRIAGE_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_EQUITY_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT,
        prompts.BULL_SYSTEM_PROMPT,
        prompts.BEAR_SYSTEM_PROMPT,
        prompts.MANAGER_SYSTEM_PROMPT,
    ):
        assert "caja_neta_positiva" in system_prompt
        assert "lease liabilities" in system_prompt
        assert "margin_of_safety_pct" in system_prompt


def test_role_specific_max_tokens_use_critical_pool_for_bear_and_manager() -> None:
    snapshot = _load_snapshot("equity_us_complete.json")
    fake = FakeLLMClient()
    run_committee(
        snapshot,
        cadence="weekly",
        llm_client=fake,
        memory_store=MemoryStore(Path("unused-memory-not-created")),
        debate_rounds=1,
        critical_max_tokens=7000,
        bulk_max_tokens=2500,
    )
    assert [call.schema for call in fake.calls] == [
        FundamentalAnalysisOutput,
        NewsTriageOutput,
        DebateArgument,
        DebateArgument,
        ManagerDecision,
    ]
    assert [call.max_tokens for call in fake.calls] == [
        2500,
        2500,
        2500,
        7000,
        7000,
    ]


def test_prompts_include_anti_cross_and_etf_absence_prohibition() -> None:
    rules = prompts.ANTI_HALLUCINATION_RULES
    assert "asignación personal directa del inversor" in rules
    assert (
        "PROHIBIDO vincularlo o atribuirlo a cualquier ETF, fondo o inversor "
        "institucional citado en noticias o datos"
        in rules
    )
    etf = prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT
    assert "PROHIBIDO citar la ausencia de beta, market_cap o" in etf
    assert "shares_outstanding" in etf
    assert '"En contra (Bear)" / red_flags' in etf
    for system_prompt in (
        prompts.NEWS_TRIAGE_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_EQUITY_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT,
        prompts.BULL_SYSTEM_PROMPT,
        prompts.BEAR_SYSTEM_PROMPT,
        prompts.MANAGER_SYSTEM_PROMPT,
    ):
        assert "asignación personal directa del inversor" in system_prompt
        assert "cualquier ETF, fondo o inversor institucional" in system_prompt


def test_base_context_derives_positive_and_negative_net_debt_without_inversion() -> None:
    snapshot = _load_snapshot("equity_us_complete.json")
    assert snapshot.dcf is not None and snapshot.dcf.assumptions is not None
    assert snapshot.dcf.assumptions.net_debt_used > 0
    context = prompts.build_base_context(
        ticker="EXUS",
        target_weight_pct=10.0,
        thesis_notes="Tesis",
        snapshot=snapshot,
    )
    derived = context["deuda_neta_derivada"]
    assert derived["signo"] == "deuda_neta_positiva"
    assert derived["deuda_neta_positiva"] == snapshot.dcf.assumptions.net_debt_used
    assert "deuda_neta_positiva" in json.dumps(context, ensure_ascii=False)

    bundle = json.loads(
        (FIXTURES / "equity_us_complete.json").read_text(encoding="utf-8")
    )
    bundle["fundamentals"]["net_debt"] = -150.0
    negative_snapshot = build_snapshot(bundle)
    assert negative_snapshot.dcf is not None
    assert negative_snapshot.dcf.assumptions is not None
    assert negative_snapshot.dcf.assumptions.net_debt_used == -150.0
    negative_context = prompts.build_base_context(
        ticker="EXUS",
        target_weight_pct=10.0,
        thesis_notes="Tesis",
        snapshot=negative_snapshot,
    )
    negative_derived = negative_context["deuda_neta_derivada"]
    assert negative_derived["signo"] == "caja_neta_positiva"
    assert negative_derived["caja_neta_positiva"] == 150.0
    assert "MÁS efectivo que deuda" in negative_derived["linea"]
    assert "NO escribir 'caja neta negativa'" in negative_derived["linea"]


def test_base_context_derives_capex_to_ocf_for_manager_guardrail() -> None:
    bundle = json.loads(
        (FIXTURES / "equity_us_complete.json").read_text(encoding="utf-8")
    )
    bundle["fundamentals"]["capex_ttm"] = 90_000_000.0
    snapshot = build_snapshot(bundle)
    context = prompts.build_base_context(
        ticker="EXUS",
        target_weight_pct=10.0,
        thesis_notes="Tesis",
        snapshot=snapshot,
    )
    assert prompts.derive_capex_to_ocf(snapshot) == pytest.approx(64.29, abs=0.01)
    assert context["capex_to_ocf"] == pytest.approx(64.29, abs=0.01)
    assert snapshot.dcf is not None
    assert any("capex atípico" in warning for warning in snapshot.dcf.warnings)
    manager_user_prompt = prompts.build_manager_user_prompt(
        context,
        fundamental_analysis=None,
        news_triage=None,
        debate_rounds=(),
        memory_history="Sin evaluaciones previas registradas.",
    )
    assert "capex_to_ocf" in manager_user_prompt
    assert "64.29" in manager_user_prompt
    manager_rules = prompts.MANAGER_SYSTEM_PROMPT
    assert "capex_to_ocf >= 50 %" in manager_rules
    for metric in ("PER forward", "EV/EBITDA", "FCF yield", "márgenes"):
        assert metric in manager_rules
    assert 'no bases "REVISAR_TESIS" solo en el DCF' in manager_rules


def test_etf_accumulation_prompt_warns_against_zero_yield_red_flag() -> None:
    bundle = json.loads(
        (FIXTURES / "etf_sample.json").read_text(encoding="utf-8")
    )
    snapshot = build_snapshot(bundle)
    assert snapshot.etf_metrics is not None
    assert snapshot.etf_metrics.yield_pct == 0.0
    context = prompts.build_base_context(
        ticker="CSPX.L",
        target_weight_pct=25.0,
        thesis_notes="ETF UCITS de acumulación (Acc) a largo plazo",
        snapshot=snapshot,
    )
    assert prompts.is_accumulating_etf(context) is True
    user_prompt = prompts.build_fundamental_user_prompt(
        context, asset_type="etf"
    )
    assert "ETF de ACUMULACIÓN detectado" in user_prompt
    assert "PROHIBIDO señalar yield 0%" in user_prompt
    assert "beta" in user_prompt
    assert "market_cap" in user_prompt
    assert "shares_outstanding" in user_prompt


def test_prompts_include_mobile_snake_case_and_spanish_percentage_rules() -> None:
    rules = prompts.ANTI_HALLUCINATION_RULES
    assert "nombres internos de campos en snake_case" in rules
    for example in (
        "fcf_yield_pct",
        "yield_pct",
        "top_holdings",
        "net_debt_used",
        "operating_income_fy_latest",
    ):
        assert example in rules
    assert "resumen, bullets o watchpoints" in rules
    assert "siempre español natural" in rules
    assert "Alertas / faltantes generada por Python" in rules
    assert "coma decimal española" in rules
    assert "máximo 2 decimales" in rules
    assert "todos los tipos de activo, incluidos ETFs" in rules
    assert "8,15 %" in rules
    assert "5,82 %" in rules
    assert "nunca 8.1505%" in rules

    system_prompts = [
        prompts.NEWS_TRIAGE_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_EQUITY_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT,
        prompts.BULL_SYSTEM_PROMPT,
        prompts.BEAR_SYSTEM_PROMPT,
        prompts.MANAGER_SYSTEM_PROMPT,
    ]
    for system_prompt in system_prompts:
        assert "snake_case" in system_prompt
        assert "fcf_yield_pct" in system_prompt
        assert "top_holdings" in system_prompt
        assert "coma decimal española" in system_prompt
        assert "máximo 2 decimales" in system_prompt
        assert "incluidos ETFs" in system_prompt
        assert "8,15 %" in system_prompt
        assert "nunca 8.1505%" in system_prompt
        assert "inversi\u00b4n" not in system_prompt

    for public_text in (
        prompts.ANTI_HALLUCINATION_RULES,
        prompts.NEWS_TRIAGE_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_EQUITY_SYSTEM_PROMPT,
        prompts.FUNDAMENTAL_ETF_SYSTEM_PROMPT,
        prompts.BULL_SYSTEM_PROMPT,
        prompts.BEAR_SYSTEM_PROMPT,
        prompts.MANAGER_SYSTEM_PROMPT,
        prompts.fundamental_system_prompt("etf"),
        prompts.fundamental_system_prompt("equity_us"),
    ):
        assert "inversi\u00b4n" not in public_text
