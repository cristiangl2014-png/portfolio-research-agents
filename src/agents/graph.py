"""Grafo LangGraph determinista del comité multi-agente en español.

Flujo por cadencia:
- ``daily``: ``triage_news``; si no hay evento material ni cambio/alerta grave
  salta a ``finalize_ruido`` (RUIDO sin más cuota LLM). Si es material:
  ``fundamental_analyst`` -> 1 ronda Bull/Bear -> ``manager``.
- ``weekly``: ``fundamental_analyst`` -> ``triage_news`` (solo si hay
  titulares) -> debate Bull/Bear (``debate_rounds``, por defecto 1, máximo 2)
  -> ``manager``.
- ``quarterly``: ``fundamental_analyst`` -> debate Bull/Bear (hasta 2 rondas)
  -> ``manager``.

Todas las llamadas al LLM son secuenciales. Si una llamada falla en todos los
proveedores (``LLMAllProvidersError``), el grafo no crashea: devuelve un
``CommitteeReport`` con ``error`` explícito para que el pipeline continúe.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.llm_client import (
    LLMAllProvidersError,
    LLMClient,
    LLMConfigError,
    LLMError,
    LLMResponse,
)
from src.agents.prompts import (
    BEAR_SYSTEM_PROMPT,
    BULL_SYSTEM_PROMPT,
    MANAGER_SYSTEM_PROMPT,
    NEWS_TRIAGE_SYSTEM_PROMPT,
    build_base_context,
    build_debate_user_prompt,
    build_fundamental_user_prompt,
    build_manager_user_prompt,
    build_news_triage_user_prompt,
    fundamental_system_prompt,
)
from src.agents.schemas import (
    Action,
    Cadence,
    CommitteeReport,
    DebateArgument,
    DebateRound,
    FundamentalAnalysisOutput,
    ManagerDecision,
    NewsTriageOutput,
)
from src.memory.store import MemoryStore
from src.quant.schemas import TickerSnapshot
from src.utils import redact_secrets

DEFAULT_MAX_TOKENS = 3000
DEFAULT_CRITICAL_MAX_TOKENS = 8192
DEFAULT_BULK_MAX_TOKENS = 3000
CRITICAL_TOKEN_NODES = frozenset({"debate_bear", "manager"})
DEFAULT_DEBATE_ROUNDS = 1
MIN_DEBATE_ROUNDS = 1
MAX_DEBATE_ROUNDS = 2
DEFAULT_PRICE_MOVE_ALERT_PCT = 5.0
DEFAULT_DRAWDOWN_ALERT_PCT = 20.0

DEFAULT_NODE_ROLES: dict[str, str] = {
    "triage_news": "bulk",
    "fundamental_analyst": "bulk",
    "debate_bull": "bulk",
    "debate_bear": "critical",
    "manager": "critical",
}


class CommitteeState(TypedDict, total=False):
    snapshot: TickerSnapshot
    cadence: Cadence
    ticker: str
    target_weight_pct: float | None
    thesis_notes: str
    memory_context: str
    requested_debate_rounds: int
    target_rounds: int
    current_round: int
    current_bull: DebateArgument | None
    news_triage: NewsTriageOutput | None
    fundamental_analysis: FundamentalAnalysisOutput | None
    debate_log: list[DebateRound]
    bull_argument: DebateArgument | None
    bear_argument: DebateArgument | None
    manager_decision: ManagerDecision | None
    action: Action | None
    llm_calls: int
    providers_used: list[str]
    models_used: list[str]
    price_move_alert_pct: float
    drawdown_52w_alert_pct: float
    error: str | None


def clamp_debate_rounds(value: Any) -> int:
    """Acota siempre ``debate_rounds`` al rango estricto 1..2."""

    if value is None or isinstance(value, bool):
        return DEFAULT_DEBATE_ROUNDS
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DEFAULT_DEBATE_ROUNDS
    return max(MIN_DEBATE_ROUNDS, min(MAX_DEBATE_ROUNDS, number))


def _append_unique(items: list[str], value: str | None) -> list[str]:
    if value and value not in items:
        return [*items, value]
    return list(items)


def _call_stats(
    state: CommitteeState,
    response: LLMResponse,
) -> dict[str, Any]:
    return {
        "llm_calls": int(state.get("llm_calls", 0)) + 1,
        "providers_used": _append_unique(
            list(state.get("providers_used", [])), response.provider
        ),
        "models_used": _append_unique(
            list(state.get("models_used", [])), response.model
        ),
    }


def _invoke_json(
    client: Any,
    system_prompt: str,
    user_prompt: str,
    schema: type[Any],
    *,
    max_tokens: int,
) -> tuple[Any | None, LLMResponse | None, str | None]:
    try:
        parsed, response = client.generate_json(
            system_prompt,
            user_prompt,
            schema,
            temperature=0.1,
            max_tokens=max_tokens,
        )
        return parsed, response, None
    except LLMAllProvidersError as exc:
        return (
            None,
            None,
            redact_secrets(f"Fallo total de proveedores LLM: {exc}"),
        )
    except LLMError as exc:
        return None, None, redact_secrets(f"Error del cliente LLM: {exc}")


def _context_from_state(state: CommitteeState) -> dict[str, Any]:
    return build_base_context(
        ticker=str(state.get("ticker") or state["snapshot"].metadata.ticker),
        target_weight_pct=state.get("target_weight_pct"),
        thesis_notes=str(state.get("thesis_notes") or ""),
        snapshot=state["snapshot"],
    )


def _daily_requires_full_committee(
    snapshot: TickerSnapshot,
    triage: NewsTriageOutput | None,
    *,
    price_move_alert_pct: float,
    drawdown_52w_alert_pct: float,
) -> bool:
    """True si daily debe continuar pese a que el triaje no vea evento material."""

    if triage is not None and triage.has_material_event:
        return True
    if snapshot.data_quality == "insufficient":
        return True
    if snapshot.metadata.reconciliation_warnings:
        return True
    if snapshot.dcf is not None:
        # La mera ausencia de inversiones a corto plazo es una salvedad de
        # calidad ya cubierta por missing_fields; no debe impedir el ahorro
        # de cuota en daily. Otros avisos DCF (capex atípico, divisa, etc.) sí
        # se consideran graves.
        severe_dcf_warnings = [
            warning
            for warning in snapshot.dcf.warnings
            if "short_term_investments ausente" not in warning
        ]
        if severe_dcf_warnings:
            return True
    change_1d = snapshot.market.price_change_1d_pct
    if change_1d is not None and abs(float(change_1d)) >= abs(price_move_alert_pct):
        return True
    drawdown = snapshot.market.drawdown_52w_pct
    if drawdown is not None and float(drawdown) <= -abs(drawdown_52w_alert_pct):
        return True
    return False


# ----------------------------------------------------------------------
# Nodos del grafo
# ----------------------------------------------------------------------
def _node_triage_news(
    state: CommitteeState,
    client: Any,
    max_tokens: int,
) -> dict[str, Any]:
    context = _context_from_state(state)
    parsed, response, error = _invoke_json(
        client,
        NEWS_TRIAGE_SYSTEM_PROMPT,
        build_news_triage_user_prompt(context),
        NewsTriageOutput,
        max_tokens=max_tokens,
    )
    if error is not None or parsed is None or response is None:
        return {"error": error or "Sin respuesta del triaje de noticias."}
    return {"news_triage": parsed, **_call_stats(state, response)}


def _node_fundamental_analyst(
    state: CommitteeState,
    client: Any,
    max_tokens: int,
) -> dict[str, Any]:
    snapshot = state["snapshot"]
    asset_type = snapshot.metadata.asset_type
    context = _context_from_state(state)
    parsed, response, error = _invoke_json(
        client,
        fundamental_system_prompt(asset_type),
        build_fundamental_user_prompt(context, asset_type=asset_type),
        FundamentalAnalysisOutput,
        max_tokens=max_tokens,
    )
    if error is not None or parsed is None or response is None:
        return {"error": error or "Sin respuesta del análisis fundamental."}
    return {"fundamental_analysis": parsed, **_call_stats(state, response)}


def _node_debate_bull(
    state: CommitteeState,
    client: Any,
    max_tokens: int,
) -> dict[str, Any]:
    round_number = int(state.get("current_round", 0)) + 1
    total_rounds = clamp_debate_rounds(state.get("target_rounds", 1))
    context = _context_from_state(state)
    parsed, response, error = _invoke_json(
        client,
        BULL_SYSTEM_PROMPT,
        build_debate_user_prompt(
            context,
            side="bull",
            round_number=round_number,
            total_rounds=total_rounds,
            fundamental_analysis=state.get("fundamental_analysis"),
            news_triage=state.get("news_triage"),
            previous_rounds=state.get("debate_log", []),
        ),
        DebateArgument,
        max_tokens=max_tokens,
    )
    if error is not None or parsed is None or response is None:
        return {"error": error or "Sin respuesta del debate Bull."}
    if parsed.side != "bull":
        parsed = parsed.model_copy(update={"side": "bull"})
    return {
        "current_bull": parsed,
        "bull_argument": parsed,
        **_call_stats(state, response),
    }


def _node_debate_bear(
    state: CommitteeState,
    client: Any,
    max_tokens: int,
) -> dict[str, Any]:
    current_bull = state.get("current_bull")
    if current_bull is None:
        return {
            "error": "No hay argumento Bull previo para ejecutar el debate Bear."
        }
    round_number = int(state.get("current_round", 0)) + 1
    total_rounds = clamp_debate_rounds(state.get("target_rounds", 1))
    context = _context_from_state(state)
    parsed, response, error = _invoke_json(
        client,
        BEAR_SYSTEM_PROMPT,
        build_debate_user_prompt(
            context,
            side="bear",
            round_number=round_number,
            total_rounds=total_rounds,
            fundamental_analysis=state.get("fundamental_analysis"),
            news_triage=state.get("news_triage"),
            previous_rounds=state.get("debate_log", []),
            current_bull=current_bull,
        ),
        DebateArgument,
        max_tokens=max_tokens,
    )
    if error is not None or parsed is None or response is None:
        return {"error": error or "Sin respuesta del debate Bear."}
    if parsed.side != "bear":
        parsed = parsed.model_copy(update={"side": "bear"})
    debate_log = list(state.get("debate_log", []))
    try:
        debate_log.append(
            DebateRound(round=round_number, bull=current_bull, bear=parsed)
        )
    except ValueError as exc:
        return {"error": f"Ronda de debate inválida: {exc}"}
    return {
        "debate_log": debate_log,
        "current_round": round_number,
        "current_bull": None,
        "bull_argument": current_bull,
        "bear_argument": parsed,
        **_call_stats(state, response),
    }


def _node_manager(
    state: CommitteeState,
    client: Any,
    max_tokens: int,
) -> dict[str, Any]:
    context = _context_from_state(state)
    parsed, response, error = _invoke_json(
        client,
        MANAGER_SYSTEM_PROMPT,
        build_manager_user_prompt(
            context,
            fundamental_analysis=state.get("fundamental_analysis"),
            news_triage=state.get("news_triage"),
            debate_rounds=state.get("debate_log", []),
            memory_history=str(
                state.get("memory_context") or "Sin evaluaciones previas registradas."
            ),
        ),
        ManagerDecision,
        max_tokens=max_tokens,
    )
    if error is not None or parsed is None or response is None:
        return {"error": error or "Sin respuesta del Gestor."}
    return {
        "manager_decision": parsed,
        "action": parsed.action,
        **_call_stats(state, response),
    }


def _node_finalize_ruido(state: CommitteeState) -> dict[str, Any]:
    triage = state.get("news_triage")
    summary = (
        triage.summary
        if triage is not None and triage.summary.strip()
        else "Sin evento material detectado en los titulares."
    )
    decision = ManagerDecision(
        action="RUIDO",
        confidence="alta",
        rationale=(
            "Cadencia daily sin evento material ni cambio/alerta grave; "
            f"se omite el comité completo para ahorrar cuota LLM. {summary}"
        ),
        memory_comparison=str(
            state.get("memory_context") or "Sin evaluaciones previas registradas."
        ),
        next_watchpoints=[
            "Revisar precio y nuevos titulares en el próximo chequeo diario."
        ],
        key_bull_points=[],
        key_bear_points=[],
    )
    return {"action": "RUIDO", "manager_decision": decision}


# ----------------------------------------------------------------------
# Enrutado condicional
# ----------------------------------------------------------------------
def _route_start(state: CommitteeState) -> str:
    if state.get("cadence") == "daily":
        return "triage_news"
    return "fundamental_analyst"


def _route_after_triage(state: CommitteeState) -> str:
    if state.get("error"):
        return END
    if state.get("cadence") == "daily":
        snapshot = state["snapshot"]
        needs_full = _daily_requires_full_committee(
            snapshot,
            state.get("news_triage"),
            price_move_alert_pct=float(
                state.get("price_move_alert_pct", DEFAULT_PRICE_MOVE_ALERT_PCT)
            ),
            drawdown_52w_alert_pct=float(
                state.get("drawdown_52w_alert_pct", DEFAULT_DRAWDOWN_ALERT_PCT)
            ),
        )
        return "fundamental_analyst" if needs_full else "finalize_ruido"
    return "debate_bull"


def _route_after_fundamental(state: CommitteeState) -> str:
    if state.get("error"):
        return END
    snapshot = state["snapshot"]
    if state.get("cadence") == "weekly" and snapshot.headlines:
        return "triage_news"
    return "debate_bull"


def _route_after_bull(state: CommitteeState) -> str:
    if state.get("error"):
        return END
    return "debate_bear"


def _route_after_bear(state: CommitteeState) -> str:
    if state.get("error"):
        return END
    current_round = int(state.get("current_round", 0))
    target_rounds = clamp_debate_rounds(state.get("target_rounds", 1))
    if current_round < target_rounds:
        return "debate_bull"
    return "manager"


def _resolve_node_client(
    node_name: str,
    llm_router: Any,
    node_roles: Mapping[str, str] | None,
) -> Any:
    role: str | None = None
    if isinstance(node_roles, Mapping):
        role = node_roles.get(node_name)
    router_node_roles = getattr(llm_router, "node_roles", None)
    if role is None and isinstance(router_node_roles, Mapping):
        role = router_node_roles.get(node_name)
    if role is None:
        role = DEFAULT_NODE_ROLES.get(node_name)
    if role is None:
        raise LLMConfigError(
            f"No hay rol configurado para el nodo '{node_name}'."
        )

    if isinstance(llm_router, Mapping):
        if role in llm_router:
            return llm_router[role]
        if node_name in llm_router:
            return llm_router[node_name]
        raise LLMConfigError(
            f"Rol '{role}' no encontrado en el enrutador LLM para '{node_name}'."
        )
    for_role = getattr(llm_router, "for_role", None) or getattr(
        llm_router, "client_for_role", None
    )
    if callable(for_role):
        return for_role(role)
    for_node = getattr(llm_router, "for_node", None) or getattr(
        llm_router, "client_for_node", None
    )
    if callable(for_node):
        return for_node(node_name)
    raise LLMConfigError(
        "llm_router debe exponer for_role(role) o for_node(node)."
    )


def _validate_max_tokens(name: str, value: int | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} debe ser un entero > 0")


def build_committee_graph(
    llm_client: LLMClient | Any | None = None,
    *,
    max_tokens: int | None = None,
    critical_max_tokens: int = DEFAULT_CRITICAL_MAX_TOKENS,
    bulk_max_tokens: int = DEFAULT_BULK_MAX_TOKENS,
    llm_router: Any | None = None,
    node_roles: Mapping[str, str] | None = None,
) -> Any:
    """Compila el ``StateGraph`` determinista con cliente o router inyectado."""

    if llm_router is None:
        if not hasattr(llm_client, "generate_json"):
            raise TypeError("llm_client debe exponer generate_json(...)")
    elif not isinstance(llm_router, Mapping):
        has_router_api = any(
            callable(getattr(llm_router, attr, None))
            for attr in ("for_role", "for_node", "client_for_role", "client_for_node")
        )
        if not has_router_api:
            raise TypeError(
                "llm_router debe exponer for_role(role) o for_node(node)"
            )
    _validate_max_tokens("max_tokens", max_tokens)
    _validate_max_tokens("critical_max_tokens", critical_max_tokens)
    _validate_max_tokens("bulk_max_tokens", bulk_max_tokens)

    def _tokens_for(node_name: str) -> int:
        if max_tokens is not None:
            return max_tokens
        if node_name in CRITICAL_TOKEN_NODES:
            return critical_max_tokens
        return bulk_max_tokens

    def _client_for(node_name: str) -> Any:
        if llm_router is None:
            return llm_client
        return _resolve_node_client(node_name, llm_router, node_roles)

    def _run_node(node_name: str, handler: Any) -> Any:
        def runner(state: CommitteeState) -> dict[str, Any]:
            try:
                client = _client_for(node_name)
            except Exception as exc:
                return {
                    "error": redact_secrets(
                        f"Error de enrutado LLM en '{node_name}': {exc}"
                    )
                }
            return handler(state, client, _tokens_for(node_name))

        return runner

    graph: StateGraph = StateGraph(CommitteeState)
    graph.add_node(
        "triage_news",
        _run_node("triage_news", _node_triage_news),
    )
    graph.add_node(
        "fundamental_analyst",
        _run_node("fundamental_analyst", _node_fundamental_analyst),
    )
    graph.add_node(
        "debate_bull",
        _run_node("debate_bull", _node_debate_bull),
    )
    graph.add_node(
        "debate_bear",
        _run_node("debate_bear", _node_debate_bear),
    )
    graph.add_node(
        "manager",
        _run_node("manager", _node_manager),
    )
    graph.add_node("finalize_ruido", _node_finalize_ruido)

    graph.add_conditional_edges(
        START,
        _route_start,
        {
            "triage_news": "triage_news",
            "fundamental_analyst": "fundamental_analyst",
        },
    )
    graph.add_conditional_edges(
        "triage_news",
        _route_after_triage,
        {
            END: END,
            "fundamental_analyst": "fundamental_analyst",
            "finalize_ruido": "finalize_ruido",
            "debate_bull": "debate_bull",
        },
    )
    graph.add_conditional_edges(
        "fundamental_analyst",
        _route_after_fundamental,
        {
            END: END,
            "triage_news": "triage_news",
            "debate_bull": "debate_bull",
        },
    )
    graph.add_conditional_edges(
        "debate_bull",
        _route_after_bull,
        {END: END, "debate_bear": "debate_bear"},
    )
    graph.add_conditional_edges(
        "debate_bear",
        _route_after_bear,
        {END: END, "debate_bull": "debate_bull", "manager": "manager"},
    )
    graph.add_edge("manager", END)
    graph.add_edge("finalize_ruido", END)
    return graph.compile()


def _build_report(
    snapshot: TickerSnapshot,
    cadence: Cadence,
    state: CommitteeState,
) -> CommitteeReport:
    error = state.get("error")
    action: Action = state.get("action") or ("VIGILAR" if error else "RUIDO")
    return CommitteeReport(
        ticker=str(state.get("ticker") or snapshot.metadata.ticker),
        asset_type=snapshot.metadata.asset_type,
        cadence=cadence,
        metadata=snapshot.metadata,
        data_quality=snapshot.data_quality,
        missing_fields=list(snapshot.missing_fields),
        action=action,
        news_triage=state.get("news_triage"),
        fundamental_analysis=state.get("fundamental_analysis"),
        debate_rounds=list(state.get("debate_log", [])),
        bull_argument=state.get("bull_argument"),
        bear_argument=state.get("bear_argument"),
        manager_decision=state.get("manager_decision"),
        llm_calls=int(state.get("llm_calls", 0)),
        providers_used=list(state.get("providers_used", [])),
        models_used=list(state.get("models_used", [])),
        error=error,
    )


def run_committee(
    snapshot: TickerSnapshot,
    *,
    cadence: Cadence,
    llm_client: LLMClient | Any | None = None,
    llm_router: Any | None = None,
    node_roles: Mapping[str, str] | None = None,
    memory_store: MemoryStore | None = None,
    ticker: str | None = None,
    target_weight_pct: float | None = None,
    thesis_notes: str = "",
    debate_rounds: int = DEFAULT_DEBATE_ROUNDS,
    max_tokens: int | None = None,
    critical_max_tokens: int = DEFAULT_CRITICAL_MAX_TOKENS,
    bulk_max_tokens: int = DEFAULT_BULK_MAX_TOKENS,
    price_move_alert_pct: float = DEFAULT_PRICE_MOVE_ALERT_PCT,
    drawdown_52w_alert_pct: float = DEFAULT_DRAWDOWN_ALERT_PCT,
) -> CommitteeReport:
    """Ejecuta el comité determinista para un snapshot y devuelve el reporte."""

    if cadence not in ("daily", "weekly", "quarterly"):
        raise ValueError(f"cadence no soportada: {cadence!r}")
    if llm_client is None and llm_router is None:
        llm_client = LLMClient()

    resolved_ticker = (ticker or snapshot.metadata.ticker).strip().upper()
    store = memory_store if memory_store is not None else MemoryStore()
    try:
        memory_context = store.render_history_context(resolved_ticker)
    except Exception as exc:  # pragma: no cover - degradación defensiva
        memory_context = (
            "N/A (historial no disponible: "
            f"{type(exc).__name__})"
        )

    effective_rounds = (
        1
        if cadence == "daily"
        else clamp_debate_rounds(debate_rounds)
    )
    initial_state: CommitteeState = {
        "snapshot": snapshot,
        "cadence": cadence,
        "ticker": resolved_ticker,
        "target_weight_pct": target_weight_pct,
        "thesis_notes": thesis_notes or "",
        "memory_context": memory_context,
        "requested_debate_rounds": debate_rounds,
        "target_rounds": effective_rounds,
        "current_round": 0,
        "current_bull": None,
        "news_triage": None,
        "fundamental_analysis": None,
        "debate_log": [],
        "bull_argument": None,
        "bear_argument": None,
        "manager_decision": None,
        "action": None,
        "llm_calls": 0,
        "providers_used": [],
        "models_used": [],
        "price_move_alert_pct": float(price_move_alert_pct),
        "drawdown_52w_alert_pct": float(drawdown_52w_alert_pct),
        "error": None,
    }
    app = build_committee_graph(
        llm_client,
        max_tokens=max_tokens,
        critical_max_tokens=critical_max_tokens,
        bulk_max_tokens=bulk_max_tokens,
        llm_router=llm_router,
        node_roles=node_roles,
    )
    final_state: CommitteeState = app.invoke(initial_state)
    return _build_report(snapshot, cadence, final_state)


__all__ = [
    "CommitteeState",
    "CRITICAL_TOKEN_NODES",
    "DEFAULT_BULK_MAX_TOKENS",
    "DEFAULT_CRITICAL_MAX_TOKENS",
    "DEFAULT_DEBATE_ROUNDS",
    "DEFAULT_DRAWDOWN_ALERT_PCT",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_NODE_ROLES",
    "DEFAULT_PRICE_MOVE_ALERT_PCT",
    "MAX_DEBATE_ROUNDS",
    "MIN_DEBATE_ROUNDS",
    "build_committee_graph",
    "clamp_debate_rounds",
    "run_committee",
]
