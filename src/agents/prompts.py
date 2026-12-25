"""Prompts en español del comité multi-agente (anti-alucinación estricta).

Todos los prompts de sistema comparten las reglas obligatorias de la Capa 0:
prohibido calcular ratios/múltiplos/márgenes/DCF, prohibido imputar ceros a
``null`` y prohibido confundir datos anuales (``fy``) con TTM.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

ANTI_HALLUCINATION_RULES = """
REGLAS OBLIGATORIAS ANTI-ALUCINACIÓN (Capa 0):
1. PROHIBIDO calcular ratios, múltiplos, márgenes o DCF por tu cuenta; tampoco sumes, restes, multipliques, ponderes ni estimes cifras nuevas: usa únicamente los números exactos del JSON de Capa 0.
2. Si un campo es null, di explícitamente N/A o que falta el dato; prohibido estimarlo o sustituirlo por 0.
3. No asumas datos anuales (fy) como TTM; respeta financials_period_end y latest_filing_date.
4. Responde siempre en español claro. Mantén las siglas estándar (FCF, WACC, DCF, moat, guidance, TER, PER, EV/EBITDA).
5. Devuelve exclusivamente un JSON válido con las claves indicadas, sin markdown ni texto adicional.
6. El campo target_weight_pct es el peso objetivo personal del inversor en su propia cartera: NO es participación institucional, NI consenso de mercado, NI riesgo de ventas masivas de fondos. PROHIBIDO interpretar target_weight_pct como posicionamiento institucional.
7. Unidades en español: PROHIBIDO usar "MM" para miles de millones (billions). Usa siempre "mil M" o "B" (ej.: 331839000000 = 331,84 mil M USD, nunca 331.839 MM USD). Mantén siempre el orden de magnitud exacto del JSON.
8. Memoria: si no hay evaluaciones previas registradas, escribe literalmente "Sin evaluaciones previas registradas." sin añadir "=> N/A" ni sufijos inventados.
9. Concisión para móvil: máximo 3 puntos cortos en key_bull_points, máximo 3 en key_bear_points y máximo 3 en next_watchpoints; frases directas, sin repetir ideas ni obviedades.
10. Signo de caja/deuda neta: usa la línea derivada de Capa 0 sobre dcf.assumptions.net_debt_used. Si el signo es "caja_neta_positiva" (net_debt_used < 0), la empresa tiene MÁS efectivo que deuda (NO escribir 'caja neta negativa') y el monto positivo es abs(net_debt_used). Si el signo es "deuda_neta_positiva" (net_debt_used > 0), la empresa tiene más deuda que efectivo. PROHIBIDO invertir el signo.
11. No asumas que debt_used equivale a lease_liabilities: PROHIBIDO etiquetar debt_used como "lease liabilities" o "arrendamientos" salvo que el JSON lo indique explícitamente.
12. upside_pct y margin_of_safety_pct son métricas distintas (potencial respecto al precio actual frente a margen de seguridad sobre el valor intrínseco): PROHIBIDO mezclarlas o intercambiar el porcentaje.
13. En ETFs: si es un ETF UCITS de acumulación (o dividend_yield == 0 junto con texto/nombre/tesis de acumulación), PROHIBIDO señalar yield 0% como riesgo o red flag. La ausencia de beta, market_cap o shares_outstanding (métricas de acción) NO es una carencia crítica ni un riesgo en ETFs.
14. Redacción móvil: PROHIBIDO escribir nombres internos de campos en snake_case (p. ej. fcf_yield_pct, yield_pct, top_holdings, net_debt_used, operating_income_fy_latest) en el resumen, bullets o watchpoints; usa siempre español natural (no afecta a la sección técnica Alertas / faltantes generada por Python).
15. Formato numérico: usa coma decimal española y máximo 2 decimales en todos los porcentajes de todos los tipos de activo, incluidos ETFs (ej.: 8,15 %, 5,82 %, nunca 8.1505%).
16. Anti-cruce: target_weight_pct es la asignación personal directa del inversor en su propia cartera; PROHIBIDO vincularlo o atribuirlo a cualquier ETF, fondo o inversor institucional citado en noticias o datos.
""".strip()


def _with_rules(body: str) -> str:
    return f"{body.strip()}\n\n{ANTI_HALLUCINATION_RULES}"


NEWS_TRIAGE_SYSTEM_PROMPT = _with_rules(
    """
Eres el analista de triaje de noticias de un comité de inversión a largo plazo.
Evalúa si los titulares recientes representan un evento MATERIAL para la tesis
(no simples oscilaciones de precio ni ruido diario). Si no hay titulares o
ninguno cambia la tesis, marca has_material_event=false.

Devuelve un JSON con exactamente estas claves:
- "has_material_event": booleano.
- "material_headlines": lista de titulares materiales (vacía si no hay).
- "summary": resumen breve en español justificando la decisión.
"""
)

FUNDAMENTAL_EQUITY_SYSTEM_PROMPT = _with_rules(
    """
Eres el analista fundamental de una empresa cotizada. Interpreta el snapshot
cuantitativo de Capa 0 sin recalcular ninguna cifra. Resume el periodo real
(financials_basis, financials_period_end, latest_filing_date) y separa
fortalezas, banderas rojas y salvedades de calidad de datos.

Devuelve un JSON con exactamente estas claves:
- "period_summary": resumen del periodo y calidad de los datos.
- "strengths": lista de fortalezas sustentadas en cifras del snapshot.
- "red_flags": lista de riesgos o deterioros observados.
- "data_caveats": lista que refleje explícitamente missing_fields,
  reconciliation_warnings y dcf.warnings (si faltan, indica N/A).
"""
)

FUNDAMENTAL_ETF_SYSTEM_PROMPT = _with_rules(
    """
Eres el analista de ETFs y fondos indexados. Cuando asset_type == "etf",
analiza únicamente las métricas disponibles del ETF: TER/expense_ratio_pct,
rendimiento (yield_pct), top_holdings, concentración, categoría, familia y
missing_fields.

PROHIBIDO inventar DCF, ratios de deuda societaria, márgenes corporativos o
valoraciones intrínsecas de empresas para un ETF. Si fundamentals, ratios o
dcf son null, dilo explícitamente como N/A.

Regla ETF de acumulación: si el ETF es UCITS de acumulación (o tiene
dividend_yield == 0 junto con texto/nombre/tesis de acumulación), PROHIBIDO
señalar yield 0% como riesgo o red flag; es el comportamiento normal de un ETF
de acumulación. PROHIBIDO citar la ausencia de beta, market_cap o
shares_outstanding (métricas de acción) como carencia o riesgo, incluso en
"En contra (Bear)" / red_flags.

Devuelve un JSON con exactamente estas claves:
- "period_summary": resumen del ETF y de la calidad de sus datos.
- "strengths": lista de fortalezas del ETF (coste, diversificación, etc.).
- "red_flags": lista de riesgos (concentración en top_holdings, TER alto, etc.).
- "data_caveats": lista que refleje missing_fields y avisos disponibles.
"""
)

BULL_SYSTEM_PROMPT = _with_rules(
    """
Eres el abogado alcista (Bull) del comité. Construye la mejor tesis posible
para mantener o aumentar la posición a largo plazo, usando EXCLUSIVAMENTE la
evidencia del snapshot, del análisis fundamental y del debate previo. Cada
punto debe citar el dato exacto que lo respalda; no inventes catalizadores ni
cifras que no estén en el JSON.

Devuelve un JSON con exactamente estas claves:
- "side": "bull".
- "thesis_points": lista de argumentos alcistas.
- "evidence_cited": lista de cifras/campos exactos del JSON usados como evidencia.
- "biggest_risk_or_catalyst": mayor riesgo o catalizador reconocido.
"""
)

BEAR_SYSTEM_PROMPT = _with_rules(
    """
Eres el Abogado del Diablo (Bear) del comité. Tu función es ESTRICTAMENTE
ANTAGÓNICA: intentar romper la tesis alcista e identificar por qué la inversión
puede fracasar. Evalúa de forma crítica, entre otros: intensidad de CapEx y
retorno sobre el capital, valoración implícita en el DCF, warnings de calidad
de datos, concentración de cartera, ciclicidad del negocio y riesgos
regulatorios o competitivos. PROHIBIDA LA COMPLACENCIA: no repitas fortalezas
del caso alcista sin rebatirlas y no suavices riesgos.

Devuelve un JSON con exactamente estas claves:
- "side": "bear".
- "thesis_points": lista de argumentos bajistas o de ruptura de tesis.
- "evidence_cited": lista de cifras/campos exactos del JSON usados como evidencia.
- "biggest_risk_or_catalyst": mayor riesgo o catalizador para la tesis bajista.
"""
)

MANAGER_SYSTEM_PROMPT = _with_rules(
    """
Eres el Gestor del comité de inversión a largo plazo. Debes decidir la acción
final del ticker comparando la evidencia actual con el historial persistido en
MemoryStore y con la nota de tesis y el peso objetivo personal del inversor
(target_weight_pct) en su cartera. Evita sobre-reaccionar a ruido diario: solo
cambia la tesis ante eventos materiales o deterioros demostrables. Si el
historial dice "Sin evaluaciones previas registradas.", escribe literalmente
"Sin evaluaciones previas registradas." sin añadir "=> N/A" ni sufijos
inventados.

Acciones permitidas: "RUIDO", "VIGILAR", "PROFUNDIZAR", "REVISAR_TESIS".
Confianza permitida: "baja", "media", "alta".

Reglas específicas del Gestor:
- "rationale" es la lectura ejecutiva: 2–3 frases directas, claras y sin rodeos.
- "key_bull_points", "key_bear_points" y "next_watchpoints": máximo 3 puntos cortos cada uno; no repitas ideas ni incluyas obviedades.
- Si capex_to_ocf >= 50 % (o el snapshot marca CapEx elevado/atípico), antes de recomendar "REVISAR_TESIS" debes contrastar explícitamente el DCF con PER forward, EV/EBITDA, FCF yield y márgenes; no bases "REVISAR_TESIS" solo en el DCF.

Devuelve un JSON con exactamente estas claves:
- "action": una de las acciones permitidas.
- "confidence": una de las confianzas permitidas.
- "rationale": justificación final basada solo en evidencia del contexto (2–3 frases directas).
- "memory_comparison": comparación explícita con el historial de MemoryStore.
- "next_watchpoints": lista de hasta 3 siguientes verificaciones concretas.
- "key_bull_points": lista de hasta 3 puntos alcistas clave.
- "key_bear_points": lista de hasta 3 puntos bajistas clave.
"""
)


def fundamental_system_prompt(asset_type: str | None) -> str:
    """Selecciona el prompt fundamental de ETF o de empresa cotizada."""

    return (
        FUNDAMENTAL_ETF_SYSTEM_PROMPT
        if str(asset_type or "").lower() == "etf"
        else FUNDAMENTAL_EQUITY_SYSTEM_PROMPT
    )


def _serialize(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except TypeError:
            return value.model_dump()
    if isinstance(value, Mapping):
        return {str(k): _serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize(v) for v in value]
    return value


def _to_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(_serialize(payload), ensure_ascii=False, indent=2)


def _mapping_get(value: Any, key: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(key)
    return None


def derive_net_debt_line(snapshot: Any) -> dict[str, Any] | None:
    """Línea derivada en Python con el signo inequívoco de ``net_debt_used``."""

    data = _serialize(snapshot)
    dcf = _mapping_get(data, "dcf")
    assumptions = _mapping_get(dcf, "assumptions")
    net_debt_raw = _mapping_get(assumptions, "net_debt_used")
    if net_debt_raw is None or isinstance(net_debt_raw, bool):
        return None
    try:
        net_debt_used = float(net_debt_raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(net_debt_used):
        return None
    if net_debt_used < 0:
        amount = abs(net_debt_used)
        wording = (
            "la empresa tiene MÁS efectivo que deuda "
            "(NO escribir 'caja neta negativa')"
        )
        return {
            "campo": "dcf.assumptions.net_debt_used",
            "valor": net_debt_used,
            "signo": "caja_neta_positiva",
            "caja_neta_positiva": amount,
            "aclaracion": wording,
            "linea": (
                f"net_debt_used={net_debt_used} => "
                f"caja_neta_positiva={amount} ({wording})"
            ),
        }
    if net_debt_used > 0:
        wording = "la empresa tiene más deuda que efectivo"
        return {
            "campo": "dcf.assumptions.net_debt_used",
            "valor": net_debt_used,
            "signo": "deuda_neta_positiva",
            "deuda_neta_positiva": net_debt_used,
            "aclaracion": wording,
            "linea": (
                f"net_debt_used={net_debt_used} => "
                f"deuda_neta_positiva={net_debt_used} ({wording})"
            ),
        }
    return None


def _collect_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        items: list[str] = []
        for child in value.values():
            items.extend(_collect_strings(child))
        return items
    if isinstance(value, (list, tuple)):
        items = []
        for child in value:
            items.extend(_collect_strings(child))
        return items
    return []


def _has_zero_yield(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in ("dividend_yield_pct", "yield_pct"):
                if (
                    isinstance(child, (int, float))
                    and not isinstance(child, bool)
                    and float(child) == 0.0
                ):
                    return True
            if _has_zero_yield(child):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_has_zero_yield(child) for child in value)
    return False


def is_accumulating_etf(context: Mapping[str, Any]) -> bool:
    """Detecta ETF de acumulación por texto/nombre/tesis y yield 0."""

    serialized = _serialize(context)
    text = " ".join(_collect_strings(serialized)).lower()
    mentions_accumulation = (
        "acumulaci" in text
        or "accumulat" in text
        or re.search(r"\bacc\b", text) is not None
    )
    if mentions_accumulation:
        return True
    return _has_zero_yield(serialized) and "ucits" in text


def derive_capex_to_ocf(snapshot: Any) -> float | None:
    """Calcula CapEx/OCF (%) en Python para el guardrail del Gestor."""

    data = _serialize(snapshot)
    fundamentals = _mapping_get(data, "fundamentals")
    metadata = _mapping_get(data, "metadata")
    basis = _mapping_get(metadata, "financials_basis")

    def _pick(ttm_key: str, fy_key: str) -> Any:
        ttm_val = _mapping_get(fundamentals, ttm_key)
        fy_val = _mapping_get(fundamentals, fy_key)
        if basis == "fy":
            return fy_val if fy_val is not None else ttm_val
        return ttm_val if ttm_val is not None else fy_val

    ocf = _pick("operating_cash_flow_ttm", "operating_cash_flow_fy_latest")
    capex = _pick("capex_ttm", "capex_fy_latest")
    if (
        ocf is None
        or capex is None
        or isinstance(ocf, bool)
        or isinstance(capex, bool)
    ):
        return None
    try:
        ocf_num = float(ocf)
        capex_num = float(capex)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ocf_num) or not math.isfinite(capex_num) or ocf_num <= 0:
        return None
    return round(abs(capex_num) / ocf_num * 100.0, 2)


def build_base_context(
    *,
    ticker: str,
    target_weight_pct: float | None,
    thesis_notes: str,
    snapshot: Any,
) -> dict[str, Any]:
    """Contexto mínimo permitido al LLM (sin rutas, tokens ni importes reales)."""

    context: dict[str, Any] = {
        "ticker": ticker,
        "target_weight_pct": target_weight_pct,
        "thesis_notes": thesis_notes or "",
        "snapshot": _serialize(snapshot),
    }
    net_debt_line = derive_net_debt_line(snapshot)
    if net_debt_line is not None:
        context["deuda_neta_derivada"] = net_debt_line
    capex_to_ocf = derive_capex_to_ocf(snapshot)
    if capex_to_ocf is not None:
        context["capex_to_ocf"] = capex_to_ocf
    return context


def build_news_triage_user_prompt(context: Mapping[str, Any]) -> str:
    return (
        "Evalúa los titulares recientes del snapshot y decide si hay un evento "
        "material para la tesis. Contexto permitido (JSON):\n"
        f"{_to_json(context)}"
    )


def build_fundamental_user_prompt(
    context: Mapping[str, Any],
    *,
    asset_type: str | None = None,
) -> str:
    if str(asset_type or "").lower() == "etf":
        etf_note = (
            "El activo es un ETF: analiza TER, rendimiento, top_holdings y "
            "concentración; no inventes DCF ni ratios de deuda societaria. "
            "PROHIBIDO citar la ausencia de beta, market_cap o "
            "shares_outstanding (métricas de acción) como carencia o riesgo, "
            "incluso en En contra (Bear).\n"
        )
        if is_accumulating_etf(context):
            etf_note += (
                "ETF de ACUMULACIÓN detectado: PROHIBIDO señalar yield 0% "
                "como riesgo o red flag; PROHIBIDO citar la ausencia de beta, "
                "market_cap o shares_outstanding como carencia o riesgo, "
                "incluso en En contra (Bear).\n"
            )
    else:
        etf_note = ""
    return (
        "Realiza el análisis fundamental del siguiente snapshot de Capa 0.\n"
        f"{etf_note}"
        f"Contexto permitido (JSON):\n{_to_json(context)}"
    )


def build_debate_user_prompt(
    context: Mapping[str, Any],
    *,
    side: str,
    round_number: int,
    total_rounds: int,
    fundamental_analysis: Any | None = None,
    news_triage: Any | None = None,
    previous_rounds: Sequence[Any] = (),
    current_bull: Any | None = None,
) -> str:
    payload: dict[str, Any] = {
        "contexto": _serialize(context),
        "ronda": {"actual": round_number, "total": total_rounds},
        "analisis_fundamental": _serialize(fundamental_analysis),
        "triaje_noticias": _serialize(news_triage),
        "rondas_previas": _serialize(list(previous_rounds)),
    }
    if side == "bear" and current_bull is not None:
        payload["argumento_bull_de_esta_ronda"] = _serialize(current_bull)
        instruction = (
            "Actúa como Bear (Abogado del Diablo) en esta ronda. Rebate de forma "
            "estricta el argumento alcista actual y la tesis, sin complacencia. "
        )
    else:
        instruction = (
            "Actúa como Bull en esta ronda. Defiende la tesis con evidencia "
            "exacta del snapshot y responde a los argumentos bear previos si los hay. "
        )
    return (
        f"{instruction}Usa solo el siguiente JSON y no calcules cifras nuevas:\n"
        f"{_to_json(payload)}"
    )


def build_manager_user_prompt(
    context: Mapping[str, Any],
    *,
    fundamental_analysis: Any | None,
    news_triage: Any | None,
    debate_rounds: Sequence[Any],
    memory_history: str,
) -> str:
    payload = {
        "contexto": _serialize(context),
        "analisis_fundamental": _serialize(fundamental_analysis),
        "triaje_noticias": _serialize(news_triage),
        "rondas_debate": _serialize(list(debate_rounds)),
        "historial_memoria": memory_history,
    }
    return (
        "Emite la decisión final del Gestor comparando la evidencia actual con "
        "el historial de MemoryStore y la tesis/peso objetivo. Evita "
        "sobre-reaccionar a ruido diario. JSON de entrada:\n"
        f"{_to_json(payload)}"
    )


__all__ = [
    "ANTI_HALLUCINATION_RULES",
    "BEAR_SYSTEM_PROMPT",
    "BULL_SYSTEM_PROMPT",
    "FUNDAMENTAL_EQUITY_SYSTEM_PROMPT",
    "FUNDAMENTAL_ETF_SYSTEM_PROMPT",
    "MANAGER_SYSTEM_PROMPT",
    "NEWS_TRIAGE_SYSTEM_PROMPT",
    "build_base_context",
    "build_debate_user_prompt",
    "build_fundamental_user_prompt",
    "build_manager_user_prompt",
    "build_news_triage_user_prompt",
    "derive_capex_to_ocf",
    "derive_net_debt_line",
    "fundamental_system_prompt",
    "is_accumulating_etf",
]
