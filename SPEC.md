# SPEC.md — Arquitectura y Contratos del Sistema

Sistema gratuito y automatizado de investigación fundamental de cartera a largo plazo. Corre de forma programada en **GitHub Actions (repositorio privado)** y envía resúmenes y alertas a **Telegram**.

> Este documento define la arquitectura objetivo y los contratos JSON entre capas. Ninguna capa debe inventar campos ni alterar contratos sin actualizar este archivo.

---

## 1. Objetivos y restricciones

- **Coste operativo:** 0 €/mes usando tiers gratuitos (GitHub Actions repo privado, SEC EDGAR, `yfinance`, FMP/Finnhub/Twelve Data free tier, Gemini -> Groq -> OpenRouter free tier, Bot API de Telegram).
- **Enfoque:** inversión fundamental a largo plazo (seguimiento de tesis, calidad del negocio, riesgos y valoración; **no** trading intradía ni ejecución automática de órdenes).
- **Privacidad:** repositorio privado; sin importes en moneda, IBAN ni credenciales en código. Solo tickers, pesos objetivo `%` y notas de tesis.
- **Trazabilidad:** todo número proviene de Python (Capa 0) con fuente y fecha; todo argumento LLM referencia datos del snapshot.

---

## 2. Arquitectura por capas

```mermaid
flowchart TD
    CFG["config/portfolio.local.yaml (o Secret en CI)"] --> C0["Capa 0: Ingesta + Motor Cuantitativo Python"]
    CACHE["data/cache/ (TTL por tipo de dato)"] <--> C0
    C0 --> SNAP["TickerSnapshot JSON"]
    SNAP --> AN["Analistas (secuenciales): Fundamental, Macro/Sector, Riesgo"]
    AN --> REP["AnalystReport JSON x3"]
    REP --> DEB["Debate Bull / Bear (1-2 rondas, secuencial)"]
    DEB --> TRANS["DebateTranscript JSON"]
    TRANS --> MGR["Gestor de Cartera (síntesis + tesis)"]
    MEM_R["memory/ (JSON + Markdown previo)"] --> MGR
    MGR --> DEC["ManagerDecision JSON"]
    DEC --> MEM_W["Actualización atómica de memory/"]
    DEC --> TG["Notificador Telegram (resumen <= 4096 chars)"]
```

### Responsabilidades por módulo

| Módulo | Rol | Salida principal |
| :--- | :--- | :--- |
| `src/data/` | Conectores con SEC EDGAR (`edgartools`), `yfinance` y APIs opcionales (FMP, Finnhub, Twelve Data). Caché en disco con TTL. | Raw data normalizado + metadatos de fuente/fecha |
| `src/quant/` | Cálculos deterministas (ratios, márgenes, crecimiento, FCF, múltiplos, DCF/sensibilidad, volatilidad/drawdown, métricas ETF, calidad de datos). | `TickerSnapshot` (Pydantic v2 / JSON) |
| `src/agents/` | Cliente LLM secuencial (`Gemini -> Groq -> OpenRouter`, retry 429), grafo `langgraph` (Analistas -> Debate Bull/Bear 1-2 rondas -> Gestor). | `AnalystReport`, `DebateTranscript`, `ManagerDecision` |
| `src/memory/` | Lectura/escritura atómica del historial por ticker en JSON (máquina) y Markdown (lectura humana + diffs de tesis). | `memory/<TICKER>.json`, `memory/<TICKER>.md`, `memory/index.json` |
| `src/notify/` | Renderizado seguro (sin exceder 4096 chars por mensaje, particionado limpio, escape MarkdownV2/HTML) y envío vía Telegram Bot API (`httpx`). | Confirmación HTTP / log estructurado |

---

## 3. Estrategia por tipo de activo (US vs no-US vs ETFs)

`edgartools` / SEC EDGAR **solo cubre emisores que reportan en EE. UU.** (`10-K`, `10-Q`, `20-F`, `40-F`). El conector de Capa 0 clasifica cada activo según `asset_type` y `region` en la configuración:

| Tipo de activo | Fuente primaria | Cadena de fallback gratuita | Métricas calculadas en Capa 0 | Comportamiento de `null` / `"N/A"` |
| :--- | :--- | :--- | :--- | :--- |
| **`equity_us`** (EE. UU. y ADRs con filing SEC) | `edgartools` (XBRL oficial, requiere `SEC_USER_AGENT`) | `yfinance` -> FMP -> Finnhub -> Twelve Data (precios) | Estados financieros, márgenes, ROIC/ROE, deuda neta/EBITDA, FCF yield, crecimiento/CAGR, múltiplos, DCF simple + sensibilidad | Si un tag XBRL no existe o el filing está desfasado, se marca `null` en `missing_fields` (no se fuerza `0`). |
| **`equity_intl`** (no-US sin filing SEC, p. ej. Europa/Asia) | `yfinance` | FMP (free tier) -> Finnhub (free tier) -> Twelve Data (series de precio) | Mismos ratios **solo con campos verificados disponibles**; `data_quality.tier = "secondary_no_sec"` | No se intenta consultar SEC EDGAR si no tiene CIK. No se convierten monedas silenciosamente: se preserva `currency` original. |
| **`etf`** (ETFs / fondos indexados) | `yfinance` | Twelve Data (precio/series) | Precio, rentabilidad acumulada, drawdown, volatilidad anualizada, dividend yield, TER/expense ratio, AUM, top holdings/exposición si está disponible | DCF, EV/EBITDA, márgenes corporativos y ROIC quedan **`null`** con motivo `"not_applicable_etf"`. El debate evalúa macro, concentración, solapamiento y costes. |

---

## 4. Cadencias de ejecución

Configuradas en `config/portfolio.*.yaml` y disparadas desde `.github/workflows/`:

1. **Diaria (`daily`)**: solo Capa 0 ligera (precio, variación diaria, eventos/alertas de umbral) + alerta Telegram **solo si** se supera un umbral configurado o falla un conector crítico. **0 llamadas LLM** salvo alerta explícita si se habilita.
2. **Semanal (`weekly`)**: Capa 0 actualizada + resumen semanal consolidado por Telegram (movimientos, calidad de datos, estado de tesis vigentes en memoria, desviaciones frente a peso objetivo).
3. **Trimestral (`quarterly` o post-filing detectado)**: Capa 0 completa + 3 Analistas + Debate Bull/Bear (1-2 rondas) + Gestor + actualización de memoria JSON/Markdown + informe completo por Telegram.

> En todos los casos, el número máximo de rondas de debate (`1` o `2`) es configurable para proteger la cuota diaria de los LLMs gratuitos.

---

## 5. Contratos JSON previstos entre capas

Todos los esquemas llevarán `schema_version: "1.0"` y se implementarán con **Pydantic v2**. Los campos ausentes siempre son `null` (nunca `0`).

### 5.1 `TickerSnapshot` (Capa 0 -> Analistas)

```json
{
  "schema_version": "1.0",
  "ticker": "EXUS",
  "asset_type": "equity_us",
  "region": "US",
  "currency": "USD",
  "as_of": "2026-12-23T00:00:00Z",
  "data_sources": {
    "fundamentals": "edgar",
    "price": "yfinance",
    "filing_period": "2026-Q3"
  },
  "data_quality": {
    "tier": "primary_sec",
    "completeness_pct": 92.5,
    "stale_warnings": []
  },
  "price": {
    "close": 100.5,
    "change_1d_pct": -1.2,
    "drawdown_52w_pct": -14.3,
    "volatility_1y_pct": 24.8
  },
  "fundamentals": {
    "revenue_ttm": null,
    "operating_income_ttm": null,
    "net_income_ttm": null,
    "fcf_ttm": null,
    "net_debt": null,
    "shares_diluted": null
  },
  "ratios": {
    "gross_margin_pct": null,
    "operating_margin_pct": null,
    "fcf_margin_pct": null,
    "roic_pct": null,
    "net_debt_to_ebitda": null,
    "revenue_cagr_3y_pct": null
  },
  "valuation": {
    "pe_ttm": null,
    "ev_to_ebitda": null,
    "fcf_yield_pct": null,
    "dcf_base_per_share": null,
    "dcf_assumptions": null
  },
  "etf_metrics": null,
  "missing_fields": ["valuation.ev_to_ebitda"],
  "errors": []
}
```

### 5.2 `AnalystReport` (Analistas -> Debate)

```json
{
  "schema_version": "1.0",
  "ticker": "EXUS",
  "role": "fundamental",
  "as_of": "2026-12-23T00:00:00Z",
  "llm_provider": "gemini",
  "llm_model": "<from-env>",
  "stance": "constructive",
  "conviction": 3,
  "key_points": [
    "Resumen textual basado únicamente en campos no nulos del snapshot."
  ],
  "evidence_refs": ["ratios.fcf_margin_pct", "data_sources.filing_period"],
  "risks": ["Riesgo principal identificado"],
  "data_gaps": ["valuation.ev_to_ebitda"]
}
```

- Valores de `role`: `"fundamental" | "macro_sector" | "risk"`.
- Valores de `stance`: `"constructive" | "neutral" | "cautious" | "insufficient_data"`.
- `conviction`: entero `1..5` o `null` si `insufficient_data`.

### 5.3 `DebateTranscript` (Debate Bull/Bear -> Gestor)

```json
{
  "schema_version": "1.0",
  "ticker": "EXUS",
  "rounds_completed": 2,
  "bull_arguments": [
    {"round": 1, "claim": "...", "evidence_refs": ["..."], "rebuttal_to": null}
  ],
  "bear_arguments": [
    {"round": 1, "claim": "...", "evidence_refs": ["..."], "rebuttal_to": "..."}
  ],
  "unresolved_questions": ["Pregunta clave para el próximo trimestre"],
  "synthesis": "Balance breve de la tensión entre tesis alcista y bajista."
}
```

### 5.4 `ManagerDecision` (Gestor -> Memoria & Telegram)

```json
{
  "schema_version": "1.0",
  "ticker": "EXUS",
  "as_of": "2026-12-23T00:00:00Z",
  "thesis_status": "intact",
  "action": "hold",
  "conviction": 3,
  "target_weight_pct": 25.0,
  "summary": "Síntesis ejecutiva en lenguaje claro.",
  "thesis_changes": ["Sin cambios materiales respecto a la revisión previa."],
  "key_catalysts": ["Catalizador a vigilar"],
  "invalidation_triggers": ["Condición cuantitativa o cualitativa de ruptura"],
  "data_limitations": ["valuation.ev_to_ebitda"],
  "next_review_trigger": "next_quarterly_filing"
}
```

- Valores de `thesis_status`: `"intact" | "strengthened" | "weakened" | "broken" | "insufficient_data"`.
- Valores de `action`: `"hold" | "review_add" | "review_trim" | "review_exit" | "monitor"`. (Siempre son sugerencias de investigación para revisión humana; nunca órdenes automáticas).

### 5.5 `MemoryEntry` (Memoria persistente `memory/`)

- `memory/<TICKER>.json`: lista append-only de entradas históricas con `timestamp`, `run_mode`, `snapshot_summary` (métricas clave con `null` preservado), `decision`, `data_quality`.
- `memory/<TICKER>.md`: dossier legible por humanos actualizado con la tesis actual, cambios respecto a la revisión anterior y tabla histórica compacta (`"N/A"` donde falte dato).
- `memory/index.json`: índice ligero de último análisis por ticker, hash del último filing visto y estado de tesis.

### 5.6 `NotificationPayload` (Salida Telegram)

```json
{
  "schema_version": "1.0",
  "run_mode": "weekly",
  "generated_at": "2026-12-23T00:00:00Z",
  "title": "Resumen Semanal de Cartera",
  "messages": ["Bloque <= 4096 caracteres"],
  "warnings": [],
  "failed_tickers": []
}
```

---

## 6. Resiliencia LLM y control de cuotas

1. **Secuencial estricto:** un ticker y un rol a la vez; pausa configurable opcional entre llamadas.
2. **Retry / Backoff:** ante `HTTP 429` o `5xx` transitorio, reintentos con espera exponencial + jitter (respetando cabecera `Retry-After`).
3. **Fallback ordenado:** `Gemini` (`GEMINI_API_KEY` + `GEMINI_MODEL`) -> `Groq` (`GROQ_API_KEY` + `GROQ_MODEL`) -> `OpenRouter` (`OPENROUTER_API_KEY` + `OPENROUTER_MODEL`).
4. **Circuit breaker de ejecución:** si un proveedor devuelve cuota agotada persistente o credenciales inválidas, se marca como `disabled_for_run` y las siguientes llamadas saltan directamente al siguiente proveedor.
5. **Trazabilidad:** cada salida LLM guarda `llm_provider` y `llm_model` reales que generaron la respuesta.

---

## 7. Caché y operación en GitHub Actions

- **Caché local / CI (`data/cache/`):** TTL sugerido de 12–24 h para precios, 7 días para metadatos/ETFs y 30+ días por `accession_number` para filings SEC inmutables. En GitHub Actions se persiste con `actions/cache`.
- **Configuración privada en CI:** `portfolio.local.yaml` nunca se sube a git; en el repo privado se lee desde un GitHub Secret (p. ej. `PORTFOLIO_CONFIG_YAML`) o archivo privado inyectado en tiempo de ejecución.
- **Memoria persistente en CI:** `memory/` se persiste en el propio repo privado (commit automatizado acotado con `[skip ci]` en Fase 4) o como artifact respaldado. Se validará en Fase 3–4 evitando conflictos con PRs activos.
- **Runner:** Linux (`ubuntu-latest`) con Python `>=3.11` (recomendado Python 3.12/3.13/3.14 según compatibilidad validada de wheels al fijar lockfile).
