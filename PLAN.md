# PLAN.md — Hoja de Ruta y Criterios de Aceptación

Plan incremental en 4 fases. Cada fase tiene criterios verificables **PASA / NO PASA**. Ninguna fase se cierra sin ejecutar `pytest` y validar todos los criterios aplicables.

---

## Fase 1 — Fundación, Contratos y Entorno

**Objetivo:** dejar el repositorio estructurado, documentado y listo para desarrollo paralelo entre Antigravity y OpenCode sin lógica de negocio prematura.

### Entregables
- Estructura base de directorios (`config/`, `data/cache/`, `memory/`, `src/*`, `tests/`, `.github/workflows/`).
- Contratos compartidos: `AGENTS.md`, `SPEC.md`, `PLAN.md`.
- Plantillas y configuración: `config/portfolio.example.yaml`, `.env.example`, `.gitignore`, `pyproject.toml`.
- Verificación de entorno local y compatibilidad de dependencias.
- Bootstrap de `.venv` local e instalación reproducible (ticket de cierre de Fase 1 / arranque de Fase 2).

### Criterios de aceptación (PASA / NO PASA)
- **PASA** si existen todas las carpetas y archivos de contrato indicados sin código de producción ni secretos.
- **PASA** si `.env.example` contiene las 12 variables acordadas vacías/placeholder y ningún ID de modelo LLM está hardcodeado.
- **PASA** si `.gitignore` bloquea `.env`, `*.local.yaml` y `data/cache/*` preservando `data/cache/.gitkeep`.
- **PASA** si la resolución de dependencias declaradas en `pyproject.toml` no presenta conflictos entre sí en Python `>=3.11`.
- **NO PASA** si hay credenciales, IBAN, importes en moneda o commits no autorizados.

---

## Fase 2 — Capa 0 Financiera, Utilidades Base, Telegram y CI

**Objetivo:** construir la base determinista sin LLMs, dividida en **2 ramas paralelas sin solapes** (`git worktree`):

- **Rama A (`feat/phase2-layer0-quant`):** contratos Pydantic de Capa 0, conectores de datos (`edgartools`, `yfinance`, fallbacks no-US y ETFs), caché en disco con TTL y motor cuantitativo determinista (`src/data/`, `src/quant/`).
- **Rama B (`feat/phase2-notify-config-ci`):** cargador/validador de configuración YAML y `.env` (`src/config.py`), utilidades comunes (logging sin secretos, escritura atómica), notificador Telegram (`src/notify/`), tests unitarios propios y workflow CI base de `pytest` (`.github/workflows/ci.yml`).

### Criterios de aceptación (PASA / NO PASA)
- **PASA** si `pytest` pasa en verde en ambas ramas de forma independiente y tras el merge, **sin llamadas reales a red**.
- **PASA** si todos los cálculos financieros (márgenes, FCF, CAGR, múltiplos, DCF simple, métricas ETF) están cubiertos por tests con casos borde (`división por cero`, `deuda negativa`, `valores faltantes` -> `None`/`null`, nunca `0`).
- **PASA** si existe al menos un test que verifique el enrutado correcto para `equity_us` (SEC), `equity_intl` (sin SEC) y `etf` (métricas corporativas en `null`).
- **PASA** si el notificador Telegram divide correctamente mensajes `> 4096` caracteres, escapa caracteres especiales, renderiza `None` como `"N/A"` y maneja timeouts/`HTTP 429` sin filtrar el token.
- **PASA** si `.github/workflows/ci.yml` ejecuta `pytest` en cada push/PR en Python `>=3.11`.
- **NO PASA** si aparece cualquier `or 0`, `.fillna(0)` o ID de modelo hardcodeado en el diff.

---

## Fase 3 — Agentes LangGraph, Debate Bull/Bear y Memoria Persistente

**Objetivo:** implementar la capa de razonamiento secuencial y la memoria histórica JSON/Markdown sobre los snapshots deterministas de Capa 0.

### Entregables
- Cliente LLM secuencial (`src/agents/llm_client.py`) con backoff exponencial + jitter en `HTTP 429`/`5xx`, circuit breaker de sesión y cadena configurable `Gemini -> Groq -> OpenRouter` leyendo modelos exclusivamente desde env vars.
- Esquemas Pydantic para `AnalystReport`, `DebateTranscript`, `ManagerDecision` y `MemoryEntry`.
- Grafo `langgraph` (`src/agents/graph.py`) con nodos secuenciales: 3 Analistas -> Debate Bull/Bear (1-2 rondas configurables) -> Gestor.
- Módulo de memoria (`src/memory/`) con persistencia atómica JSON + dossier Markdown y detección de cambios de tesis.
- Suite de tests con LLMs mockeados (incluyendo simulación de `429` y fallback entre proveedores).

### Criterios de aceptación (PASA / NO PASA)
- **PASA** si una prueba simulada de `HTTP 429` en Gemini activa backoff y cae correctamente a Groq, y un fallo en Groq cae a OpenRouter, registrando el `llm_provider` y `llm_model` reales.
- **PASA** si un fallo total de los 3 proveedores termina de forma controlada con `status` explícito y sin inventar informes ni crashear silenciosamente.
- **PASA** si se verifica que **ninguna llamada LLM ocurre en paralelo** durante la ejecución del grafo.
- **PASA** si los prompts reciben `TickerSnapshot` JSON y prohíben recalcular ratios; cualquier campo `null` permanece ausente/explícito en `data_gaps`.
- **PASA** si `memory/` persiste JSON y Markdown de forma atómica, preserva el historial previo y muestra `"N/A"` para campos nulos.
- **NO PASA** si algún test unitario consume cuota real de API o contiene un ID de modelo hardcodeado en código.

---

## Fase 4 — Endurecimiento, Workflows Programados y Piloto End-to-End

**Objetivo:** operar de forma autónoma y segura en GitHub Actions (repo privado) en las tres cadencias.

### Entregables
- CLI / entrypoint de ejecución por modo (`--mode daily|weekly|quarterly`, `--dry-run`, `--tickers`).
- Workflows programados en `.github/workflows/` (`daily.yml`, `weekly.yml`, `quarterly.yml`) con `workflow_dispatch`, caché de `data/cache/`, timeouts y permisos mínimos (`contents: read` o `write` estrictamente acotado si se persiste `memory/`).
- Validación de seguridad: escaneo de secretos, verificación de que `portfolio.local.yaml` nunca entra en git y prueba de alertas reales en Telegram con cartera ficticia.
- Lockfile reproducible (p. ej. `uv.lock` o `requirements.lock`) generado desde un `.venv` limpio.
- Runbook corto de operación, recuperación ante fallos y rotación de claves.

### Criterios de aceptación (PASA / NO PASA)
- **PASA** si los 3 modos ejecutan en `--dry-run` y en ejecución real sobre `portfolio.example.yaml` entregando un mensaje legible en Telegram.
- **PASA** si un ticker no-US y un ETF completan el pipeline completo sin excepciones ni imputación de ceros.
- **PASA** si GitHub Actions ejecuta correctamente al menos una corrida manual (`workflow_dispatch`) en repo privado leyendo únicamente GitHub Secrets.
- **PASA** si un ticker con fuente caída degrada a `"N/A"` y genera warning sin bloquear el resto de la cartera.
- **NO PASA** si queda cualquier secreto en logs de Actions, código o artefactos, o si `pytest` falla.
