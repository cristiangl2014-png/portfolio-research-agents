# AGENTS.md — Reglas Compartidas (Antigravity & OpenCode)

Este archivo es el contrato operativo obligatorio para **todos los agentes de código** (Antigravity, OpenCode o cualquier colaborador humano) que trabajen en `portfolio-research-agents`.

Antes de escribir o modificar código en cualquier ticket, lee este archivo junto con `SPEC.md` y `PLAN.md`.

---

## 1. Regla de oro cuantitativa (Capa 0)

- **Python (`src/quant/` y `src/data/`) calcula TODA la aritmética financiera**: ratios, márgenes, tasas de crecimiento, CAGR, FCF, múltiplos, WACC, DCF, sensibilidades, ponderaciones y desviaciones (`drift`).
- **Ningún LLM calcula ratios, múltiplos ni DCF.** Los prompts de agentes reciben únicamente snapshots estructurados (`JSON`) producidos por la Capa 0 y se limitan a interpretar, contrastar y redactar argumentos.
- Si un agente necesita un cálculo adicional que no existe en el snapshot, se abre un ticket en Capa 0; nunca se le pide al LLM que lo estime "a ojo".

## 2. Integridad de datos (`null` / `"N/A"`)

- Todo dato ausente, caducado, no aplicable (p. ej., EV/EBITDA en un ETF) o fallido tras reintentos **debe guardarse como `null` en JSON (`None` en Python) y renderizarse como `"N/A"` en Markdown o Telegram**.
- **Prohibido usar `or 0`, `.fillna(0)` o imputar ceros/promedios** para sustituir valores faltantes.
- Cada objeto cuantitativo debe declarar explícitamente qué campos faltan (`missing_fields`) y de qué fuente/fecha proviene cada dato (`data_sources`, `as_of`).

## 3. Llamadas a LLM y resiliencia ante límites gratuitos

- **Llamadas siempre secuenciales.** Prohibido lanzar llamadas paralelas (`asyncio.gather`, `ThreadPoolExecutor`, fan-out concurrente) contra APIs LLM en tier gratuito.
- **Retry con backoff exponencial (+ jitter)** obligatorio ante `HTTP 429` y errores transitorios `5xx`, respetando `Retry-After` si el proveedor lo envía.
- **Cadena de fallback configurable:** `Gemini -> Groq -> OpenRouter`. Si un proveedor falla definitivamente o agota cuota en la ejecución (circuit breaker por sesión), se pasa al siguiente proveedor de la cadena.
- Si los tres proveedores fallan, el flujo **degrada con honestidad** (registra el fallo en el payload y notifica por Telegram sin inventar análisis).

## 4. Configuración de modelos LLM

- **Prohibido hardcodear IDs de modelos LLM en código fuente** (ni como valores por defecto ocultos).
- Todos los identificadores de modelo se leen desde variables de entorno / configuración: `GEMINI_MODEL`, `GROQ_MODEL`, `OPENROUTER_MODEL`.
- Si una variable de modelo o su API key no están definidas, ese proveedor se omite de la cadena de fallback (con warning estructurado, nunca con excepción silenciosa).

## 5. Seguridad y privacidad

- **Prohibido commitear:**
  - `.env` o cualquier archivo con claves/tokens (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `FMP_API_KEY`, `FINNHUB_API_KEY`, `TWELVE_DATA_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, etc.).
  - Archivos `*.local.yaml` con tu cartera personal.
  - IBAN, números de cuenta de bróker, NIF/DNI ni **patrimonios reales en moneda**.
- La configuración de cartera admite **solo tickers, pesos objetivo en `%`, notas de tesis y criterios de invalidación**.
- No imprimir nunca secretos, cabeceras `Authorization` ni el contenido de `.env` en logs, tests ni mensajes de Telegram.

## 6. Verificación y tests antes de cerrar un ticket

- **Obligatorio ejecutar `pytest` antes de dar un ticket por cerrado.**
- Los tests unitarios y de integración básica **no deben hacer llamadas reales de red** ni consumir cuota LLM (usar fixtures/mocks deterministas).
- Cada bug corregido debe incluir un test de regresión cuando sea razonable.
- Reportar en el cierre del ticket: comandos ejecutados, resultado real de `pytest` y archivos modificados.

## 7. Disciplina de alcance y trabajo en paralelo (`git worktree`)

- **Prohibido editar archivos fuera del alcance del ticket activo.**
- Antigravity y OpenCode pueden trabajar en paralelo en ramas separadas usando `git worktree` (una rama/worktree por ticket).
- **No tocar archivos compartidos de contrato** (`AGENTS.md`, `SPEC.md`, `PLAN.md`, `pyproject.toml`, `.gitignore`) salvo que el ticket activo lo autorice explícitamente.
- Si detectas un bug o mejora fuera de tu alcance, **documéntalo en el reporte del ticket** en lugar de editarlo.
- No hacer `git push --force`, ni mezclar ramas sin revisión del usuario, ni commitear secretos.

## 8. Convenciones técnicas mínimas

- **Python `>=3.11`** (requisito de `edgartools>=6.7` y `pyarrow`).
- Usar `pathlib.Path` y codificación `encoding="utf-8"` explícita (compatibilidad Windows local / Linux GitHub Actions).
- Validar contratos entre capas con **Pydantic v2**.
- Establecer `timeout` explícito en toda petición HTTP (`httpx`).
- Escrituras atómicas (archivo temporal + `os.replace`) al persistir caché o memoria JSON.
- Dependencia de entorno: aislar instalaciones en `.venv` (no modificar el Python global).
