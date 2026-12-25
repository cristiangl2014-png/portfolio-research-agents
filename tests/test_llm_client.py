from __future__ import annotations

import json
import logging

import httpx
import pytest
from pydantic import BaseModel

from src.agents.llm_client import (
    LLMAllProvidersError,
    LLMClient,
    LLMConfigError,
    LLMProviderError,
    LLMResponse,
    LLMRouter,
)
from src.config import LLMProviderConfig

GEMINI_KEY = "gemini-secret-key-123"
GROQ_KEY = "groq-secret-key-456"
OPENROUTER_KEY = "openrouter-secret-key-789"


def _provider(name: str, model: str, key: str) -> LLMProviderConfig:
    return LLMProviderConfig(name=name, api_key=key, model=model)


def _gemini_body(text: str) -> dict:
    return {
        "candidates": [
            {"content": {"parts": [{"text": text}], "role": "model"}}
        ],
        "usageMetadata": {
            "promptTokenCount": 3,
            "candidatesTokenCount": 5,
            "totalTokenCount": 8,
        },
    }


def _openai_body(text: str) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {
            "prompt_tokens": 4,
            "completion_tokens": 6,
            "total_tokens": 10,
        },
    }


def test_gemini_success_header_and_no_key_in_url() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_gemini_body("Hola mundo"))

    client = LLMClient(
        [_provider("gemini", "test-gemini-model", GEMINI_KEY)],
        max_retries=0,
        jitter=0.0,
        sleeper=lambda _: None,
        transport=httpx.MockTransport(handler),
    )
    response = client.generate_text(
        "Sistema", "Usuario", temperature=0.3, max_tokens=123
    )

    assert isinstance(response, LLMResponse)
    assert response.text == "Hola mundo"
    assert response.provider == "gemini"
    assert response.model == "test-gemini-model"
    assert response.usage == {
        "prompt_tokens": 3,
        "completion_tokens": 5,
        "total_tokens": 8,
    }
    assert len(seen) == 1
    request = seen[0]
    assert (
        str(request.url)
        == "https://generativelanguage.googleapis.com/v1beta/models/"
        "test-gemini-model:generateContent"
    )
    assert request.headers["x-goog-api-key"] == GEMINI_KEY
    assert "key=" not in str(request.url)
    assert request.url.query == b""
    payload = json.loads(request.content)
    assert payload["systemInstruction"]["parts"][0]["text"] == "Sistema"
    assert payload["contents"][0]["parts"][0]["text"] == "Usuario"
    assert payload["generationConfig"]["temperature"] == 0.3
    assert payload["generationConfig"]["maxOutputTokens"] == 123
    assert GEMINI_KEY not in repr(client)
    assert GEMINI_KEY not in str(client)
    assert GEMINI_KEY not in repr(response)


def test_fallback_gemini_429_exhausted_to_groq() -> None:
    hosts: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(
                429,
                headers={"Retry-After": "1.5"},
                json={"error": {"message": "cuota agotada"}},
            )
        assert request.url.host == "api.groq.com"
        assert (
            request.url.path == "/openai/v1/chat/completions"
        )
        assert request.headers["authorization"] == f"Bearer {GROQ_KEY}"
        payload = json.loads(request.content)
        assert payload["model"] == "test-groq-model"
        assert payload["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
        ]
        return httpx.Response(200, json=_openai_body("ok groq"))

    client = LLMClient(
        [
            _provider("gemini", "test-gemini-model", GEMINI_KEY),
            _provider("groq", "test-groq-model", GROQ_KEY),
        ],
        max_retries=2,
        backoff_base=0.5,
        backoff_factor=2.0,
        jitter=0.0,
        sleeper=sleeps.append,
        transport=httpx.MockTransport(handler),
    )
    response = client.generate_text("sys", "usr")

    assert response.provider == "groq"
    assert response.text == "ok groq"
    assert response.model == "test-groq-model"
    assert response.usage == {
        "prompt_tokens": 4,
        "completion_tokens": 6,
        "total_tokens": 10,
    }
    assert hosts == [
        "generativelanguage.googleapis.com",
        "generativelanguage.googleapis.com",
        "generativelanguage.googleapis.com",
        "api.groq.com",
    ]
    assert sleeps == [1.5, 1.5]


def test_retry_after_header_is_respected_and_recovers() -> None:
    sleeps: list[float] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "7"},
                json={"error": "rate limit"},
            )
        return httpx.Response(200, json=_gemini_body("recuperado"))

    client = LLMClient(
        [_provider("gemini", "test-gemini-model", GEMINI_KEY)],
        max_retries=1,
        jitter=0.0,
        sleeper=sleeps.append,
        transport=httpx.MockTransport(handler),
    )
    response = client.generate_text("s", "u")

    assert response.text == "recuperado"
    assert calls == 2
    assert sleeps == [7.0]


def test_timeout_is_retried_with_exponential_backoff() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("timeout simulado", request=request)
        return httpx.Response(200, json=_gemini_body("tras timeout"))

    client = LLMClient(
        [_provider("gemini", "test-gemini-model", GEMINI_KEY)],
        max_retries=1,
        backoff_base=0.25,
        backoff_factor=2.0,
        jitter=0.0,
        sleeper=sleeps.append,
        transport=httpx.MockTransport(handler),
    )
    response = client.generate_text("s", "u")

    assert response.text == "tras timeout"
    assert attempts == 2
    assert sleeps == [0.25]


def test_generate_json_repair_then_fallback_to_openrouter() -> None:
    class Answer(BaseModel):
        verdict: str
        score: int

    hosts: list[str] = []
    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        hosts.append(host)
        payloads.append(json.loads(request.content))
        if host == "generativelanguage.googleapis.com":
            return httpx.Response(200, json=_gemini_body("esto no es json"))
        if host == "api.groq.com":
            return httpx.Response(
                200, json=_openai_body('{"verdict": "ok"}')
            )
        assert host == "openrouter.ai"
        assert (
            request.headers["authorization"] == f"Bearer {OPENROUTER_KEY}"
        )
        assert request.headers["x-title"] == "Portfolio Research Agents"
        return httpx.Response(
            200,
            json=_openai_body(
                '```json\n{"verdict": "comprar", "score": 7}\n```'
            ),
        )

    client = LLMClient(
        [
            _provider("gemini", "test-gemini-model", GEMINI_KEY),
            _provider("groq", "test-groq-model", GROQ_KEY),
            _provider("openrouter", "test-openrouter-model", OPENROUTER_KEY),
        ],
        max_retries=0,
        jitter=0.0,
        sleeper=lambda _: None,
        openrouter_title="Portfolio Research Agents",
        transport=httpx.MockTransport(handler),
    )
    answer, response = client.generate_json("sys", "analiza", Answer)

    assert answer == Answer(verdict="comprar", score=7)
    assert response.provider == "openrouter"
    assert response.model == "test-openrouter-model"
    assert hosts == [
        "generativelanguage.googleapis.com",
        "generativelanguage.googleapis.com",
        "api.groq.com",
        "api.groq.com",
        "openrouter.ai",
    ]
    # Reintento en Gemini: incluye el error de parseo/validación.
    gemini_repair = payloads[1]["contents"][0]["parts"][0]["text"]
    assert "Error de validación" in gemini_repair
    assert "esto no es json" in gemini_repair
    # Reintento en Groq: incluye el error de validación del campo faltante.
    groq_repair = payloads[3]["messages"][-1]["content"]
    assert "score" in groq_repair
    assert "Field required" in groq_repair


def test_redaction_in_errors_repr_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": (
                        f"keys inválidas {GEMINI_KEY} {GROQ_KEY} "
                        f"{OPENROUTER_KEY}"
                    )
                }
            },
        )

    client = LLMClient(
        [
            _provider("gemini", "test-gemini-model", GEMINI_KEY),
            _provider("groq", "test-groq-model", GROQ_KEY),
            _provider("openrouter", "test-openrouter-model", OPENROUTER_KEY),
        ],
        max_retries=0,
        jitter=0.0,
        sleeper=lambda _: None,
        transport=httpx.MockTransport(handler),
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(LLMAllProvidersError) as excinfo:
            client.generate_text("s", "u")

    combined = f"{excinfo.value!s}\n{excinfo.value!r}\n{caplog.text}"
    for key in (GEMINI_KEY, GROQ_KEY, OPENROUTER_KEY):
        assert key not in combined
        assert key not in repr(client)
    assert len(excinfo.value.errors) == 3
    assert all(
        isinstance(error, LLMProviderError) for error in excinfo.value.errors
    )


def test_transport_exception_is_redacted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            f"fallo de red con {GEMINI_KEY}", request=request
        )

    client = LLMClient(
        [_provider("gemini", "test-gemini-model", GEMINI_KEY)],
        max_retries=0,
        jitter=0.0,
        sleeper=lambda _: None,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(LLMAllProvidersError) as excinfo:
        client.generate_text("s", "u")

    assert GEMINI_KEY not in str(excinfo.value)
    assert GEMINI_KEY not in repr(excinfo.value)


def test_min_interval_seconds_between_sequential_calls() -> None:
    sleeps: list[float] = []
    now = [100.0]
    calls = 0

    def clock() -> float:
        return now[0]

    def sleeper(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_gemini_body(f"ok {calls}"))

    client = LLMClient(
        [_provider("gemini", "test-gemini-model", GEMINI_KEY)],
        max_retries=0,
        jitter=0.0,
        min_interval_seconds=2.5,
        sleeper=sleeper,
        clock=clock,
        transport=httpx.MockTransport(handler),
    )

    assert client.generate_text("s", "u").text == "ok 1"
    assert sleeps == []
    assert client.generate_text("s", "u").text == "ok 2"
    assert sleeps == [2.5]
    assert client.generate_text("s", "u").text == "ok 3"
    assert sleeps == [2.5, 2.5]


def test_gemini_empty_text_error_includes_finish_reason_and_usage_metadata() -> None:
    body = {
        "candidates": [
            {
                "content": {
                    "parts": [{"thought": True, "text": "razonamiento interno"}],
                    "role": "model",
                },
                "finishReason": "MAX_TOKENS",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 11,
            "candidatesTokenCount": 0,
            "thoughtsTokenCount": 2048,
            "totalTokenCount": 2059,
        },
    }
    client = LLMClient(
        [_provider("gemini", "test-gemini-model", GEMINI_KEY)],
        max_retries=0,
        jitter=0.0,
        sleeper=lambda _: None,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=body)
        ),
    )
    with pytest.raises(LLMAllProvidersError) as excinfo:
        client.generate_text("sys", "usr")

    message = str(excinfo.value.errors[0])
    assert "devolvió texto vacío" in message
    assert "finishReason=MAX_TOKENS" in message
    assert "blockReason=N/A" in message
    assert '"thoughtsTokenCount": 2048' in message
    assert '"candidatesTokenCount": 0' in message
    assert '"promptTokenCount": 11' in message
    assert GEMINI_KEY not in message


def test_gemini_without_candidates_includes_block_reason_diagnostics() -> None:
    body = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 7},
    }
    client = LLMClient(
        [_provider("gemini", "test-gemini-model", GEMINI_KEY)],
        max_retries=0,
        jitter=0.0,
        sleeper=lambda _: None,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=body)
        ),
    )
    with pytest.raises(LLMAllProvidersError) as excinfo:
        client.generate_text("sys", "usr")

    message = str(excinfo.value.errors[0])
    assert "sin candidatos" in message
    assert "finishReason=N/A" in message
    assert "blockReason=SAFETY" in message
    assert '"promptTokenCount": 7' in message
    assert GEMINI_KEY not in message


def test_http_error_snippet_keeps_600_redacted_chars() -> None:
    body = (
        ("A" * 350)
        + "MAS_ALLA_DE_300_"
        + ("B" * 150)
        + GEMINI_KEY
        + ("C" * 100)
        + "HIDDEN_FUERA_600"
    )
    client = LLMClient(
        [_provider("gemini", "test-gemini-model", GEMINI_KEY)],
        max_retries=0,
        jitter=0.0,
        sleeper=lambda _: None,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(400, text=body)
        ),
    )
    with pytest.raises(LLMAllProvidersError) as excinfo:
        client.generate_text("sys", "usr")

    message = str(excinfo.value.errors[0])
    assert "MAS_ALLA_DE_300_" in message
    assert "***REDACTED***" in message
    assert GEMINI_KEY not in message
    assert "HIDDEN_FUERA_600" not in message
    snippet = message.split("HTTP 400: ", 1)[1]
    assert len(snippet) <= 600


@pytest.mark.parametrize(
    "error_body",
    [
        {
            "error": {
                "code": 429,
                "message": "Resource exhausted",
                "details": [
                    {
                        "violations": [
                            {
                                "quotaId": (
                                    "GenerateRequestsPerDayPerProjectPerModel-"
                                    "FreeTier"
                                )
                            }
                        ]
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota limit",
                "details": [
                    {
                        "violations": [
                            {
                                "quotaId": "GenerateRequestsPerMinute",
                                "limit": 0,
                            }
                        ]
                    }
                ],
            }
        },
    ],
)
def test_daily_quota_429_fast_fails_to_groq_without_retries(
    error_body: dict,
) -> None:
    hosts: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(
                429,
                headers={"Retry-After": "30"},
                json=error_body,
            )
        assert request.url.host == "api.groq.com"
        return httpx.Response(200, json=_openai_body("ok groq"))

    client = LLMClient(
        [
            _provider("gemini", "test-gemini-model", GEMINI_KEY),
            _provider("groq", "test-groq-model", GROQ_KEY),
        ],
        max_retries=3,
        backoff_base=0.5,
        backoff_factor=2.0,
        jitter=0.0,
        sleeper=sleeps.append,
        transport=httpx.MockTransport(handler),
    )
    response = client.generate_text("sys", "usr")

    assert response.provider == "groq"
    assert response.text == "ok groq"
    assert hosts == [
        "generativelanguage.googleapis.com",
        "api.groq.com",
    ]
    assert sleeps == []


def test_transient_per_minute_429_still_retries_and_recovers() -> None:
    sleeps: list[float] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1"},
                json={
                    "error": {
                        "code": 429,
                        "message": "PerMinute quota",
                        "details": [
                            {
                                "violations": [
                                    {
                                        "quotaId": (
                                            "GenerateRequestsPerMinute"
                                            "PerProjectPerModel"
                                        )
                                    }
                                ]
                            }
                        ],
                    }
                },
            )
        return httpx.Response(200, json=_gemini_body("recuperado"))

    client = LLMClient(
        [_provider("gemini", "test-gemini-model", GEMINI_KEY)],
        max_retries=1,
        jitter=0.0,
        sleeper=sleeps.append,
        transport=httpx.MockTransport(handler),
    )
    response = client.generate_text("s", "u")

    assert response.text == "recuperado"
    assert calls == 2
    assert sleeps == [1.0]


def test_llm_router_selects_bulk_vs_critical_pool_and_node_mapping() -> None:
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "generativelanguage.googleapis.com":
            model = request.url.path.split("/models/", 1)[1].split(":generateContent", 1)[0]
            seen_models.append(model)
            return httpx.Response(200, json=_gemini_body(f"ok {model}"))
        payload = json.loads(request.content)
        seen_models.append(payload["model"])
        return httpx.Response(200, json=_openai_body(f"ok {payload['model']}"))

    router = LLMRouter(
        {
            "bulk": [_provider("gemini", "bulk-model-a", GEMINI_KEY)],
            "critical": [
                _provider("gemini", "critical-model-a", GEMINI_KEY),
                _provider("groq", "critical-model-b", GROQ_KEY),
            ],
        },
        node_roles={
            "triage_news": "bulk",
            "fundamental_analyst": "bulk",
            "debate_bull": "bulk",
            "debate_bear": "critical",
            "manager": "critical",
        },
        max_retries=0,
        jitter=0.0,
        sleeper=lambda _: None,
        transport=httpx.MockTransport(handler),
    )
    assert router.for_role("bulk").generate_text("s", "u").model == "bulk-model-a"
    assert router.for_role("critical").generate_text("s", "u").model == "critical-model-a"
    assert router.for_node("debate_bear")._providers[0].model == "critical-model-a"
    assert router.for_node("manager")._providers[0].model == "critical-model-a"
    assert router.for_node("triage_news")._providers[0].model == "bulk-model-a"
    assert seen_models == ["bulk-model-a", "critical-model-a"]
    assert router.for_role("bulk")._client is router.for_role("critical")._client
    for secret in (GEMINI_KEY, GROQ_KEY):
        assert secret not in repr(router)
        assert secret not in str(router)
    with pytest.raises(LLMConfigError):
        router.for_role("inexistente")
    router.close()


def test_llm_router_shares_global_min_interval_across_roles() -> None:
    sleeps: list[float] = []
    now = [100.0]
    requests: list[str] = []

    def clock() -> float:
        return now[0]

    def sleeper(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "generativelanguage.googleapis.com":
            requests.append("bulk")
            return httpx.Response(200, json=_gemini_body("bulk ok"))
        requests.append("critical")
        return httpx.Response(200, json=_openai_body("critical ok"))

    router = LLMRouter(
        {
            "bulk": [_provider("gemini", "bulk-model", GEMINI_KEY)],
            "critical": [_provider("groq", "critical-model", GROQ_KEY)],
        },
        max_retries=0,
        jitter=0.0,
        min_interval_seconds=2.5,
        sleeper=sleeper,
        clock=clock,
        transport=httpx.MockTransport(handler),
    )

    assert router.for_role("bulk").generate_text("s", "u").text == "bulk ok"
    assert sleeps == []
    # Al cambiar de rol el intervalo global compartido sigue aplicándose.
    assert router.for_role("critical").generate_text("s", "u").text == "critical ok"
    assert sleeps == [2.5]
    assert router.for_role("bulk").generate_text("s", "u").text == "bulk ok"
    assert sleeps == [2.5, 2.5]
    assert requests == ["bulk", "critical", "bulk"]
    router.close()


def test_llm_router_daily_quota_fast_fails_inside_multi_model_gemini_pool() -> None:
    models_seen: list[str] = []
    sleeps: list[float] = []
    daily_quota_body = {
        "error": {
            "code": 429,
            "message": "Resource exhausted",
            "details": [
                {
                    "violations": [
                        {
                            "quotaId": (
                                "GenerateRequestsPerDayPerProjectPerModel-"
                                "FreeTier"
                            )
                        }
                    ]
                }
            ],
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "generativelanguage.googleapis.com":
            model = request.url.path.split("/models/", 1)[1].split(":generateContent", 1)[0]
            models_seen.append(model)
            return httpx.Response(
                429,
                headers={"Retry-After": "30"},
                json=daily_quota_body,
            )
        payload = json.loads(request.content)
        models_seen.append(payload["model"])
        return httpx.Response(200, json=_openai_body("ok groq"))

    router = LLMRouter(
        {
            "critical": [
                _provider("gemini", "gemini-4-hydrogen", GEMINI_KEY),
                _provider("gemini", "gemini-3.8-flash", GEMINI_KEY),
                _provider("groq", "openai/gpt-oss-120b", GROQ_KEY),
            ],
        },
        max_retries=3,
        backoff_base=0.5,
        backoff_factor=2.0,
        jitter=0.0,
        sleeper=sleeps.append,
        transport=httpx.MockTransport(handler),
    )
    response = router.for_role("critical").generate_text("sys", "usr")

    assert response.provider == "groq"
    assert response.text == "ok groq"
    assert models_seen == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "openai/gpt-oss-120b",
    ]
    assert sleeps == []
    router.close()

@pytest.mark.parametrize(
    "quota_body",
    [
        {
            "error": {
                "code": 429,
                "message": "Resource exhausted",
                "details": [
                    {
                        "violations": [
                            {
                                "quotaId": (
                                    "GenerateRequestsPerDayPerProjectPerModel-"
                                    "FreeTier"
                                )
                            }
                        ]
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded",
                "details": [{"violations": [{"quotaId": "free-tier"}]}],
                "limit": 0,
            }
        },
    ],
)
def test_daily_quota_circuit_breaker_skips_http_and_warns_once(
    quota_body: dict,
    caplog: pytest.LogCaptureFixture,
) -> None:
    requests: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "generativelanguage.googleapis.com":
            requests.append("gemini")
            return httpx.Response(
                429,
                headers={"Retry-After": "60"},
                json=quota_body,
            )
        requests.append("groq")
        return httpx.Response(200, json=_openai_body("ok groq"))

    client = LLMClient(
        [
            _provider("gemini", "quota-gemini-model", GEMINI_KEY),
            _provider("groq", "quota-groq-model", GROQ_KEY),
        ],
        max_retries=3,
        backoff_base=0.5,
        backoff_factor=2.0,
        jitter=0.0,
        sleeper=sleeps.append,
        transport=httpx.MockTransport(handler),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.agents.llm_client"):
        first = client.generate_text("sys", "usr")
        second = client.generate_text("sys", "usr")

    assert first.provider == "groq"
    assert second.provider == "groq"
    assert first.text == "ok groq"
    assert second.text == "ok groq"
    # La segunda llamada no repite HTTP contra el modelo agotado.
    assert requests == ["gemini", "groq", "groq"]
    assert sleeps == []
    quota_warnings = [
        record
        for record in caplog.records
        if record.name == "src.agents.llm_client"
        and "cuota diaria" in record.getMessage()
    ]
    assert len(quota_warnings) == 1
    assert "quota-gemini-model" in quota_warnings[0].getMessage()


def test_llm_router_daily_quota_block_is_shared_across_roles(
    caplog: pytest.LogCaptureFixture,
) -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "generativelanguage.googleapis.com":
            requests.append("gemini")
            return httpx.Response(
                429,
                json={"error": {"message": "Resource exhausted PerDay"}},
            )
        requests.append("groq")
        return httpx.Response(200, json=_openai_body("ok groq"))

    router = LLMRouter(
        {
            "bulk": [
                _provider("gemini", "shared-gemini-model", GEMINI_KEY),
                _provider("groq", "shared-groq-model", GROQ_KEY),
            ],
            "critical": [
                _provider("gemini", "shared-gemini-model", GEMINI_KEY),
                _provider("groq", "shared-groq-model", GROQ_KEY),
            ],
        },
        max_retries=2,
        jitter=0.0,
        sleeper=lambda _: None,
        transport=httpx.MockTransport(handler),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.agents.llm_client"):
        bulk = router.for_role("bulk").generate_text("sys", "usr")
        critical = router.for_role("critical").generate_text("sys", "usr")

    assert bulk.text == "ok groq"
    assert critical.text == "ok groq"
    # El par (provider, model) bloqueado se comparte entre roles: 1 solo HTTP a Gemini.
    assert requests == ["gemini", "groq", "groq"]
    quota_warnings = [
        record
        for record in caplog.records
        if record.name == "src.agents.llm_client"
        and "cuota diaria" in record.getMessage()
    ]
    assert len(quota_warnings) == 1
    router.close()
