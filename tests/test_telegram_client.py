"""Tests unitarios de src/notify/telegram.py con httpx.MockTransport (offline)."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest

from src.config import Settings
from src.notify.telegram import (
    TelegramAPIError,
    TelegramClient,
    TelegramConfigError,
    TelegramError,
)
from src.utils import REDACTED

TOKEN = "123456:TEST-token-abc_SECRET"
CHAT_ID = "-1001234567890"


def _make_client(handler: Any, **kwargs: Any) -> tuple[TelegramClient, list[float], list[httpx.Request]]:
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    transport = httpx.MockTransport(wrapped)
    client = TelegramClient(
        bot_token=TOKEN,
        chat_id=CHAT_ID,
        transport=transport,
        sleeper=sleeps.append,
        **kwargs,
    )
    return client, sleeps, requests


def _body(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content.decode("utf-8"))


def _ok_response(message_id: int = 1) -> httpx.Response:
    return httpx.Response(
        200,
        json={"ok": True, "result": {"message_id": message_id, "text": "ok"}},
    )


def test_send_message_success_and_payload() -> None:
    client, sleeps, requests = _make_client(lambda _req: _ok_response(42))
    try:
        result = client.send_message("Hola <b>mundo</b> & Cía")
    finally:
        client.close()

    assert result["ok"] is True
    assert result["result"]["message_id"] == 42
    assert sleeps == []
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert request.url.path == f"/bot{TOKEN}/sendMessage"
    assert _body(request) == {
        "chat_id": CHAT_ID,
        "text": "Hola <b>mundo</b> & Cía",
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    assert request.extensions["timeout"]["read"] == pytest.approx(10.0)


def test_custom_timeout_and_parse_mode_none() -> None:
    client, _, requests = _make_client(lambda _req: _ok_response(), timeout=3.5)
    try:
        client.send_message(
            "texto",
            parse_mode=None,
            disable_web_page_preview=False,
            chat_id="999",
        )
    finally:
        client.close()
    body = _body(requests[0])
    assert "parse_mode" not in body
    assert body["chat_id"] == "999"
    assert body["disable_web_page_preview"] is False
    assert requests[0].extensions["timeout"]["read"] == pytest.approx(3.5)


def test_repr_and_str_never_leak_token_or_chat_id() -> None:
    client, _, _ = _make_client(lambda _req: _ok_response())
    try:
        rendered = f"{client!r} {client!s}"
    finally:
        client.close()
    assert TOKEN not in rendered
    assert "TEST-token-abc_SECRET" not in rendered
    assert CHAT_ID not in rendered
    assert "SecretStr('**********')" in rendered


def test_429_reads_retry_after_from_json_and_retries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    responses = [
        httpx.Response(
            429,
            json={
                "ok": False,
                "error_code": 429,
                "description": "Too Many Requests: retry after 7",
                "parameters": {"retry_after": 7},
            },
        ),
        _ok_response(7),
    ]

    def handler(_req: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    client, sleeps, requests = _make_client(handler)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.notify.telegram"):
        try:
            result = client.send_message("hola")
        finally:
            client.close()

    assert result["ok"] is True
    assert sleeps == [7.0]
    assert len(requests) == 2
    assert TOKEN not in caplog.text
    assert "TEST-token-abc_SECRET" not in caplog.text


def test_429_reads_top_level_retry_after_and_header_fallback() -> None:
    responses = [
        httpx.Response(429, json={"ok": False, "retry_after": 2.5}),
        httpx.Response(429, text="rate limited", headers={"Retry-After": "4"}),
        _ok_response(9),
    ]

    def handler(_req: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    client, sleeps, requests = _make_client(handler, max_retries=2)
    try:
        result = client.send_message("hola")
    finally:
        client.close()

    assert result["ok"] is True
    assert sleeps == [2.5, 4.0]
    assert len(requests) == 3


def test_429_exhausted_raises_api_error_with_retry_after() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={
                "ok": False,
                "description": f"Too Many Requests {TOKEN}",
                "parameters": {"retry_after": 3},
            },
        )

    client, sleeps, requests = _make_client(handler, max_retries=1)
    with pytest.raises(TelegramAPIError) as excinfo:
        try:
            client.send_message("hola")
        finally:
            client.close()

    exc = excinfo.value
    assert exc.status_code == 429
    assert exc.retry_after == 3.0
    assert sleeps == [3.0]
    assert len(requests) == 2
    assert TOKEN not in str(exc)
    assert TOKEN not in repr(exc)
    assert REDACTED in str(exc)


def test_5xx_exponential_backoff_then_success(caplog: pytest.LogCaptureFixture) -> None:
    responses = [
        httpx.Response(502, text="Bad Gateway"),
        httpx.Response(503, text="Service Unavailable"),
        _ok_response(11),
    ]

    def handler(_req: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    client, sleeps, requests = _make_client(
        handler,
        max_retries=2,
        backoff_base=0.5,
        backoff_factor=2.0,
        jitter=0.0,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.notify.telegram"):
        try:
            result = client.send_message("hola")
        finally:
            client.close()

    assert result["ok"] is True
    assert sleeps == [0.5, 1.0]
    assert len(requests) == 3
    assert TOKEN not in caplog.text


def test_5xx_respects_max_backoff(caplog: pytest.LogCaptureFixture) -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="error")

    client, sleeps, requests = _make_client(
        handler,
        max_retries=3,
        backoff_base=10.0,
        backoff_factor=2.0,
        max_backoff=12.0,
    )
    with pytest.raises(TelegramAPIError):
        try:
            client.send_message("hola")
        finally:
            client.close()

    assert sleeps == [10.0, 12.0, 12.0]
    assert len(requests) == 4


def test_5xx_exhausted_error_redacts_token_from_description() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={"ok": False, "description": f"fallo interno token={TOKEN}"},
        )

    client, sleeps, requests = _make_client(handler, max_retries=1)
    with pytest.raises(TelegramAPIError) as excinfo:
        try:
            client.send_message("hola")
        finally:
            client.close()

    exc = excinfo.value
    assert exc.status_code == 500
    assert sleeps == [0.5]
    assert len(requests) == 2
    assert TOKEN not in str(exc)
    assert TOKEN not in repr(exc)
    assert exc.description is not None and TOKEN not in exc.description
    assert REDACTED in str(exc)


def test_4xx_is_not_retried_and_does_not_leak_token() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"ok": False, "description": f"Bad Request bot{TOKEN}"},
        )

    client, sleeps, requests = _make_client(handler, max_retries=3)
    with pytest.raises(TelegramAPIError) as excinfo:
        try:
            client.send_message("hola")
        finally:
            client.close()

    exc = excinfo.value
    assert exc.status_code == 400
    assert sleeps == []
    assert len(requests) == 1
    assert TOKEN not in str(exc)
    assert "TEST-token-abc_SECRET" not in str(exc)
    assert REDACTED in str(exc)


def test_transport_error_is_retried_and_never_leaks_url_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"no conecta con {request.url}", request=request)

    client, sleeps, requests = _make_client(
        handler, max_retries=2, backoff_base=0.25, backoff_factor=2.0
    )
    with pytest.raises(TelegramError) as excinfo:
        try:
            client.send_message("hola")
        finally:
            client.close()

    exc = excinfo.value
    assert sleeps == [0.25, 0.5]
    assert len(requests) == 3
    assert not isinstance(exc, TelegramConfigError)
    assert TOKEN not in str(exc)
    assert "TEST-token-abc_SECRET" not in str(exc)
    assert exc.__cause__ is None
    assert exc.__context__ is None


def test_timeout_is_retried_then_raises_without_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timeout en {request.url}", request=request)

    client, sleeps, requests = _make_client(handler, max_retries=1)
    with pytest.raises(TelegramError) as excinfo:
        try:
            client.send_message("hola")
        finally:
            client.close()

    exc = excinfo.value
    assert sleeps == [0.5]
    assert len(requests) == 2
    assert TOKEN not in str(exc)
    assert "TEST-token-abc_SECRET" not in str(exc)


def test_invalid_json_on_success_raises_api_error() -> None:
    client, _, _ = _make_client(lambda _req: httpx.Response(200, text="<html>no json</html>"))
    with pytest.raises(TelegramAPIError):
        try:
            client.send_message("hola")
        finally:
            client.close()


def test_ok_false_with_http_200_raises_api_error() -> None:
    client, _, _ = _make_client(
        lambda _req: httpx.Response(200, json={"ok": False, "description": "bad"})
    )
    with pytest.raises(TelegramAPIError) as excinfo:
        try:
            client.send_message("hola")
        finally:
            client.close()
    assert excinfo.value.status_code == 200


def test_dry_run_returns_payload_without_network() -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok_response()

    # dry_run=True en constructor
    client, sleeps, requests = _make_client(handler, dry_run=True)
    try:
        payload = client.send_message("mensaje de prueba")
        payloads = client.send_messages(["uno", "dos"], delay_between=5.0)
    finally:
        client.close()

    assert calls == 0
    assert requests == []
    assert sleeps == []
    assert payload == {
        "chat_id": CHAT_ID,
        "text": "mensaje de prueba",
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    assert [p["text"] for p in payloads] == ["uno", "dos"]
    assert all(p["chat_id"] == CHAT_ID for p in payloads)

    # dry_run=True por llamada sobre cliente real
    client2, sleeps2, requests2 = _make_client(handler)
    try:
        payload2 = client2.send_message("otro", dry_run=True, chat_id=12345)
    finally:
        client2.close()
    assert calls == 0
    assert requests2 == []
    assert payload2["chat_id"] == "12345"
    assert payload2["text"] == "otro"


def test_missing_token_or_chat_id_raises_config_error_without_network() -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok_response()

    transport = httpx.MockTransport(handler)

    with pytest.raises(TelegramConfigError) as excinfo:
        TelegramClient(bot_token="", chat_id=CHAT_ID, transport=transport).send_message("x")
    assert "TELEGRAM_BOT_TOKEN" in str(excinfo.value)

    with pytest.raises(TelegramConfigError) as excinfo2:
        TelegramClient(bot_token=TOKEN, chat_id="", transport=transport).send_message(
            "x", dry_run=True
        )
    assert "TELEGRAM_CHAT_ID" in str(excinfo2.value)
    assert calls == 0


def test_from_settings_uses_secret_fields() -> None:
    settings = Settings.from_env(
        env={
            "TELEGRAM_BOT_TOKEN": TOKEN,
            "TELEGRAM_CHAT_ID": CHAT_ID,
        }
    )
    sleeps: list[float] = []
    transport = httpx.MockTransport(lambda _req: _ok_response(5))
    client = TelegramClient.from_settings(
        settings, transport=transport, sleeper=sleeps.append
    )
    try:
        result = client.send_message("hola")
    finally:
        client.close()
    assert result["result"]["message_id"] == 5
    assert sleeps == []


def test_send_messages_sequential_with_delay() -> None:
    client, sleeps, requests = _make_client(
        lambda _req: _ok_response(), max_retries=0
    )
    try:
        results = client.send_messages(["uno", "dos", "tres"], delay_between=1.5)
    finally:
        client.close()
    assert len(results) == 3
    assert len(requests) == 3
    assert [r["result"]["message_id"] for r in results] == [1, 1, 1]
    assert sleeps == [1.5, 1.5]


def test_constructor_validates_arguments() -> None:
    with pytest.raises(ValueError):
        TelegramClient(bot_token=TOKEN, chat_id=CHAT_ID, timeout=0)
    with pytest.raises(ValueError):
        TelegramClient(bot_token=TOKEN, chat_id=CHAT_ID, max_retries=-1)
    with pytest.raises(ValueError):
        TelegramClient(bot_token=TOKEN, chat_id=CHAT_ID, backoff_factor=0)
    with pytest.raises(ValueError):
        TelegramClient(bot_token=TOKEN, chat_id=CHAT_ID, backoff_base=-1)
    with pytest.raises(ValueError):
        TelegramClient(bot_token=TOKEN, chat_id=CHAT_ID, jitter=-1)


def test_client_accepts_secretstr_token_and_context_manager() -> None:
    from pydantic import SecretStr

    transport = httpx.MockTransport(lambda _req: _ok_response(3))
    with TelegramClient(
        bot_token=SecretStr(TOKEN),
        chat_id=SecretStr(CHAT_ID),
        transport=transport,
        sleeper=lambda _d: None,
    ) as client:
        result = client.send_message("hola")
    assert result["ok"] is True
