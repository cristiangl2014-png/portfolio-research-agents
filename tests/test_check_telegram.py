from __future__ import annotations

import httpx
import pytest

from scripts.check_telegram import (
    TelegramCheckError,
    fetch_telegram_chat_ids,
    format_report,
)

TOKEN = "123456789:TEST-secret-token-ABC"


def _me_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "ok": True,
            "result": {
                "id": 123456789,
                "is_bot": True,
                "first_name": "Demo",
                "username": "demo_check_bot",
            },
        },
    )


def test_get_me_and_updates_with_chats_found() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert TOKEN in request.url.path
        if request.url.path.endswith("/getMe"):
            return _me_response()
        assert request.url.path.endswith("/getUpdates")
        return httpx.Response(
            200,
            json={
                "ok": True,
                "result": [
                    {
                        "update_id": 1,
                        "message": {
                            "message_id": 10,
                            "date": 1700000000,
                            "chat": {
                                "id": 987654321,
                                "type": "private",
                                "first_name": "Ana",
                                "last_name": "Pérez",
                                "username": "ana_tg",
                            },
                        },
                    },
                    {
                        "update_id": 2,
                        "channel_post": {
                            "message_id": 11,
                            "date": 1700000100,
                            "chat": {
                                "id": -1001234567890,
                                "type": "channel",
                                "title": "Canal Demo",
                                "username": "canal_demo",
                            },
                        },
                    },
                    {
                        "update_id": 3,
                        "message": {
                            "message_id": 12,
                            "date": 1700000200,
                            "chat": {
                                "id": 987654321,
                                "type": "private",
                                "first_name": "Ana",
                                "last_name": "Pérez",
                                "username": "ana_tg",
                            },
                        },
                    },
                ],
            },
        )

    result = fetch_telegram_chat_ids(
        TOKEN, transport=httpx.MockTransport(handler), timeout=5.0
    )

    assert result["bot_id"] == 123456789
    assert result["bot_username"] == "demo_check_bot"
    assert result["chat_ids"] == ["987654321", "-1001234567890"]
    assert len(result["chats"]) == 2
    private_chat = result["chats"][0]
    assert private_chat["chat_id"] == "987654321"
    assert private_chat["type"] == "private"
    assert private_chat["name"] == "Ana Pérez"
    assert private_chat["username"] == "ana_tg"
    assert private_chat["date"] == 1700000200
    channel_chat = result["chats"][1]
    assert channel_chat["name"] == "Canal Demo"
    assert channel_chat["type"] == "channel"

    report = format_report(result)
    assert "@demo_check_bot" in report
    assert "987654321" in report
    assert "-1001234567890" in report
    assert "private" in report
    assert "channel" in report
    assert "Ana Pérez" in report
    assert "Canal Demo" in report
    assert "UTC" in report
    assert TOKEN not in report


def test_empty_updates_result_shows_start_and_hola_instructions() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/getMe"):
            return _me_response()
        return httpx.Response(200, json={"ok": True, "result": []})

    result = fetch_telegram_chat_ids(
        TOKEN, transport=httpx.MockTransport(handler)
    )

    assert result["bot_username"] == "demo_check_bot"
    assert result["chat_ids"] == []
    assert result["chats"] == []

    report = format_report(result)
    assert "@demo_check_bot" in report
    assert "No se encontraron chats" in report
    assert "Start" in report
    assert "hola" in report
    assert TOKEN not in report


def test_401_error_does_not_leak_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "ok": False,
                "error_code": 401,
                "description": "Unauthorized",
            },
        )

    with pytest.raises(TelegramCheckError) as excinfo:
        fetch_telegram_chat_ids(TOKEN, transport=httpx.MockTransport(handler))

    message = f"{excinfo.value!s}\n{excinfo.value!r}"
    assert TOKEN not in message
    assert "bot123456789" not in message
    assert "401" in message
    assert "Unauthorized" in message


def test_transport_error_does_not_leak_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"fallo con {TOKEN}", request=request)

    with pytest.raises(TelegramCheckError) as excinfo:
        fetch_telegram_chat_ids(TOKEN, transport=httpx.MockTransport(handler))

    message = f"{excinfo.value!s}\n{excinfo.value!r}"
    assert TOKEN not in message
    assert "bot123456789" not in message
