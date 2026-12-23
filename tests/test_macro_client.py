"""Tests offline para `src/data/macro_client.py`."""

from __future__ import annotations

from pathlib import Path

import httpx

from src.data.cache import JsonDiskCache
from src.data.macro_client import MacroClient, _parse_dgs10_csv, _parse_rss_xml

FIXTURES = Path(__file__).parent / "fixtures" / "layer0"


def test_parse_dgs10_csv_skips_missing_dots() -> None:
    csv_text = (FIXTURES / "fred_dgs10_sample.csv").read_text(encoding="utf-8")
    rate, as_of = _parse_dgs10_csv(csv_text)
    assert rate == 4.25
    assert as_of == "2026-12-22"


def test_macro_client_caches_dgs10(tmp_path: Path) -> None:
    calls = [0]
    csv_text = (FIXTURES / "fred_dgs10_sample.csv").read_text(encoding="utf-8")

    def fake_get(url: str, timeout: float) -> httpx.Response:
        calls[0] += 1
        return httpx.Response(200, text=csv_text, request=httpx.Request("GET", url))

    cache = JsonDiskCache(tmp_path, default_ttl_seconds=3600)
    client = MacroClient(cache=cache, http_get=fake_get)

    res1 = client.fetch_us_10y_yield()
    res2 = client.fetch_us_10y_yield()
    assert res1["risk_free_rate_10y"] == 4.25
    assert res2["risk_free_rate_as_of"] == "2026-12-22"
    assert calls[0] == 1


def test_macro_client_failure_returns_none_never_crashes() -> None:
    def failing_get(url: str, timeout: float) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout")

    client = MacroClient(http_get=failing_get)
    res = client.fetch_us_10y_yield()
    assert res["risk_free_rate_10y"] is None
    assert res["warning"] is not None

    def http_500_get(url: str, timeout: float) -> httpx.Response:
        return httpx.Response(500, text="error", request=httpx.Request("GET", url))

    client_500 = MacroClient(http_get=http_500_get)
    res_500 = client_500.fetch_us_10y_yield()
    assert res_500["risk_free_rate_10y"] is None
    assert "500" in str(res_500["warning"])


def test_parse_rss_xml_and_fallback_on_error() -> None:
    xml_text = (FIXTURES / "rss_sample.xml").read_text(encoding="utf-8")
    items = _parse_rss_xml(xml_text, source_name="test_rss", limit=5)
    assert len(items) == 2
    assert items[0]["title"] == "Fed holds rates steady"
    assert items[0]["source"] == "test_rss"

    def bad_get(url: str, timeout: float) -> httpx.Response:
        return httpx.Response(200, text="<broken><xml", request=httpx.Request("GET", url))

    client = MacroClient(http_get=bad_get)
    assert client.fetch_rss_headlines("https://example.com/rss") == []
