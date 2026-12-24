from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.memory.store import (
    EMPTY_HISTORY_CONTEXT,
    MemoryEntry,
    MemoryStore,
    sanitize_ticker_filename,
)


def _entry(
    ticker: str,
    recorded_at_utc: str,
    *,
    summary: str = "Resumen de tesis",
    dcf: float | None = 123.45,
    price: float | None = 100.0,
    **overrides: object,
) -> MemoryEntry:
    data: dict[str, object] = {
        "ticker": ticker,
        "recorded_at_utc": recorded_at_utc,
        "cadence": "quarterly",
        "action": "PROFUNDIZAR",
        "thesis_summary": summary,
        "key_bull_points": ["Crecimiento de ingresos"],
        "key_bear_points": ["Múltiplo exigente"],
        "dcf_intrinsic": dcf,
        "price_at_review": price,
        "data_quality": "alta",
        "missing_fields": ["st_inventory"],
        "llm_provider_used": "gemini",
        "llm_model_used": "test-gemini-model",
    }
    data.update(overrides)
    return MemoryEntry(**data)  # type: ignore[arg-type]


def test_append_persistence_preserves_none_and_chronological_order(
    tmp_path,
) -> None:
    store = MemoryStore(tmp_path / "memory")
    first = MemoryEntry(
        ticker="msft",
        recorded_at_utc="2026-01-02T03:04:05Z",
        cadence="quarterly",
        action="PROFUNDIZAR",
        thesis_summary="Tesis inicial",
        key_bull_points=["Nube creciendo"],
        key_bear_points=["Múltiplo alto"],
        dcf_intrinsic=None,
        price_at_review=412.5,
        data_quality=None,
        missing_fields=["dcf_intrinsic"],
        llm_provider_used=None,
        llm_model_used=None,
    )
    assert first.ticker == "MSFT"
    assert first.dcf_intrinsic is None
    assert first.price_at_review == 412.5
    dumped = first.model_dump()
    assert dumped["dcf_intrinsic"] is None
    assert dumped["data_quality"] is None

    json_path = store.append_entry(first)
    assert json_path == tmp_path / "memory" / "MSFT.json"
    assert json_path.is_file()
    md_path = tmp_path / "memory" / "MSFT.md"
    assert md_path.is_file()

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert isinstance(raw, list) and len(raw) == 1
    assert raw[0]["ticker"] == "MSFT"
    assert raw[0]["dcf_intrinsic"] is None
    assert raw[0]["price_at_review"] == 412.5
    assert raw[0]["data_quality"] is None
    assert raw[0]["llm_provider_used"] is None
    assert not list((tmp_path / "memory").glob("*.tmp"))
    assert not list((tmp_path / "memory").glob(".*.tmp"))

    second = MemoryEntry(
        ticker="MSFT",
        recorded_at_utc="2026-02-01T00:00:00Z",
        cadence="daily",
        action="VIGILAR",
        thesis_summary="Segunda evaluación",
        dcf_intrinsic=0.0,
        price_at_review=None,
    )
    store.append_entry(second)

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert [item["recorded_at_utc"] for item in raw] == [
        "2026-01-02T03:04:05Z",
        "2026-02-01T00:00:00Z",
    ]
    history = store.load_history("msft", limit=5)
    assert [item.thesis_summary for item in history] == [
        "Segunda evaluación",
        "Tesis inicial",
    ]
    assert history[0].dcf_intrinsic == 0.0
    assert history[0].price_at_review is None
    assert history[1].dcf_intrinsic is None
    assert history[1].price_at_review == 412.5

    markdown = md_path.read_text(encoding="utf-8")
    assert "# Historial de evaluaciones — MSFT" in markdown
    assert "Tesis inicial" in markdown
    assert "Segunda evaluación" in markdown
    assert "Nube creciendo" in markdown
    assert "Múltiplo alto" in markdown
    assert "**DCF intrínseco:** N/A" in markdown
    assert "**DCF intrínseco:** 0.0" in markdown
    assert "**Precio en revisión:** N/A" in markdown


def test_ticker_normalization_and_filename_sanitization(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    cases = [("itx.mc", "ITX_MC"), ("CSPX.L", "CSPX_L"), ("BRK.B", "BRK_B")]
    for ticker, expected in cases:
        assert sanitize_ticker_filename(ticker) == expected
        store.append_entry(
            _entry(ticker, "2026-03-01T00:00:00Z", summary=f"Tesis {ticker}")
        )
        assert (tmp_path / f"{expected}.json").is_file()
        assert (tmp_path / f"{expected}.md").is_file()

    history = store.load_history("itx.mc")
    assert len(history) == 1
    assert history[0].ticker == "ITX.MC"


def test_none_is_never_converted_to_zero_and_non_finite_is_rejected() -> None:
    entry = MemoryEntry(
        ticker="abc",
        cadence="daily",
        action="REVISAR_TESIS",
        thesis_summary="Sin valoración",
        dcf_intrinsic=None,
        price_at_review=None,
        data_quality=None,
        llm_provider_used=None,
        llm_model_used=None,
    )
    assert entry.dcf_intrinsic is None
    assert entry.price_at_review is None
    assert entry.data_quality is None
    assert entry.llm_provider_used is None
    assert entry.llm_model_used is None
    assert entry.recorded_at_utc.endswith("Z")
    with pytest.raises(ValidationError):
        MemoryEntry(
            ticker="abc",
            cadence="daily",
            action="RUIDO",
            thesis_summary="x",
            dcf_intrinsic=float("nan"),
        )
    with pytest.raises(ValidationError):
        MemoryEntry(
            ticker="abc",
            cadence="daily",
            action="RUIDO",
            thesis_summary="x",
            price_at_review=float("inf"),
        )
    with pytest.raises(ValidationError):
        MemoryEntry(ticker="   ", cadence="daily", action="RUIDO", thesis_summary="x")


def test_render_history_context_empty_vs_populated_and_limit(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    assert store.render_history_context("UNKNOWN") == EMPTY_HISTORY_CONTEXT
    assert (
        store.render_history_context("UNKNOWN")
        == "Sin evaluaciones previas registradas."
    )
    assert store.load_history("UNKNOWN") == []

    store.append_entry(
        _entry(
            "msft",
            "2026-01-01T00:00:00Z",
            summary="Evaluación 1",
            dcf=None,
            price=None,
            data_quality=None,
            llm_provider_used=None,
            llm_model_used=None,
        )
    )
    store.append_entry(
        _entry("msft", "2026-01-02T00:00:00Z", summary="Evaluación 2")
    )
    store.append_entry(
        _entry("msft", "2026-01-03T00:00:00Z", summary="Evaluación 3")
    )
    store.append_entry(
        _entry("msft", "2026-01-04T00:00:00Z", summary="Evaluación 4")
    )

    context = store.render_history_context("msft", limit=3)
    assert "Sin evaluaciones previas" not in context
    assert "Evaluación 4" in context
    assert "Evaluación 3" in context
    assert "Evaluación 2" in context
    assert "Evaluación 1" not in context
    assert (
        context.index("2026-01-04")
        < context.index("2026-01-03")
        < context.index("2026-01-02")
    )

    history = store.load_history("MSFT", limit=2)
    assert len(history) == 2
    assert [item.recorded_at_utc for item in history] == [
        "2026-01-04T00:00:00Z",
        "2026-01-03T00:00:00Z",
    ]
    assert store.load_history("MSFT", limit=0) == []

    # La entrada más antigua tiene None en DCF/precio/calidad/LLM: se renderiza N/A.
    full_context = store.render_history_context("MSFT", limit=10)
    assert "DCF intrínseco: N/A" in full_context
    assert "Precio en revisión: N/A" in full_context
    assert "Calidad de datos: N/A" in full_context
    assert "LLM: N/A (N/A)" in full_context
