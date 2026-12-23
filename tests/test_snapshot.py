"""Tests offline para `src/quant/snapshot.py` y el contrato `TickerSnapshot`."""

from __future__ import annotations

import json
from pathlib import Path

from src.quant.schemas import TickerSnapshot
from src.quant.snapshot import build_snapshot

FIXTURES = Path(__file__).parent / "fixtures" / "layer0"


def test_snapshot_equity_us_complete() -> None:
    bundle = json.loads((FIXTURES / "equity_us_complete.json").read_text(encoding="utf-8"))
    snap = build_snapshot(bundle)
    assert isinstance(snap, TickerSnapshot)
    assert snap.data_quality == "complete"
    assert snap.missing_fields == []
    assert snap.fundamentals is not None
    assert snap.ratios is not None
    assert snap.dcf is not None
    assert snap.etf_metrics is None
    assert snap.currencies.fx_mismatch is False

    dumped = snap.model_dump_json()
    assert "NaN" not in dumped


def test_snapshot_equity_intl_fx_mismatch_explicit() -> None:
    bundle = json.loads((FIXTURES / "equity_intl_fx_mismatch.json").read_text(encoding="utf-8"))
    snap = build_snapshot(bundle)
    assert snap.currencies.fx_mismatch is True
    assert snap.ratios is not None
    assert snap.ratios.pe_ttm is None
    assert snap.ratios.ev_to_ebitda is None
    assert snap.ratios.fcf_yield_pct is None
    assert snap.dcf is None
    assert any("fx_mismatch" in f for f in snap.missing_fields)
    assert snap.data_quality == "partial"


def test_snapshot_etf_excludes_corporate_missing_fields() -> None:
    bundle = json.loads((FIXTURES / "etf_sample.json").read_text(encoding="utf-8"))
    snap = build_snapshot(bundle)
    assert snap.metadata.asset_type == "etf"
    assert snap.fundamentals is None
    assert snap.ratios is None
    assert snap.dcf is None
    assert snap.etf_metrics is not None
    assert snap.etf_metrics.expense_ratio_pct == 0.07
    assert snap.missing_fields == []
    assert snap.data_quality == "complete"


def test_snapshot_etf_reports_all_missing_etf_fields_coherently() -> None:
    bundle = json.loads((FIXTURES / "etf_sample.json").read_text(encoding="utf-8"))
    bundle["etf_metrics"]["aum"] = None
    bundle["etf_metrics"]["category"] = None
    snap = build_snapshot(bundle)
    assert snap.data_quality == "partial"
    assert "etf_metrics.aum" in snap.missing_fields
    assert "etf_metrics.category" in snap.missing_fields


def test_snapshot_insufficient_when_all_failed() -> None:
    bundle = {
        "ticker": "DEAD",
        "asset_type": "equity_intl",
        "fetched_at_utc": "2026-12-23T17:00:00Z",
        "sources_used": [],
        "filing_period": None,
        "warnings": ["API caída"],
        "currencies": {
            "trading_currency": None,
            "reporting_currency": None,
            "fx_rate_used": None,
            "fx_mismatch": False,
        },
        "market": {},
        "fundamentals": {},
        "etf_metrics": None,
        "macro": {},
        "headlines": [],
    }
    snap = build_snapshot(bundle)
    assert snap.data_quality == "insufficient"
    assert snap.market.current_price is None
    assert snap.fundamentals is not None
    assert snap.fundamentals.revenue_ttm is None
    assert snap.dcf is None
