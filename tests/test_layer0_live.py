"""Test de integración LIVE opcional para Capa 0 (`MSFT`, `ITX.MC`, `CSPX.L`).

Desactivado por defecto para no romper CI ni consumir red:
    $env:RUN_LIVE_TESTS="1"
    $env:SEC_USER_AGENT="TestUser test@example.com"
    pytest tests/test_layer0_live.py -s
"""

from __future__ import annotations

import json
import os

import pytest

from src.data.router import fetch_ticker_bundle
from src.quant.snapshot import build_snapshot


@pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="Live test disabled")
def test_layer0_live_msft_itx_cspx() -> None:
    sec_ua = os.getenv("SEC_USER_AGENT", "TestUser test@example.com")
    cases = [
        ("MSFT", "equity_us"),
        ("ITX.MC", "equity_intl"),
        ("CSPX.L", "etf"),
    ]
    for ticker, asset_type in cases:
        bundle = fetch_ticker_bundle(ticker, asset_type, sec_user_agent=sec_ua)
        snap = build_snapshot(bundle)
        assert snap.metadata.ticker == ticker
        assert snap.metadata.asset_type == asset_type
        assert snap.market.current_price is not None

        if asset_type == "equity_intl":
            assert "edgar" not in snap.metadata.sources_used
            assert any("SEC EDGAR omitido" in w for w in snap.metadata.warnings)
        elif asset_type == "etf":
            assert snap.fundamentals is None
            assert snap.ratios is None
            assert snap.dcf is None

        summary = {
            "ticker": snap.metadata.ticker,
            "asset_type": snap.metadata.asset_type,
            "sources_used": snap.metadata.sources_used,
            "latest_filing_form": snap.metadata.latest_filing_form,
            "latest_filing_date": snap.metadata.latest_filing_date,
            "latest_filing_report_date": snap.metadata.latest_filing_report_date,
            "financials_period_end": snap.metadata.financials_period_end,
            "financials_basis": snap.metadata.financials_basis,
            "data_quality": snap.data_quality,
            "trading_currency": snap.currencies.trading_currency,
            "reporting_currency": snap.currencies.reporting_currency,
            "fx_mismatch": snap.currencies.fx_mismatch,
            "current_price": snap.market.current_price,
            "risk_free_rate_10y": snap.macro.risk_free_rate_10y,
            "missing_fields": snap.missing_fields,
            "warnings": snap.metadata.warnings,
            "reconciliation_warnings": snap.metadata.reconciliation_warnings,
            "yf_reconciliation": bundle.get("reconciliation"),
            "fundamentals": snap.fundamentals.model_dump() if snap.fundamentals else None,
            "ratios": snap.ratios.model_dump() if snap.ratios else None,
            "etf_metrics": snap.etf_metrics.model_dump() if snap.etf_metrics else None,
            "dcf": snap.dcf.model_dump() if snap.dcf else None,
        }
        print(f"\nLIVE_SUMMARY::{json.dumps(summary, ensure_ascii=False)}")
