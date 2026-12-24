"""Tests offline de los parches de Capa 0 del Ticket #3B."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd

from src.data.market_client import MarketClient
from src.quant.snapshot import build_snapshot

FIXTURES = Path(__file__).parent / "fixtures" / "layer0"


def test_equity_intl_extracts_operating_income_fy_from_financials_with_period() -> None:
    class _FakeItxTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.balance_sheet = pd.DataFrame(
                {
                    pd.Timestamp("2026-01-31"): [6100.0, 800.0, 1200.0, 2500.0],
                },
                index=[
                    "Cash And Cash Equivalents",
                    "Other Short Term Investments",
                    "Current Debt",
                    "Total Debt",
                ],
            )
            self.cashflow = pd.DataFrame(
                {
                    pd.Timestamp("2025-12-31"): [9000.0, -2500.0, 6500.0],
                },
                index=[
                    "Operating Cash Flow",
                    "Capital Expenditure",
                    "Free Cash Flow",
                ],
            )
            self.quarterly_cashflow = pd.DataFrame()
            self.financials = pd.DataFrame(
                {
                    pd.Timestamp("2026-01-31"): [4200.0, 1850.0],
                    pd.Timestamp("2025-01-31"): [3900.0, 1600.0],
                },
                index=["Total Revenue", "Operating Income"],
            )

        def get_info(self) -> dict:
            return {
                "currency": "EUR",
                "financialCurrency": "EUR",
                "currentPrice": 55.0,
                "totalRevenue": 42000.0,
                "netIncomeToCommon": 6000.0,
                "sharesOutstanding": 3100.0,
                "beta": 1.0,
                # Sin operatingMargins ni operatingIncome: debe leer financials.
            }

        def history(self, period: str = "1y", auto_adjust: bool = False):
            return pd.DataFrame({"Close": [50.0 + i * 0.1 for i in range(25)]})

        def get_news(self) -> list:
            return []

    client = MarketClient(ticker_factory=_FakeItxTicker)
    result = client.fetch_market_data("ITX.MC", "equity_intl")

    assert result["ok"] is True
    assert result["financials_basis"] == "fy"
    # period_end real del estado de resultados anual (Ticker.financials).
    assert result["financials_period_end"] == "2026-01-31"
    assert result["reconciliation"]["fin_period_end"] == "2026-01-31"

    fundamentals = result["fundamentals"]
    assert fundamentals["operating_income_fy_latest"] == 1850.0
    assert fundamentals["operating_income_ttm"] is None  # no se etiqueta FY como TTM
    tag = fundamentals["xbrl_tags_used"]["operating_income_fy_latest"]
    assert "Operating Income" in tag
    assert "2026-01-31" in tag

    bundle = {
        "ticker": "ITX.MC",
        "asset_type": "equity_intl",
        "fetched_at_utc": "2026-12-23T17:00:00Z",
        "sources_used": ["yfinance"],
        "filing_period": None,
        "warnings": result["warnings"],
        "reconciliation_warnings": [],
        "financials_period_end": result["financials_period_end"],
        "financials_basis": result["financials_basis"],
        "currencies": {
            "trading_currency": result["trading_currency"],
            "reporting_currency": result["reporting_currency"],
            "fx_rate_used": None,
            "fx_mismatch": False,
        },
        "market": result["market"],
        "fundamentals": fundamentals,
        "etf_metrics": None,
        "macro": {
            "risk_free_rate_10y": 4.0,
            "risk_free_rate_as_of": "2026-12-22",
            "source": "fred_dgs10",
        },
        "headlines": [],
    }
    snapshot = build_snapshot(bundle)
    assert snapshot.fundamentals is not None
    assert snapshot.fundamentals.operating_income_fy_latest == 1850.0
    assert snapshot.fundamentals.operating_income_ttm is None
    assert snapshot.metadata.financials_period_end == "2026-01-31"
    assert "fundamentals.operating_income_fy_latest" not in snapshot.missing_fields


def test_data_quality_is_partial_when_essential_field_missing() -> None:
    bundle = json.loads(
        (FIXTURES / "equity_us_complete.json").read_text(encoding="utf-8")
    )
    bundle["fundamentals"].pop("operating_income_ttm", None)

    snapshot = build_snapshot(bundle)
    assert snapshot.missing_fields
    assert "fundamentals.operating_income_ttm" in snapshot.missing_fields
    assert "ratios.operating_margin_pct" in snapshot.missing_fields
    # Antes un snapshot con <=2 campos faltantes podía etiquetarse complete;
    # la regla estricta exige partial si falta cualquier campo esencial.
    assert snapshot.data_quality == "partial"


def test_dcf_warns_currency_mismatch_non_usd_and_allows_override() -> None:
    bundle_us = json.loads(
        (FIXTURES / "equity_us_complete.json").read_text(encoding="utf-8")
    )
    snap_us = build_snapshot(bundle_us)
    assert snap_us.dcf is not None
    assert snap_us.dcf.assumptions is not None
    assert snap_us.dcf.assumptions.risk_free_rate == 4.0
    assert not any(
        "risk_free_rate_currency_mismatch" in warning
        for warning in snap_us.dcf.warnings
    )

    bundle_eur = copy.deepcopy(bundle_us)
    bundle_eur["currencies"] = {
        "trading_currency": "EUR",
        "reporting_currency": "EUR",
        "fx_rate_used": None,
        "fx_mismatch": False,
    }
    snap_eur = build_snapshot(bundle_eur)
    assert snap_eur.dcf is not None
    assert snap_eur.dcf.assumptions is not None
    assert snap_eur.dcf.assumptions.risk_free_rate == 4.0
    assert any(
        "risk_free_rate_currency_mismatch" in warning
        for warning in snap_eur.dcf.warnings
    )

    snap_override = build_snapshot(
        bundle_eur,
        risk_free_rate_by_currency={"EUR": 2.5},
    )
    assert snap_override.dcf is not None
    assert snap_override.dcf.assumptions is not None
    assert snap_override.dcf.assumptions.risk_free_rate == 2.5
    assert not any(
        "risk_free_rate_currency_mismatch" in warning
        for warning in snap_override.dcf.warnings
    )
    assert (
        snap_override.dcf.intrinsic_value_per_share
        != snap_eur.dcf.intrinsic_value_per_share
    )

    snap_scalar_override = build_snapshot(
        bundle_eur,
        dcf_params={"risk_free_rate_override_pct": 3.0},
    )
    assert snap_scalar_override.dcf is not None
    assert snap_scalar_override.dcf.assumptions is not None
    assert snap_scalar_override.dcf.assumptions.risk_free_rate == 3.0
    assert not any(
        "risk_free_rate_currency_mismatch" in warning
        for warning in snap_scalar_override.dcf.warnings
    )
