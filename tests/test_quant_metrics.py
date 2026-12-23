"""Tests offline para `src/quant/metrics.py`."""

from __future__ import annotations

from src.quant.metrics import (
    compute_dcf,
    compute_free_cash_flow,
    compute_net_debt,
    compute_pct_growth,
    compute_pct_margin,
    compute_ratios,
    enrich_fundamentals,
    safe_div,
)
from src.quant.schemas import CurrenciesInfo, FundamentalsData, MarketData


def test_safe_div_and_null_rules_no_zero_imputation() -> None:
    assert safe_div(10.0, 0.0) is None
    assert safe_div(None, 5.0) is None
    assert safe_div(10.0, None) is None
    assert safe_div(float("nan"), 2.0) is None

    assert compute_pct_margin(50.0, 0.0) is None
    assert compute_pct_margin(None, 100.0) is None
    assert compute_pct_growth(120.0, -10.0) is None
    assert compute_pct_growth(120.0, 0.0) is None

    assert compute_free_cash_flow(100.0, None) is None
    assert compute_free_cash_flow(None, 20.0) is None
    assert compute_free_cash_flow(100.0, -25.0) == 75.0
    assert compute_net_debt(100.0, None) is None
    assert compute_net_debt(None, 30.0) is None
    assert compute_net_debt(100.0, 150.0) == -50.0


def test_compute_ratios_and_transparent_dcf_fy_basis() -> None:
    currencies = CurrenciesInfo(trading_currency="USD", reporting_currency="USD", fx_mismatch=False)
    market = MarketData(
        current_price=100.0,
        market_cap=1_000.0,
        shares_outstanding=10.0,
        beta=1.0,
        eps_forward=8.0,
        earnings_growth_estimate_pct=10.0,
    )
    fund = enrich_fundamentals(
        FundamentalsData(
            revenue_fy_latest=500.0,
            revenue_prev_fy=400.0,
            gross_profit_fy_latest=300.0,
            operating_income_fy_latest=150.0,
            ebitda_fy_latest=200.0,
            net_income_fy_latest=100.0,
            net_income_prev_fy=80.0,
            operating_cash_flow_fy_latest=140.0,
            capex_fy_latest=40.0,
            cash_and_equivalents=30.0,
            short_term_investments=20.0,
            total_debt=200.0,
            total_equity=400.0,
            shares_diluted=10.0,
            eps_fy_latest=10.0,
        )
    )

    ratios, reasons = compute_ratios(market, fund, currencies, financials_basis="fy")
    assert reasons == []
    assert ratios.basis_used == "fy"
    assert fund.free_cash_flow_ttm is None  # estrictamente None en FY
    assert fund.free_cash_flow_fy_latest == 100.0
    assert fund.cash_and_st_investments == 50.0
    assert fund.net_debt == 150.0
    assert ratios.gross_margin_pct == 60.0
    assert ratios.operating_margin_pct == 30.0
    assert ratios.net_margin_pct == 20.0
    assert ratios.fcf_margin_pct == 20.0
    assert ratios.roe_pct == 25.0
    assert ratios.revenue_growth_yoy_pct == 25.0
    assert ratios.net_income_growth_yoy_pct == 25.0
    assert ratios.net_debt_to_ebitda == 0.75
    assert ratios.enterprise_value == 1_150.0
    assert ratios.pe_ttm == 10.0
    assert ratios.pe_forward == 12.5
    assert ratios.peg_ratio == 1.0
    assert ratios.ev_to_ebitda == 5.75
    assert ratios.fcf_yield_pct == 10.0

    dcf, dcf_reasons = compute_dcf(
        market,
        fund,
        currencies,
        risk_free_rate_10y_pct=4.0,
        financials_basis="fy",
        financials_period_end="2026-06-30",
        fcf_growth_rate_pct=8.0,
        terminal_growth_rate_pct=2.5,
        equity_risk_premium_pct=5.0,
        projection_years=5,
    )
    assert dcf_reasons == []
    assert dcf is not None
    assert dcf.currency == "USD"
    assert dcf.warnings == []
    a = dcf.assumptions
    assert a is not None
    assert a.fcf_base == 100.0
    assert a.base_period == "FY 2026-06-30"
    assert a.net_debt_used == 150.0
    assert a.cash_used == 50.0
    assert a.debt_used == 200.0
    assert a.shares_diluted == 10.0
    assert a.risk_free_rate == 4.0
    assert a.erp == 5.0
    assert a.beta == 1.0
    assert a.wacc == 9.0
    assert a.growth_rate_stage1 == 8.0
    assert a.terminal_growth == 2.5
    assert a.current_price == 100.0
    assert a.upside_pct is not None


def test_dcf_emits_warnings_for_missing_st_inv_and_high_capex() -> None:
    currencies = CurrenciesInfo(trading_currency="USD", reporting_currency="USD", fx_mismatch=False)
    market = MarketData(current_price=100.0, beta=1.0)
    fund = enrich_fundamentals(
        FundamentalsData(
            operating_cash_flow_fy_latest=100.0,
            capex_fy_latest=65.0,  # 65% > 50%
            cash_and_equivalents=50.0,
            short_term_investments=None,
            total_debt=40.0,
            shares_diluted=10.0,
        )
    )
    dcf, reasons = compute_dcf(
        market,
        fund,
        currencies,
        risk_free_rate_10y_pct=4.0,
        financials_basis="fy",
        financials_period_end="2026-06-30",
    )
    assert reasons == []
    assert dcf is not None
    assert any("short_term_investments" in w for w in dcf.warnings)
    assert any("capex atípico" in w for w in dcf.warnings)


def test_fx_mismatch_without_fx_blocks_cross_currency_metrics() -> None:
    currencies = CurrenciesInfo(
        trading_currency="EUR",
        reporting_currency="USD",
        fx_rate_used=None,
        fx_mismatch=True,
    )
    market = MarketData(current_price=50.0, market_cap=500.0, beta=1.0, eps_forward=5.0)
    fund = enrich_fundamentals(
        FundamentalsData(
            revenue_ttm=400.0,
            net_income_ttm=80.0,
            ebitda_ttm=120.0,
            operating_cash_flow_ttm=90.0,
            capex_ttm=20.0,
            total_debt=100.0,
            cash_and_equivalents=40.0,
            shares_diluted=10.0,
            eps_ttm=8.0,
        )
    )

    ratios, reasons = compute_ratios(market, fund, currencies)
    assert ratios.net_margin_pct == 20.0
    assert ratios.fcf_margin_pct == 17.5
    assert ratios.net_debt_to_ebitda == 0.5
    assert ratios.enterprise_value is None
    assert ratios.pe_ttm is None
    assert ratios.ev_to_ebitda is None
    assert ratios.fcf_yield_pct is None
    assert len(reasons) == 4
    assert all("fx_mismatch" in r for r in reasons)

    dcf, dcf_reasons = compute_dcf(market, fund, currencies, risk_free_rate_10y_pct=4.0)
    assert dcf is None
    assert any("fx_mismatch" in r for r in dcf_reasons)


def test_fx_mismatch_with_explicit_fx_rate_succeeds() -> None:
    currencies = CurrenciesInfo(
        trading_currency="EUR",
        reporting_currency="USD",
        fx_rate_used=0.9,
        fx_mismatch=True,
    )
    market = MarketData(current_price=50.0, market_cap=500.0, beta=1.0)
    fund = enrich_fundamentals(
        FundamentalsData(
            revenue_ttm=400.0,
            net_income_ttm=100.0,
            ebitda_ttm=100.0,
            operating_cash_flow_ttm=100.0,
            capex_ttm=0.0,
            total_debt=100.0,
            cash_and_equivalents=0.0,
            shares_diluted=10.0,
            eps_ttm=10.0,
        )
    )
    ratios, reasons = compute_ratios(market, fund, currencies)
    assert reasons == []
    assert ratios.enterprise_value == 590.0
    assert ratios.fcf_yield_pct == 18.0


def test_dcf_rejects_invalid_discount_rate() -> None:
    currencies = CurrenciesInfo(trading_currency="USD", reporting_currency="USD", fx_mismatch=False)
    market = MarketData(current_price=50.0, beta=0.1)
    fund = enrich_fundamentals(
        FundamentalsData(
            operating_cash_flow_ttm=100.0,
            capex_ttm=20.0,
            total_debt=50.0,
            cash_and_equivalents=10.0,
            shares_diluted=10.0,
        )
    )
    dcf, reasons = compute_dcf(
        market,
        fund,
        currencies,
        risk_free_rate_10y_pct=1.0,
        equity_risk_premium_pct=5.0,
        terminal_growth_rate_pct=3.0,
    )
    assert dcf is None
    assert any("discount_rate" in r for r in reasons)
