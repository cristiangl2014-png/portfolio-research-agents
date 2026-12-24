"""Motor cuantitativo determinista puro (Capa 0).

Reglas estrictas:
- Prohibido `or 0`, `.fillna(0)` o imputar valores ausentes.
- Todo cálculo que mezcle `trading_currency` y `reporting_currency` exige
  `fx_rate_used` explícito; si no existe FX, el ratio/DCF queda en `None`
  y se documenta el motivo en `missing_fields`.
- Prohibido etiquetar datos anuales (FY) como TTM.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from src.quant.schemas import (
    CurrenciesInfo,
    DCFAssumptions,
    DCFResult,
    FinancialsBasis,
    FundamentalsData,
    MarketData,
    RatiosData,
)


def _is_finite(val: float | None) -> bool:
    return (
        val is not None
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def safe_div(numerator: float | None, denominator: float | None) -> float | None:
    """Divide dos números finitos; devuelve `None` si falta alguno o el denominador es 0."""
    if not _is_finite(numerator) or not _is_finite(denominator) or denominator == 0:
        return None
    result = float(numerator) / float(denominator)
    return result if math.isfinite(result) else None


def compute_pct_margin(part: float | None, total: float | None) -> float | None:
    """Calcula margen porcentual `(part / total) * 100` (solo si `total > 0`)."""
    if not _is_finite(part) or not _is_finite(total) or total <= 0:
        return None
    return round((float(part) / float(total)) * 100.0, 4)


def compute_pct_growth(current: float | None, previous: float | None) -> float | None:
    """Calcula crecimiento porcentual YoY (solo si `previous > 0`)."""
    if not _is_finite(current) or not _is_finite(previous) or previous <= 0:
        return None
    return round(((float(current) / float(previous)) - 1.0) * 100.0, 4)


def compute_free_cash_flow(
    operating_cash_flow: float | None,
    capex: float | None,
) -> float | None:
    """Calcula FCF = OCF - |CapEx| solo cuando ambos componentes existen."""
    if not _is_finite(operating_cash_flow) or not _is_finite(capex):
        return None
    return float(operating_cash_flow) - abs(float(capex))


def compute_net_debt(
    total_debt: float | None,
    cash_available: float | None,
) -> float | None:
    """Calcula deuda neta = deuda total - caja disponible (solo si ambos existen)."""
    if not _is_finite(total_debt) or not _is_finite(cash_available):
        return None
    return float(total_debt) - float(cash_available)


def _reporting_to_trading_factor(currencies: CurrenciesInfo) -> tuple[float | None, str | None]:
    """Devuelve factor multiplicativo `reporting_currency -> trading_currency`."""
    t_ccy = currencies.trading_currency.upper() if currencies.trading_currency else None
    r_ccy = currencies.reporting_currency.upper() if currencies.reporting_currency else None

    if currencies.fx_mismatch or (t_ccy and r_ccy and t_ccy != r_ccy):
        if _is_finite(currencies.fx_rate_used) and float(currencies.fx_rate_used) > 0:
            return float(currencies.fx_rate_used), None
        return None, f"fx_mismatch ({r_ccy or '?'} != {t_ccy or '?'}) sin tipo de cambio"

    if not t_ccy or not r_ccy:
        return None, "divisa de cotización o reporte desconocida"

    return 1.0, None


def enrich_fundamentals(fundamentals: FundamentalsData) -> FundamentalsData:
    """Completa derivados intra-moneda respetando estrictamente FY vs TTM."""
    fcf_ttm = fundamentals.free_cash_flow_ttm
    if fcf_ttm is None:
        fcf_ttm = compute_free_cash_flow(
            fundamentals.operating_cash_flow_ttm,
            fundamentals.capex_ttm,
        )

    fcf_fy = fundamentals.free_cash_flow_fy_latest
    if fcf_fy is None:
        fcf_fy = compute_free_cash_flow(
            fundamentals.operating_cash_flow_fy_latest,
            fundamentals.capex_fy_latest,
        )

    cash_and_st = fundamentals.cash_and_st_investments
    if cash_and_st is None and _is_finite(fundamentals.cash_and_equivalents) and _is_finite(fundamentals.short_term_investments):
        cash_and_st = float(fundamentals.cash_and_equivalents) + float(fundamentals.short_term_investments)

    # Preferir `cash_and_st_investments`; solo usar `cash_and_equivalents` si ST investments no existe.
    cash_for_nd = cash_and_st if _is_finite(cash_and_st) else fundamentals.cash_and_equivalents
    net_debt = fundamentals.net_debt
    if net_debt is None:
        net_debt = compute_net_debt(fundamentals.total_debt, cash_for_nd)

    return fundamentals.model_copy(
        update={
            "free_cash_flow_ttm": fcf_ttm,
            "free_cash_flow_fy_latest": fcf_fy,
            "cash_and_st_investments": cash_and_st,
            "net_debt": net_debt,
        }
    )


def _select_flow(
    fundamentals: FundamentalsData,
    ttm_field: str,
    fy_field: str,
    preferred_basis: FinancialsBasis | None,
) -> float | None:
    ttm_val = getattr(fundamentals, ttm_field)
    fy_val = getattr(fundamentals, fy_field)
    if preferred_basis == "fy":
        return fy_val if fy_val is not None else ttm_val
    return ttm_val if ttm_val is not None else fy_val


def compute_ratios(
    market: MarketData,
    fundamentals: FundamentalsData,
    currencies: CurrenciesInfo,
    *,
    financials_basis: FinancialsBasis | None = None,
) -> tuple[RatiosData, list[str]]:
    """Calcula ratios intra-moneda y múltiplos cruzados con protección estricta de divisa."""
    missing_reasons: list[str] = []

    basis_used: FinancialsBasis | None = financials_basis
    if basis_used is None:
        if fundamentals.revenue_ttm is not None or fundamentals.free_cash_flow_ttm is not None:
            basis_used = "ttm"
        elif fundamentals.revenue_fy_latest is not None or fundamentals.free_cash_flow_fy_latest is not None:
            basis_used = "fy"

    revenue = _select_flow(fundamentals, "revenue_ttm", "revenue_fy_latest", basis_used)
    gross_profit = _select_flow(fundamentals, "gross_profit_ttm", "gross_profit_fy_latest", basis_used)
    operating_income = _select_flow(fundamentals, "operating_income_ttm", "operating_income_fy_latest", basis_used)
    ebitda = _select_flow(fundamentals, "ebitda_ttm", "ebitda_fy_latest", basis_used)
    net_income = _select_flow(fundamentals, "net_income_ttm", "net_income_fy_latest", basis_used)
    fcf = _select_flow(fundamentals, "free_cash_flow_ttm", "free_cash_flow_fy_latest", basis_used)
    eps = _select_flow(fundamentals, "eps_ttm", "eps_fy_latest", basis_used)

    gross_margin = compute_pct_margin(gross_profit, revenue)
    operating_margin = compute_pct_margin(operating_income, revenue)
    net_margin = compute_pct_margin(net_income, revenue)
    fcf_margin = compute_pct_margin(fcf, revenue)
    roe = compute_pct_margin(net_income, fundamentals.total_equity)
    rev_growth = compute_pct_growth(fundamentals.revenue_fy_latest, fundamentals.revenue_prev_fy)
    ni_growth = compute_pct_growth(fundamentals.net_income_fy_latest, fundamentals.net_income_prev_fy)

    net_debt_to_ebitda: float | None = None
    if _is_finite(fundamentals.net_debt) and _is_finite(ebitda) and float(ebitda) > 0:
        raw_nd_ebitda = safe_div(fundamentals.net_debt, ebitda)
        net_debt_to_ebitda = round(raw_nd_ebitda, 4) if raw_nd_ebitda is not None else None

    pe_forward: float | None = None
    if _is_finite(market.current_price) and _is_finite(market.eps_forward) and float(market.eps_forward) > 0:
        raw_pef = safe_div(market.current_price, market.eps_forward)
        pe_forward = round(raw_pef, 4) if raw_pef is not None else None

    fx_factor, fx_reason = _reporting_to_trading_factor(currencies)
    enterprise_value: float | None = None
    pe_ttm: float | None = None
    ev_to_ebitda: float | None = None
    fcf_yield_pct: float | None = None

    if fx_factor is None:
        reason = fx_reason or "divisas no conciliadas"
        missing_reasons.extend(
            [
                f"ratios.enterprise_value ({reason})",
                f"ratios.pe_ttm ({reason})",
                f"ratios.ev_to_ebitda ({reason})",
                f"ratios.fcf_yield_pct ({reason})",
            ]
        )
    else:
        if _is_finite(fundamentals.net_debt) and _is_finite(market.market_cap):
            enterprise_value = float(market.market_cap) + (float(fundamentals.net_debt) * fx_factor)

        if _is_finite(market.current_price) and _is_finite(eps) and float(eps) > 0:
            raw_pe = safe_div(market.current_price, float(eps) * fx_factor)
            pe_ttm = round(raw_pe, 4) if raw_pe is not None else None
        elif _is_finite(market.market_cap) and _is_finite(net_income) and float(net_income) > 0:
            raw_pe = safe_div(market.market_cap, float(net_income) * fx_factor)
            pe_ttm = round(raw_pe, 4) if raw_pe is not None else None

        if _is_finite(enterprise_value) and _is_finite(ebitda) and float(ebitda) > 0:
            raw_ev_ebitda = safe_div(enterprise_value, float(ebitda) * fx_factor)
            ev_to_ebitda = round(raw_ev_ebitda, 4) if raw_ev_ebitda is not None else None

        if _is_finite(fcf) and _is_finite(market.market_cap) and float(market.market_cap) > 0:
            raw_fcf_y = safe_div(float(fcf) * fx_factor, market.market_cap)
            fcf_yield_pct = round(raw_fcf_y * 100.0, 4) if raw_fcf_y is not None else None

    peg_ratio: float | None = None
    if (
        _is_finite(pe_ttm)
        and _is_finite(market.earnings_growth_estimate_pct)
        and float(market.earnings_growth_estimate_pct) > 0
    ):
        raw_peg = safe_div(pe_ttm, market.earnings_growth_estimate_pct)
        peg_ratio = round(raw_peg, 4) if raw_peg is not None else None

    ratios = RatiosData(
        gross_margin_pct=gross_margin,
        operating_margin_pct=operating_margin,
        net_margin_pct=net_margin,
        fcf_margin_pct=fcf_margin,
        roe_pct=roe,
        revenue_growth_yoy_pct=rev_growth,
        net_income_growth_yoy_pct=ni_growth,
        net_debt_to_ebitda=net_debt_to_ebitda,
        enterprise_value=enterprise_value,
        pe_ttm=pe_ttm,
        pe_forward=pe_forward,
        peg_ratio=peg_ratio,
        ev_to_ebitda=ev_to_ebitda,
        fcf_yield_pct=fcf_yield_pct,
        basis_used=basis_used,
    )
    return ratios, missing_reasons


def _resolve_risk_free_rate(
    *,
    reporting_currency: str | None,
    base_rate: float | None,
    override_pct: float | None,
    overrides_by_currency: Mapping[str, float] | None,
) -> tuple[float | None, bool]:
    """Resuelve la tasa libre de riesgo y si se usó un override explícito."""

    normalized_ccy = reporting_currency.strip().upper() if reporting_currency else None
    if overrides_by_currency and normalized_ccy:
        for key, value in overrides_by_currency.items():
            if str(key).strip().upper() == normalized_ccy and _is_finite(value):
                return float(value), True
    if _is_finite(override_pct):
        return float(override_pct), True
    return base_rate, False


def _is_us_dgs10_source(source: str | None) -> bool:
    """True si la tasa parece provenir del bono estadounidense DGS10."""

    if source is None or not str(source).strip():
        return True
    normalized = str(source).strip().lower()
    return "dgs10" in normalized or "fred" in normalized or "us" in normalized


def compute_dcf(
    market: MarketData,
    fundamentals: FundamentalsData,
    currencies: CurrenciesInfo,
    *,
    risk_free_rate_10y_pct: float | None,
    financials_basis: FinancialsBasis | None = None,
    financials_period_end: str | None = None,
    fcf_growth_rate_pct: float = 8.0,
    terminal_growth_rate_pct: float = 2.5,
    equity_risk_premium_pct: float = 5.0,
    projection_years: int = 5,
    beta_override: float | None = None,
    risk_free_rate_override_pct: float | None = None,
    risk_free_rate_by_currency: Mapping[str, float] | None = None,
    risk_free_rate_source: str | None = None,
) -> tuple[DCFResult | None, list[str]]:
    """Calcula un DCF simple por acción con transparencia total de supuestos y avisos.

    Si la divisa de reporte no es USD y la tasa libre de riesgo proviene de
    DGS10 (EE. UU.) sin override, se añade el aviso explícito
    ``risk_free_rate_currency_mismatch`` en ``dcf.warnings``. El override
    puede pasarse por divisa con ``risk_free_rate_by_currency`` (p. ej.
    ``{"EUR": 2.8}``) o de forma escalar con ``risk_free_rate_override_pct``.
    """
    reasons: list[str] = []
    dcf_warnings: list[str] = []
    reporting_currency = currencies.reporting_currency
    effective_risk_free, used_override = _resolve_risk_free_rate(
        reporting_currency=reporting_currency,
        base_rate=risk_free_rate_10y_pct,
        override_pct=risk_free_rate_override_pct,
        overrides_by_currency=risk_free_rate_by_currency,
    )
    normalized_reporting_ccy = (
        reporting_currency.strip().upper() if reporting_currency else None
    )
    if (
        not used_override
        and _is_finite(effective_risk_free)
        and normalized_reporting_ccy
        and normalized_reporting_ccy != "USD"
        and _is_us_dgs10_source(risk_free_rate_source)
    ):
        dcf_warnings.append(
            "risk_free_rate_currency_mismatch: "
            f"reporting_currency={normalized_reporting_ccy} usa la tasa libre "
            f"de riesgo DGS10 de EE. UU. ({float(effective_risk_free):.2f}%); "
            "considera un override de risk_free_rate en la divisa de reporte."
        )

    fx_factor, fx_reason = _reporting_to_trading_factor(currencies)
    if fx_factor is None:
        return None, [f"dcf ({fx_reason or 'divisas no conciliadas'})"]

    # Seleccionar base FCF real sin etiquetar FY como TTM.
    if financials_basis == "fy" and _is_finite(fundamentals.free_cash_flow_fy_latest):
        fcf_base_raw = fundamentals.free_cash_flow_fy_latest
        ocf_base_raw = fundamentals.operating_cash_flow_fy_latest
        capex_base_raw = fundamentals.capex_fy_latest
        base_period = f"FY {financials_period_end}" if financials_period_end else "FY"
    elif _is_finite(fundamentals.free_cash_flow_ttm):
        fcf_base_raw = fundamentals.free_cash_flow_ttm
        ocf_base_raw = fundamentals.operating_cash_flow_ttm
        capex_base_raw = fundamentals.capex_ttm
        base_period = f"TTM {financials_period_end}" if financials_period_end else "TTM"
    elif _is_finite(fundamentals.free_cash_flow_fy_latest):
        fcf_base_raw = fundamentals.free_cash_flow_fy_latest
        ocf_base_raw = fundamentals.operating_cash_flow_fy_latest
        capex_base_raw = fundamentals.capex_fy_latest
        base_period = f"FY {financials_period_end}" if financials_period_end else "FY"
    else:
        fcf_base_raw = None
        ocf_base_raw = None
        capex_base_raw = None
        base_period = None

    beta = beta_override if _is_finite(beta_override) else market.beta
    shares = (
        fundamentals.shares_diluted
        if _is_finite(fundamentals.shares_diluted)
        else market.shares_outstanding
    )

    if not _is_finite(fcf_base_raw) or float(fcf_base_raw) <= 0:
        reasons.append("dcf (free_cash_flow ausente o <= 0)")
    if not _is_finite(fundamentals.net_debt):
        reasons.append("dcf (net_debt ausente)")
    if not _is_finite(shares) or float(shares) <= 0:
        reasons.append("dcf (shares ausente o <= 0)")
    if not _is_finite(effective_risk_free):
        reasons.append("dcf (macro.risk_free_rate_10y ausente)")
    if not _is_finite(beta) or float(beta) <= 0:
        reasons.append("dcf (beta ausente o <= 0)")
    if projection_years <= 0:
        reasons.append("dcf (projection_years debe ser > 0)")

    if reasons:
        return None, reasons

    wacc_pct = float(effective_risk_free) + float(beta) * float(equity_risk_premium_pct)
    if wacc_pct <= float(terminal_growth_rate_pct):
        return None, [
            f"dcf (discount_rate {wacc_pct:.2f}% <= terminal_growth {terminal_growth_rate_pct:.2f}%)"
        ]

    # Avisos de calidad/materialidad para revisión humana y LLM.
    if fundamentals.short_term_investments is None and fundamentals.cash_and_st_investments is None:
        dcf_warnings.append(
            "short_term_investments ausente; net_debt usa únicamente cash_and_equivalents"
        )
    if (
        _is_finite(ocf_base_raw)
        and float(ocf_base_raw) > 0
        and _is_finite(capex_base_raw)
        and (abs(float(capex_base_raw)) / float(ocf_base_raw)) > 0.50
    ):
        ratio_pct = abs(float(capex_base_raw)) / float(ocf_base_raw) * 100.0
        dcf_warnings.append(
            f"capex atípico: {ratio_pct:.1f}% del OCF ({base_period or 'base'})"
        )

    g = float(fcf_growth_rate_pct) / 100.0
    tg = float(terminal_growth_rate_pct) / 100.0
    wacc = wacc_pct / 100.0

    fcf_0 = float(fcf_base_raw) * fx_factor
    net_debt_trading = float(fundamentals.net_debt) * fx_factor
    cash_used_raw = (
        fundamentals.cash_and_st_investments
        if _is_finite(fundamentals.cash_and_st_investments)
        else fundamentals.cash_and_equivalents
    )
    cash_used = float(cash_used_raw) * fx_factor if _is_finite(cash_used_raw) else None
    debt_used = (
        float(fundamentals.total_debt) * fx_factor
        if _is_finite(fundamentals.total_debt)
        else None
    )

    pv_cashflows = 0.0
    projected_fcf = fcf_0
    for year in range(1, projection_years + 1):
        projected_fcf *= 1.0 + g
        pv_cashflows += projected_fcf / ((1.0 + wacc) ** year)

    terminal_value = (projected_fcf * (1.0 + tg)) / (wacc - tg)
    pv_terminal = terminal_value / ((1.0 + wacc) ** projection_years)

    enterprise_value = pv_cashflows + pv_terminal
    equity_value = enterprise_value - net_debt_trading
    intrinsic_per_share = equity_value / float(shares)

    if not math.isfinite(intrinsic_per_share):
        return None, ["dcf (resultado no finito)"]

    margin_of_safety: float | None = None
    upside_pct: float | None = None
    if _is_finite(market.current_price) and float(market.current_price) > 0:
        upside_pct = round(
            ((intrinsic_per_share / float(market.current_price)) - 1.0) * 100.0,
            4,
        )
        if intrinsic_per_share > 0:
            margin_of_safety = round(
                ((intrinsic_per_share - float(market.current_price)) / intrinsic_per_share) * 100.0,
                4,
            )

    assumptions = DCFAssumptions(
        fcf_base=round(fcf_0, 2),
        base_period=base_period,
        net_debt_used=round(net_debt_trading, 2),
        cash_used=round(cash_used, 2) if cash_used is not None else None,
        debt_used=round(debt_used, 2) if debt_used is not None else None,
        shares_diluted=float(shares),
        risk_free_rate=float(effective_risk_free),
        erp=float(equity_risk_premium_pct),
        beta=float(beta),
        wacc=round(wacc_pct, 4),
        growth_rate_stage1=float(fcf_growth_rate_pct),
        terminal_growth=float(terminal_growth_rate_pct),
        projection_years=projection_years,
        current_price=float(market.current_price) if _is_finite(market.current_price) else None,
        upside_pct=upside_pct,
    )
    return (
        DCFResult(
            intrinsic_value_per_share=round(intrinsic_per_share, 4),
            margin_of_safety_pct=margin_of_safety,
            currency=currencies.trading_currency.upper() if currencies.trading_currency else None,
            assumptions=assumptions,
            warnings=dcf_warnings,
        ),
        [],
    )
