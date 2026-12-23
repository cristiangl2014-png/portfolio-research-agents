"""Contratos Pydantic v2 para snapshots cuantitativos de Capa 0."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

AssetType = Literal["equity_us", "equity_intl", "etf"]
DataQuality = Literal["complete", "partial", "insufficient"]
FinancialsBasis = Literal["fy", "ttm"]


class SnapshotMetadata(BaseModel):
    """Metadatos de trazabilidad del snapshot."""

    ticker: str
    asset_type: AssetType
    sources_used: list[str] = Field(default_factory=list)
    fetched_at_utc: str
    filing_period: str | None = None
    latest_filing_form: str | None = None
    latest_filing_date: str | None = None
    latest_filing_report_date: str | None = None
    financials_period_end: str | None = None
    financials_basis: FinancialsBasis | None = None
    warnings: list[str] = Field(default_factory=list)
    reconciliation_warnings: list[str] = Field(default_factory=list)


class CurrenciesInfo(BaseModel):
    """Divisas de cotización y reporte.

    `fx_rate_used`, cuando existe, representa cuántas unidades de `trading_currency`
    equivalen a 1 unidad de `reporting_currency`.
    """

    trading_currency: str | None = None
    reporting_currency: str | None = None
    fx_rate_used: float | None = None
    fx_mismatch: bool = False


class MarketData(BaseModel):
    """Datos de mercado en divisa de cotización (`trading_currency`)."""

    current_price: float | None = None
    market_cap: float | None = None
    shares_outstanding: float | None = None
    price_change_1d_pct: float | None = None
    high_52w: float | None = None
    low_52w: float | None = None
    drawdown_52w_pct: float | None = None
    return_1y_pct: float | None = None
    volatility_1y_pct: float | None = None
    beta: float | None = None
    dividend_yield_pct: float | None = None
    eps_forward: float | None = None
    earnings_growth_estimate_pct: float | None = None


class FundamentalsData(BaseModel):
    """Fundamentales en divisa de reporte (`reporting_currency`).

    Regla estricta de periodo:
    - Los campos `*_ttm` solo se pueblan cuando existe un TTM real/verificado.
    - Cuando la fuente solo ofrece estado anual (p. ej. 10-K o `Ticker.cashflow`),
      los valores van en `*_fy_latest` y los `*_ttm` permanecen en `None`.
    - `capex_*` se almacena como magnitud positiva de salida de caja.
    """

    # Flujos TTM (exclusivamente si basis == "ttm" real)
    revenue_ttm: float | None = None
    gross_profit_ttm: float | None = None
    operating_income_ttm: float | None = None
    ebitda_ttm: float | None = None
    net_income_ttm: float | None = None
    operating_cash_flow_ttm: float | None = None
    capex_ttm: float | None = None
    free_cash_flow_ttm: float | None = None
    eps_ttm: float | None = None

    # Flujos anuales del último ejercicio cerrado (FY) y ejercicio previo
    revenue_fy_latest: float | None = None
    revenue_prev_fy: float | None = None
    gross_profit_fy_latest: float | None = None
    operating_income_fy_latest: float | None = None
    ebitda_fy_latest: float | None = None
    net_income_fy_latest: float | None = None
    net_income_prev_fy: float | None = None
    operating_cash_flow_fy_latest: float | None = None
    capex_fy_latest: float | None = None
    free_cash_flow_fy_latest: float | None = None
    eps_fy_latest: float | None = None

    # Balance (punto en el tiempo a `financials_period_end`)
    cash_and_equivalents: float | None = None
    short_term_investments: float | None = None
    cash_and_st_investments: float | None = None
    short_term_debt: float | None = None
    long_term_debt: float | None = None
    lease_liabilities: float | None = None
    total_debt: float | None = None
    net_debt: float | None = None
    total_equity: float | None = None
    shares_diluted: float | None = None

    # Trazabilidad de tags XBRL exactos usados (o fuente de DataFrame yfinance)
    xbrl_tags_used: dict[str, str] = Field(default_factory=dict)


class RatiosData(BaseModel):
    """Ratios y múltiplos deterministas calculados en Python."""

    gross_margin_pct: float | None = None
    operating_margin_pct: float | None = None
    net_margin_pct: float | None = None
    fcf_margin_pct: float | None = None
    roe_pct: float | None = None
    revenue_growth_yoy_pct: float | None = None
    net_income_growth_yoy_pct: float | None = None
    net_debt_to_ebitda: float | None = None
    enterprise_value: float | None = None
    pe_ttm: float | None = None
    pe_forward: float | None = None
    peg_ratio: float | None = None
    ev_to_ebitda: float | None = None
    fcf_yield_pct: float | None = None
    basis_used: FinancialsBasis | None = None


class ETFMetrics(BaseModel):
    """Métricas específicas para ETFs / fondos indexados."""

    expense_ratio_pct: float | None = None
    aum: float | None = None
    category: str | None = None
    fund_family: str | None = None
    yield_pct: float | None = None
    top_holdings: list[dict[str, Any]] = Field(default_factory=list)


class DCFAssumptions(BaseModel):
    """Supuestos e insumos completos usados en el DCF determinista."""

    fcf_base: float
    base_period: str | None = None
    net_debt_used: float
    cash_used: float | None = None
    debt_used: float | None = None
    shares_diluted: float
    risk_free_rate: float
    erp: float
    beta: float
    wacc: float
    growth_rate_stage1: float
    terminal_growth: float
    projection_years: int
    current_price: float | None = None
    upside_pct: float | None = None


class DCFResult(BaseModel):
    """Resultado de valoración DCF simple por acción con trazabilidad completa."""

    intrinsic_value_per_share: float | None = None
    margin_of_safety_pct: float | None = None
    currency: str | None = None
    assumptions: DCFAssumptions | None = None
    warnings: list[str] = Field(default_factory=list)


class MacroData(BaseModel):
    """Contexto macroeconómico base (p. ej., bono EE. UU. 10Y)."""

    risk_free_rate_10y: float | None = None
    risk_free_rate_as_of: str | None = None
    source: str | None = None


class Headline(BaseModel):
    """Titular reciente (RSS o proveedor de mercado)."""

    title: str
    source: str | None = None
    published_at: str | None = None
    url: str | None = None


class TickerSnapshot(BaseModel):
    """Contrato principal Capa 0 -> Analistas."""

    schema_version: str = "1.0"
    metadata: SnapshotMetadata
    currencies: CurrenciesInfo
    market: MarketData = Field(default_factory=MarketData)
    fundamentals: FundamentalsData | None = None
    ratios: RatiosData | None = None
    etf_metrics: ETFMetrics | None = None
    dcf: DCFResult | None = None
    macro: MacroData = Field(default_factory=MacroData)
    headlines: list[Headline] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    data_quality: DataQuality
