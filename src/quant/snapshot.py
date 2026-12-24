"""Constructor determinista de `TickerSnapshot` a partir del bundle de Capa 0."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from src.quant.metrics import compute_dcf, compute_ratios, enrich_fundamentals
from src.quant.schemas import (
    CurrenciesInfo,
    DataQuality,
    ETFMetrics,
    FundamentalsData,
    Headline,
    MacroData,
    MarketData,
    SnapshotMetadata,
    TickerSnapshot,
)

_EQUITY_KEY_MARKET_FIELDS = (
    "current_price",
    "market_cap",
    "drawdown_52w_pct",
    "volatility_1y_pct",
    "beta",
)

_EQUITY_KEY_BALANCE_FIELDS = (
    "cash_and_equivalents",
    "total_debt",
    "net_debt",
    "total_equity",
    "shares_diluted",
)

_EQUITY_KEY_RATIO_FIELDS = (
    "operating_margin_pct",
    "net_margin_pct",
    "fcf_margin_pct",
    "pe_ttm",
    "ev_to_ebitda",
    "fcf_yield_pct",
)

_ETF_KEY_MARKET_FIELDS = (
    "current_price",
    "drawdown_52w_pct",
    "volatility_1y_pct",
)

# Todos los campos de `ETFMetrics` se verifican de forma coherente en `missing_fields`.
_ETF_KEY_FIELDS = (
    "expense_ratio_pct",
    "aum",
    "category",
    "fund_family",
    "yield_pct",
)


def _dedup(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _evaluate_equity_quality(
    market: MarketData,
    fundamentals: FundamentalsData,
    basis: str | None,
    ratios_missing_count: int,
    missing_fields: list[str],
) -> DataQuality:
    has_price = market.current_price is not None
    rev = fundamentals.revenue_fy_latest if basis == "fy" else (fundamentals.revenue_ttm or fundamentals.revenue_fy_latest)
    ni = fundamentals.net_income_fy_latest if basis == "fy" else (fundamentals.net_income_ttm or fundamentals.net_income_fy_latest)
    fcf = fundamentals.free_cash_flow_fy_latest if basis == "fy" else (fundamentals.free_cash_flow_ttm or fundamentals.free_cash_flow_fy_latest)
    core_present = sum(
        1
        for v in (
            rev,
            ni,
            fcf,
            fundamentals.cash_and_equivalents,
            fundamentals.total_debt,
            fundamentals.net_debt,
            fundamentals.total_equity,
            fundamentals.shares_diluted,
        )
        if v is not None
    )
    if not has_price and core_present < 2:
        return "insufficient"
    if not missing_fields and ratios_missing_count == 0:
        return "complete"
    # Regla estricta: si falta cualquier campo esencial (`missing_fields` no
    # vacío) o hay razones de ratio sin resolver, el snapshot NO puede
    # etiquetarse `complete`; como máximo es `partial`.
    return "partial"


def _evaluate_etf_quality(
    market: MarketData,
    missing_fields: list[str],
) -> DataQuality:
    if market.current_price is None:
        return "insufficient"
    if not missing_fields:
        return "complete"
    return "partial"


def build_snapshot(
    bundle: dict[str, Any],
    *,
    dcf_params: dict[str, Any] | None = None,
    risk_free_rate_by_currency: Mapping[str, float] | None = None,
) -> TickerSnapshot:
    """Construye un `TickerSnapshot` validado con Pydantic v2 desde el router.

    ``risk_free_rate_by_currency`` permite inyectar un override de tasa libre
    de riesgo por divisa de reporte (p. ej. ``{"EUR": 2.8}``) sin tocar el
    cálculo numérico de snapshots USD.
    """
    asset_type = bundle["asset_type"]
    metadata = SnapshotMetadata(
        ticker=str(bundle["ticker"]).upper(),
        asset_type=asset_type,
        sources_used=list(bundle.get("sources_used") or []),
        fetched_at_utc=str(
            bundle.get("fetched_at_utc")
            or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        ),
        filing_period=bundle.get("filing_period"),
        latest_filing_form=bundle.get("latest_filing_form"),
        latest_filing_date=bundle.get("latest_filing_date"),
        latest_filing_report_date=bundle.get("latest_filing_report_date"),
        financials_period_end=bundle.get("financials_period_end"),
        financials_basis=bundle.get("financials_basis"),
        warnings=list(bundle.get("warnings") or []),
        reconciliation_warnings=list(bundle.get("reconciliation_warnings") or []),
    )

    currencies_raw = bundle.get("currencies") or {}
    currencies = CurrenciesInfo(
        trading_currency=currencies_raw.get("trading_currency"),
        reporting_currency=currencies_raw.get("reporting_currency"),
        fx_rate_used=currencies_raw.get("fx_rate_used"),
        fx_mismatch=bool(currencies_raw.get("fx_mismatch", False)),
    )

    market = MarketData(**(bundle.get("market") or {}))
    macro = MacroData(**(bundle.get("macro") or {}))
    headlines = [
        Headline(**h)
        for h in (bundle.get("headlines") or [])
        if isinstance(h, dict) and h.get("title")
    ]

    missing_fields: list[str] = []

    if asset_type == "etf":
        etf_metrics = ETFMetrics(**(bundle.get("etf_metrics") or {}))
        for field in _ETF_KEY_MARKET_FIELDS:
            if getattr(market, field) is None:
                missing_fields.append(f"market.{field}")
        for field in _ETF_KEY_FIELDS:
            if getattr(etf_metrics, field) is None:
                missing_fields.append(f"etf_metrics.{field}")
        if not etf_metrics.top_holdings:
            missing_fields.append("etf_metrics.top_holdings")

        missing_fields = _dedup(missing_fields)
        quality = _evaluate_etf_quality(market, missing_fields)

        return TickerSnapshot(
            metadata=metadata,
            currencies=currencies,
            market=market,
            fundamentals=None,
            ratios=None,
            etf_metrics=etf_metrics,
            dcf=None,
            macro=macro,
            headlines=headlines,
            missing_fields=missing_fields,
            data_quality=quality,
        )

    # Equities (`equity_us` y `equity_intl`)
    raw_fund = bundle.get("fundamentals") or {}
    fundamentals = enrich_fundamentals(FundamentalsData(**raw_fund))
    basis = metadata.financials_basis
    ratios, ratio_reasons = compute_ratios(
        market,
        fundamentals,
        currencies,
        financials_basis=basis,
    )

    dcf_kwargs = dict(dcf_params or {})
    if (
        risk_free_rate_by_currency is not None
        and "risk_free_rate_by_currency" not in dcf_kwargs
    ):
        dcf_kwargs["risk_free_rate_by_currency"] = risk_free_rate_by_currency
    dcf_kwargs.setdefault("risk_free_rate_source", macro.source)
    dcf_result, dcf_reasons = compute_dcf(
        market,
        fundamentals,
        currencies,
        risk_free_rate_10y_pct=macro.risk_free_rate_10y,
        financials_basis=basis,
        financials_period_end=metadata.financials_period_end,
        **dcf_kwargs,
    )

    for field in _EQUITY_KEY_MARKET_FIELDS:
        if getattr(market, field) is None:
            missing_fields.append(f"market.{field}")

    # Evaluar presencia de flujos según la base real (`fy` vs `ttm`).
    flow_suffix = "fy_latest" if basis == "fy" else "ttm"
    for base_name in ("revenue", "operating_income", "net_income", "free_cash_flow"):
        val_primary = getattr(fundamentals, f"{base_name}_{flow_suffix}")
        val_alt = getattr(fundamentals, f"{base_name}_fy_latest")
        if val_primary is None and val_alt is None:
            missing_fields.append(f"fundamentals.{base_name}_{flow_suffix}")

    for field in _EQUITY_KEY_BALANCE_FIELDS:
        if getattr(fundamentals, field) is None:
            missing_fields.append(f"fundamentals.{field}")

    reason_prefixes = {r.split(" (", 1)[0] for r in ratio_reasons}
    for field in _EQUITY_KEY_RATIO_FIELDS:
        key = f"ratios.{field}"
        if getattr(ratios, field) is None and key not in reason_prefixes:
            missing_fields.append(key)
    missing_fields.extend(ratio_reasons)

    if dcf_result is None:
        missing_fields.extend(dcf_reasons if dcf_reasons else ["dcf"])
    if macro.risk_free_rate_10y is None:
        missing_fields.append("macro.risk_free_rate_10y")

    missing_fields = _dedup(missing_fields)
    quality = _evaluate_equity_quality(market, fundamentals, basis, len(ratio_reasons), missing_fields)

    return TickerSnapshot(
        metadata=metadata,
        currencies=currencies,
        market=market,
        fundamentals=fundamentals,
        ratios=ratios,
        etf_metrics=None,
        dcf=dcf_result,
        macro=macro,
        headlines=headlines,
        missing_fields=missing_fields,
        data_quality=quality,
    )
