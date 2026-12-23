"""Enrutador de Capa 0 según `asset_type` (`equity_us`, `equity_intl`, `etf`)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.cache import JsonDiskCache
from src.data.edgar_client import EdgarClient
from src.data.macro_client import MacroClient
from src.data.market_client import MarketClient
from src.quant.schemas import AssetType


def _reconcile_edgar_vs_yfinance(
    edgar_fund: dict[str, Any],
    yf_rec: dict[str, Any],
    *,
    threshold_pct: float = 10.0,
) -> list[str]:
    """Compara partidas equivalentes EDGAR (FY) vs `yfinance` (BS/CF/info).

    No mezcla ni corrige en silencio: emite warning explícito si difieren > 10%.
    """
    warnings: list[str] = []
    comparisons = [
        ("cash_and_equivalents", edgar_fund.get("cash_and_equivalents"), yf_rec.get("bs_cash_and_equivalents"), "yf.balance_sheet"),
        ("short_term_investments", edgar_fund.get("short_term_investments"), yf_rec.get("bs_short_term_investments"), "yf.balance_sheet"),
        ("cash_and_st_investments", edgar_fund.get("cash_and_st_investments"), yf_rec.get("bs_cash_and_st_investments"), "yf.balance_sheet"),
        ("total_debt", edgar_fund.get("total_debt"), yf_rec.get("bs_total_debt"), "yf.balance_sheet"),
        ("operating_cash_flow_fy", edgar_fund.get("operating_cash_flow_fy_latest"), yf_rec.get("cf_ocf_fy"), "yf.cashflow"),
        ("capex_fy", edgar_fund.get("capex_fy_latest"), yf_rec.get("cf_capex_fy"), "yf.cashflow"),
        ("info_total_debt_vs_edgar_fy", edgar_fund.get("total_debt"), yf_rec.get("info_total_debt"), "yf.info"),
        ("info_total_cash_vs_edgar_fy", edgar_fund.get("cash_and_st_investments"), yf_rec.get("info_total_cash"), "yf.info"),
    ]
    for label, edg_val, yf_val, yf_src in comparisons:
        if edg_val is None or yf_val is None:
            continue
        denom = max(abs(float(edg_val)), abs(float(yf_val)))
        if denom == 0:
            continue
        diff_pct = abs(float(edg_val) - float(yf_val)) / denom * 100.0
        if diff_pct > threshold_pct:
            warnings.append(
                f"Discrepancia {label}: EDGAR={edg_val:.0f} vs {yf_src}={yf_val:.0f} ({diff_pct:.1f}%)"
            )
    return warnings


def fetch_ticker_bundle(
    ticker: str,
    asset_type: AssetType,
    *,
    sec_user_agent: str | None = None,
    api_keys: dict[str, str | None] | None = None,
    cache_dir: str | Path | None = None,
    timeout: float = 15.0,
    include_macro: bool = True,
    rss_urls: list[str] | None = None,
    fx_rate_override: float | None = None,
    edgar_client: EdgarClient | None = None,
    market_client: MarketClient | None = None,
    macro_client: MacroClient | None = None,
) -> dict[str, Any]:
    """Recolecta y enruta fuentes gratuitas según el tipo de activo.

    No importa `src/config.py` ni `src/utils.py`; ni mezcla periodos FY con TTM.
    """
    symbol = ticker.strip().upper()
    cache = JsonDiskCache(cache_dir) if cache_dir is not None else None
    mkt_client = market_client or MarketClient(api_keys=api_keys, cache=cache, timeout=timeout)
    mac_client = macro_client or MacroClient(cache=cache, timeout=timeout)

    sources_used: list[str] = []
    warnings: list[str] = []
    reconciliation_warnings: list[str] = []
    filing_period: str | None = None
    latest_filing_form: str | None = None
    latest_filing_date: str | None = None
    latest_filing_report_date: str | None = None
    financials_period_end: str | None = None
    financials_basis: str | None = None
    fundamentals: dict[str, Any] = {}
    etf_metrics: dict[str, Any] | None = None
    headlines: list[dict[str, Any]] = []

    market_res = mkt_client.fetch_market_data(symbol, asset_type)
    sources_used.extend(market_res.get("sources_used", []))
    warnings.extend(market_res.get("warnings", []))
    if not market_res.get("ok") and market_res.get("error"):
        warnings.append(str(market_res["error"]))

    trading_currency: str | None = market_res.get("trading_currency")
    reporting_currency: str | None = market_res.get("reporting_currency")
    market_data: dict[str, Any] = dict(market_res.get("market") or {})
    yf_reconciliation: dict[str, Any] = dict(market_res.get("reconciliation") or {})
    headlines.extend(market_res.get("headlines") or [])

    if asset_type == "equity_us":
        edg = edgar_client
        if edg is None and sec_user_agent:
            edg = EdgarClient(sec_user_agent, cache=cache)

        if edg is not None:
            edgar_res = edg.fetch_company_fundamentals(symbol)
            if edgar_res.get("ok"):
                sources_used.insert(0, "edgar")
                filing_period = edgar_res.get("filing_period")
                latest_filing_form = edgar_res.get("latest_filing_form")
                latest_filing_date = edgar_res.get("latest_filing_date")
                latest_filing_report_date = edgar_res.get("latest_filing_report_date")
                financials_period_end = edgar_res.get("financials_period_end")
                financials_basis = edgar_res.get("financials_basis")
                edg_rep_ccy = edgar_res.get("reporting_currency")
                if edg_rep_ccy:
                    reporting_currency = edg_rep_ccy

                # No mezclar fuentes silenciosamente: mantener EDGAR íntegro y reconciliar aparte.
                fundamentals = dict(edgar_res.get("fundamentals") or {})
                if yf_reconciliation:
                    reconciliation_warnings = _reconcile_edgar_vs_yfinance(
                        fundamentals, yf_reconciliation
                    )
            else:
                warnings.append(f"SEC EDGAR no disponible para {symbol}: {edgar_res.get('error')}")
                fundamentals = dict(market_res.get("fundamentals") or {})
                financials_period_end = market_res.get("financials_period_end")
                financials_basis = market_res.get("financials_basis")
        else:
            warnings.append(
                f"SEC EDGAR omitido para {symbol}: no se proporcionó sec_user_agent"
            )
            fundamentals = dict(market_res.get("fundamentals") or {})
            financials_period_end = market_res.get("financials_period_end")
            financials_basis = market_res.get("financials_basis")

    elif asset_type == "equity_intl":
        warnings.append(
            f"SEC EDGAR omitido: {symbol} es equity_intl (emisor no estadounidense)"
        )
        fundamentals = dict(market_res.get("fundamentals") or {})
        financials_period_end = market_res.get("financials_period_end")
        financials_basis = market_res.get("financials_basis")

    elif asset_type == "etf":
        reporting_currency = None
        etf_metrics = dict(market_res.get("etf_metrics") or {})
    else:
        raise ValueError(f"asset_type no soportado: {asset_type}")

    fx_mismatch = False
    if asset_type != "etf" and trading_currency and reporting_currency:
        fx_mismatch = trading_currency.upper() != reporting_currency.upper()

    fx_rate_used: float | None = None
    if fx_mismatch and fx_rate_override is not None and fx_rate_override > 0:
        fx_rate_used = float(fx_rate_override)

    macro_data: dict[str, Any] = {
        "risk_free_rate_10y": None,
        "risk_free_rate_as_of": None,
        "source": None,
    }
    if include_macro:
        macro_res = mac_client.fetch_us_10y_yield()
        macro_data = {
            "risk_free_rate_10y": macro_res.get("risk_free_rate_10y"),
            "risk_free_rate_as_of": macro_res.get("risk_free_rate_as_of"),
            "source": macro_res.get("source"),
        }
        if macro_res.get("risk_free_rate_10y") is not None:
            sources_used.append("fred_dgs10")
        elif macro_res.get("warning"):
            warnings.append(str(macro_res["warning"]))

    for url in rss_urls or []:
        headlines.extend(mac_client.fetch_rss_headlines(url, source_name="rss", limit=5))

    dedup_sources: list[str] = []
    for src in sources_used:
        if src and src not in dedup_sources:
            dedup_sources.append(src)

    return {
        "ticker": symbol,
        "asset_type": asset_type,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "sources_used": dedup_sources,
        "filing_period": filing_period,
        "latest_filing_form": latest_filing_form,
        "latest_filing_date": latest_filing_date,
        "latest_filing_report_date": latest_filing_report_date,
        "financials_period_end": financials_period_end,
        "financials_basis": financials_basis,
        "warnings": warnings,
        "reconciliation_warnings": reconciliation_warnings,
        "reconciliation": yf_reconciliation,
        "currencies": {
            "trading_currency": trading_currency.upper() if trading_currency else None,
            "reporting_currency": reporting_currency.upper() if reporting_currency else None,
            "fx_rate_used": fx_rate_used,
            "fx_mismatch": fx_mismatch,
        },
        "market": market_data,
        "fundamentals": fundamentals if asset_type != "etf" else None,
        "etf_metrics": etf_metrics if asset_type == "etf" else None,
        "macro": macro_data,
        "headlines": headlines,
    }
