"""Cliente de mercado (`yfinance`) con caché, DataFrames fallback y control 429."""

from __future__ import annotations

import math
import random
import time
from datetime import date, datetime
from typing import Any, Callable

import httpx

from src.data.cache import JsonDiskCache
from src.quant.schemas import AssetType


def _to_float(value: Any) -> float | None:
    """Convierte a `float` finito o `None` (nunca `or 0`)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _first_not_none(*vals: Any) -> float | None:
    for v in vals:
        fv = _to_float(v)
        if fv is not None:
            return fv
    return None


def _is_rate_limit_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "ratelimit" in name or "429" in msg or "too many requests" in msg


def _normalize_sub_currency(
    currency: str | None,
    price: float | None,
    high_52w: float | None,
    low_52w: float | None,
    eps_ttm: float | None = None,
    eps_forward: float | None = None,
) -> tuple[str | None, float | None, float | None, float | None, float | None, float | None, bool]:
    """Normaliza sub-unidades bursátiles (ej. `GBp`/`GBX` peniques LSE -> `GBP`)."""
    if not currency:
        return None, price, high_52w, low_52w, eps_ttm, eps_forward, False
    if currency in ("GBp", "GBX"):
        scale = 0.01
        return (
            "GBP",
            price * scale if price is not None else None,
            high_52w * scale if high_52w is not None else None,
            low_52w * scale if low_52w is not None else None,
            eps_ttm * scale if eps_ttm is not None else None,
            eps_forward * scale if eps_forward is not None else None,
            True,
        )
    return currency.upper(), price, high_52w, low_52w, eps_ttm, eps_forward, False


def _col_to_date(col: Any) -> date | None:
    if isinstance(col, datetime):
        return col.date()
    if isinstance(col, date):
        return col
    if hasattr(col, "to_pydatetime"):
        try:
            return col.to_pydatetime().date()
        except Exception:
            return None
    text = str(col)[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _df_extract_latest(
    df: Any,
    row_labels: tuple[str, ...],
) -> tuple[float | None, str | None, str | None]:
    """Extrae el valor más reciente de un DataFrame de `yfinance`."""
    if df is None or getattr(df, "empty", True) or not hasattr(df, "index"):
        return None, None, None
    cols = list(df.columns)
    if not cols:
        return None, None, None
    for lbl in row_labels:
        if lbl in df.index:
            series = df.loc[lbl]
            for col in cols:
                val = _to_float(series[col] if hasattr(series, "__getitem__") else series)
                if val is not None:
                    d = _col_to_date(col)
                    period = d.isoformat() if d is not None else str(col)
                    return val, period, lbl
    return None, None, None


def _df_extract_ttm_4q(
    df: Any,
    row_labels: tuple[str, ...],
) -> tuple[float | None, str | None, str | None]:
    """Suma 4 trimestres contiguos válidos de `quarterly_cashflow` si existen."""
    if df is None or getattr(df, "empty", True) or not hasattr(df, "index"):
        return None, None, None
    cols = list(df.columns)
    if len(cols) < 4:
        return None, None, None
    dates = [_col_to_date(c) for c in cols[:4]]
    if any(d is None for d in dates):
        return None, None, None
    # Verificar orden descendente y separación trimestral razonable (60..125 días).
    for i in range(3):
        gap = (dates[i] - dates[i + 1]).days  # type: ignore[operator]
        if not (60 <= gap <= 125):
            return None, None, None
    for lbl in row_labels:
        if lbl in df.index:
            series = df.loc[lbl]
            vals = [_to_float(series[c]) for c in cols[:4]]
            if all(v is not None for v in vals):
                total = sum(v for v in vals if v is not None)
                return total, dates[0].isoformat(), lbl  # type: ignore[union-attr]
    return None, None, None


def _compute_history_stats(closes: list[float]) -> dict[str, float | None]:
    """Calcula cambio 1D, retorno 1Y, drawdown 52w y volatilidad anualizada."""
    valid = [c for c in closes if c is not None and math.isfinite(c) and c > 0]
    if not valid:
        return {
            "price_change_1d_pct": None,
            "return_1y_pct": None,
            "high_52w": None,
            "low_52w": None,
            "drawdown_52w_pct": None,
            "volatility_1y_pct": None,
        }
    last = valid[-1]
    high_52w = max(valid)
    low_52w = min(valid)
    drawdown = ((last / high_52w) - 1.0) * 100.0 if high_52w > 0 else None
    change_1d = ((last / valid[-2]) - 1.0) * 100.0 if len(valid) >= 2 and valid[-2] > 0 else None
    return_1y = ((last / valid[0]) - 1.0) * 100.0 if len(valid) >= 20 and valid[0] > 0 else None

    volatility: float | None = None
    if len(valid) >= 20:
        returns = [
            (valid[i] / valid[i - 1]) - 1.0
            for i in range(1, len(valid))
            if valid[i - 1] > 0
        ]
        if len(returns) >= 19:
            mean = sum(returns) / len(returns)
            var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
            volatility = math.sqrt(var) * math.sqrt(252.0) * 100.0

    return {
        "price_change_1d_pct": round(change_1d, 4) if change_1d is not None else None,
        "return_1y_pct": round(return_1y, 4) if return_1y is not None else None,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "drawdown_52w_pct": round(drawdown, 4) if drawdown is not None else None,
        "volatility_1y_pct": round(volatility, 4) if volatility is not None else None,
    }


def _extract_yfinance_news(raw_news: Any, limit: int = 5) -> list[dict[str, Any]]:
    if not isinstance(raw_news, list):
        return []
    headlines: list[dict[str, Any]] = []
    for item in raw_news:
        if not isinstance(item, dict):
            continue
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = content.get("title") or item.get("title")
        if not title:
            continue
        provider = content.get("provider")
        source = (
            provider.get("displayName")
            if isinstance(provider, dict)
            else item.get("publisher")
        )
        canonical = content.get("canonicalUrl")
        url = (
            canonical.get("url")
            if isinstance(canonical, dict)
            else item.get("link")
        )
        published_at = content.get("pubDate") or item.get("providerPublishTime")
        headlines.append(
            {
                "title": str(title).strip(),
                "source": str(source).strip() if source else None,
                "published_at": str(published_at) if published_at is not None else None,
                "url": str(url) if url else None,
            }
        )
        if len(headlines) >= limit:
            break
    return headlines


def _extract_top_holdings(ticker_obj: Any, limit: int = 10) -> list[dict[str, Any]]:
    try:
        funds_data = getattr(ticker_obj, "funds_data", None)
        if funds_data is None:
            return []
        top_df = getattr(funds_data, "top_holdings", None)
        if top_df is None or not hasattr(top_df, "iterrows"):
            return []
        holdings: list[dict[str, Any]] = []
        for symbol, row in top_df.head(limit).iterrows():
            name = row.get("Name") if hasattr(row, "get") else None
            pct = row.get("Holding Percent") if hasattr(row, "get") else None
            pct_val = _to_float(pct)
            holdings.append(
                {
                    "symbol": str(symbol),
                    "name": str(name) if name is not None else None,
                    "weight_pct": round(pct_val * 100.0, 4) if pct_val is not None else None,
                }
            )
        return holdings
    except Exception:
        return []


def _extract_yf_statements(tk: Any) -> dict[str, Any]:
    """Extrae balance, flujos de caja y estado de resultados anuales de `yfinance`."""
    bs = None
    cf = None
    qcf = None
    fin = None
    try:
        bs = getattr(tk, "balance_sheet", None)
    except Exception:
        bs = None
    try:
        cf = getattr(tk, "cashflow", None)
    except Exception:
        cf = None
    try:
        qcf = getattr(tk, "quarterly_cashflow", None)
    except Exception:
        qcf = None
    try:
        fin = getattr(tk, "financials", None)
    except Exception:
        fin = None

    fin_op_inc_fy, fin_period, fin_op_inc_lbl = _df_extract_latest(
        fin,
        (
            "Operating Income",
            "Total Operating Income As Reported",
            "Operating Income or Loss",
            "EBIT",
        ),
    )

    bs_cash, bs_period, bs_cash_lbl = _df_extract_latest(bs, ("Cash And Cash Equivalents",))
    bs_st_inv, _, bs_st_inv_lbl = _df_extract_latest(bs, ("Other Short Term Investments",))
    bs_cash_st, _, _ = _df_extract_latest(bs, ("Cash Cash Equivalents And Short Term Investments",))
    if bs_cash_st is None and bs_cash is not None and bs_st_inv is not None:
        bs_cash_st = bs_cash + bs_st_inv

    bs_st_debt, _, _ = _df_extract_latest(bs, ("Current Debt",))
    bs_lt_debt, _, _ = _df_extract_latest(bs, ("Long Term Debt",))
    bs_lease, _, _ = _df_extract_latest(bs, ("Capital Lease Obligations",))
    bs_total_debt, _, _ = _df_extract_latest(bs, ("Total Debt",))

    cf_ocf_fy, cf_period, cf_ocf_lbl = _df_extract_latest(
        cf,
        ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"),
    )
    cf_capex_fy_raw, _, cf_capex_lbl = _df_extract_latest(cf, ("Capital Expenditure",))
    cf_capex_fy = abs(cf_capex_fy_raw) if cf_capex_fy_raw is not None else None
    cf_fcf_fy, _, _ = _df_extract_latest(cf, ("Free Cash Flow",))

    q_ocf_ttm, q_period, _ = _df_extract_ttm_4q(qcf, ("Operating Cash Flow",))
    q_capex_raw, _, _ = _df_extract_ttm_4q(qcf, ("Capital Expenditure",))
    q_capex_ttm = abs(q_capex_raw) if q_capex_raw is not None else None
    q_fcf_ttm, _, _ = _df_extract_ttm_4q(qcf, ("Free Cash Flow",))

    return {
        "fin_period_end": fin_period,
        "fin_operating_income_fy": fin_op_inc_fy,
        "fin_operating_income_label": fin_op_inc_lbl,
        "bs_period_end": bs_period,
        "bs_cash": bs_cash,
        "bs_cash_label": bs_cash_lbl,
        "bs_st_inv": bs_st_inv,
        "bs_st_inv_label": bs_st_inv_lbl,
        "bs_cash_st": bs_cash_st,
        "bs_st_debt": bs_st_debt,
        "bs_lt_debt": bs_lt_debt,
        "bs_lease": bs_lease,
        "bs_total_debt": bs_total_debt,
        "cf_period_end": cf_period,
        "cf_ocf_fy": cf_ocf_fy,
        "cf_ocf_label": cf_ocf_lbl,
        "cf_capex_fy": cf_capex_fy,
        "cf_capex_label": cf_capex_lbl,
        "cf_fcf_fy": cf_fcf_fy,
        "qcf_period_end": q_period,
        "qcf_ocf_ttm": q_ocf_ttm,
        "qcf_capex_ttm": q_capex_ttm,
        "qcf_fcf_ttm": q_fcf_ttm,
    }


class MarketClient:
    """Adaptador de mercado con `yfinance` y fallbacks opcionales FMP/Finnhub/Twelve Data."""

    def __init__(
        self,
        *,
        api_keys: dict[str, str | None] | None = None,
        cache: JsonDiskCache | None = None,
        cache_ttl_seconds: int = 12 * 3600,
        timeout: float = 15.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 1.0,
        sleep_fn: Callable[[float], None] | None = None,
        ticker_factory: Callable[[str], Any] | None = None,
        http_get: Callable[[str, dict[str, Any], float], httpx.Response] | None = None,
    ) -> None:
        self.api_keys = {k.upper(): v for k, v in (api_keys or {}).items() if v}
        self.cache = cache
        self.cache_ttl_seconds = cache_ttl_seconds
        self.timeout = timeout
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._sleep = sleep_fn or time.sleep
        self._ticker_factory = ticker_factory
        self._http_get = http_get

    def _default_get(self, url: str, params: dict[str, Any], timeout: float) -> httpx.Response:
        if self._http_get is not None:
            return self._http_get(url, params, timeout)
        with httpx.Client(timeout=timeout) as client:
            return client.get(url, params=params)

    def _fetch_yfinance(
        self,
        symbol: str,
        asset_type: AssetType,
    ) -> tuple[dict[str, Any] | None, list[str]]:
        warnings: list[str] = []
        if self._ticker_factory is not None:
            factory = self._ticker_factory
        else:
            import yfinance as yf  # import local para tests offline

            factory = yf.Ticker

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                tk = factory(symbol)
                info_raw = tk.get_info() if hasattr(tk, "get_info") else tk.info
                info = info_raw if isinstance(info_raw, dict) else {}

                closes: list[float] = []
                try:
                    hist = tk.history(period="1y", auto_adjust=False)
                    if hist is not None and "Close" in hist:
                        closes = [
                            v for v in (_to_float(x) for x in hist["Close"].tolist()) if v is not None
                        ]
                except Exception as hist_exc:
                    if _is_rate_limit_error(hist_exc):
                        raise
                    warnings.append(f"yfinance history no disponible para {symbol}: {hist_exc}")

                stats = _compute_history_stats(closes)

                raw_price = _first_not_none(
                    info.get("currentPrice"),
                    info.get("regularMarketPrice"),
                    info.get("navPrice"),
                    closes[-1] if closes else None,
                )
                raw_high = _first_not_none(info.get("fiftyTwoWeekHigh"), stats["high_52w"])
                raw_low = _first_not_none(info.get("fiftyTwoWeekLow"), stats["low_52w"])
                raw_eps_ttm = _first_not_none(info.get("trailingEps"))
                raw_eps_fwd = _first_not_none(info.get("forwardEps"))

                trading_currency_raw = info.get("currency")
                (
                    trading_currency,
                    price,
                    high_52w,
                    low_52w,
                    eps_ttm,
                    eps_forward,
                    normalized_gbx,
                ) = _normalize_sub_currency(
                    str(trading_currency_raw) if trading_currency_raw else None,
                    raw_price,
                    raw_high,
                    raw_low,
                    raw_eps_ttm,
                    raw_eps_fwd,
                )
                if normalized_gbx:
                    warnings.append(
                        f"Divisa {trading_currency_raw} normalizada a GBP (x0.01) para {symbol}"
                    )

                fin_ccy_raw = info.get("financialCurrency")
                reporting_currency = str(fin_ccy_raw).upper() if fin_ccy_raw else None

                dividend_yield_pct = _to_float(info.get("dividendYield"))
                growth_raw = _to_float(info.get("earningsGrowth"))
                earnings_growth_pct = growth_raw * 100.0 if growth_raw is not None else None

                market: dict[str, Any] = {
                    "current_price": price,
                    "market_cap": _to_float(info.get("marketCap")),
                    "shares_outstanding": _to_float(info.get("sharesOutstanding")),
                    "price_change_1d_pct": stats["price_change_1d_pct"],
                    "high_52w": high_52w,
                    "low_52w": low_52w,
                    "drawdown_52w_pct": stats["drawdown_52w_pct"],
                    "return_1y_pct": stats["return_1y_pct"],
                    "volatility_1y_pct": stats["volatility_1y_pct"],
                    "beta": _to_float(info.get("beta")),
                    "dividend_yield_pct": dividend_yield_pct,
                    "eps_forward": eps_forward,
                    "earnings_growth_estimate_pct": earnings_growth_pct,
                }

                fundamentals: dict[str, Any] = {}
                reconciliation: dict[str, Any] = {}
                financials_period_end: str | None = None
                financials_basis: str | None = None
                etf_metrics: dict[str, Any] | None = None

                if asset_type == "etf":
                    if info.get("netExpenseRatio") is not None:
                        expense_ratio_pct = _to_float(info.get("netExpenseRatio"))
                    elif info.get("annualReportExpenseRatio") is not None:
                        raw_er = _to_float(info.get("annualReportExpenseRatio"))
                        expense_ratio_pct = raw_er * 100.0 if raw_er is not None else None
                    else:
                        expense_ratio_pct = None

                    etf_yield_raw = _to_float(info.get("yield"))
                    etf_metrics = {
                        "expense_ratio_pct": expense_ratio_pct,
                        "aum": _to_float(info.get("totalAssets")),
                        "category": str(info["category"]) if info.get("category") else None,
                        "fund_family": str(info["fundFamily"]) if info.get("fundFamily") else None,
                        "yield_pct": etf_yield_raw * 100.0 if etf_yield_raw is not None else None,
                        "top_holdings": _extract_top_holdings(tk),
                    }
                    reporting_currency = None
                else:
                    stmts = _extract_yf_statements(tk)
                    tags_used: dict[str, str] = {}
                    operating_income_fy_latest = stmts["fin_operating_income_fy"]
                    if (
                        operating_income_fy_latest is not None
                        and stmts["fin_operating_income_label"]
                    ):
                        period_tag = (
                            f"@{stmts['fin_period_end']}"
                            if stmts["fin_period_end"]
                            else ""
                        )
                        tags_used["operating_income_fy_latest"] = (
                            f"yfinance:financials[{stmts['fin_operating_income_label']}]"
                            f"{period_tag}"
                        )

                    # Datos de flujo en .info (Yahoo los reporta como TTM aproximado).
                    info_ocf = _to_float(info.get("operatingCashflow"))
                    info_fcf = _to_float(info.get("freeCashflow"))
                    info_capex = (
                        abs(info_fcf - info_ocf)
                        if (info_ocf is not None and info_fcf is not None and info_fcf <= info_ocf)
                        else None
                    )

                    # Flujos TTM: solo si `.info` los provee O si `quarterly_cashflow` tiene 4Q contiguos.
                    ocf_ttm = info_ocf
                    capex_ttm = info_capex
                    fcf_ttm = info_fcf
                    if ocf_ttm is None and stmts["qcf_ocf_ttm"] is not None:
                        ocf_ttm = stmts["qcf_ocf_ttm"]
                        capex_ttm = stmts["qcf_capex_ttm"]
                        fcf_ttm = stmts["qcf_fcf_ttm"]
                        financials_period_end = stmts["qcf_period_end"]
                        financials_basis = "ttm"
                        tags_used["operating_cash_flow_ttm"] = "yfinance:quarterly_cashflow_4q"
                    elif ocf_ttm is not None:
                        financials_basis = "ttm"
                        tags_used["operating_cash_flow_ttm"] = "yfinance:info.operatingCashflow"

                    # Flujos FY desde DataFrame anual `Ticker.cashflow` (fallback p. ej. ITX.MC).
                    ocf_fy = stmts["cf_ocf_fy"]
                    capex_fy = stmts["cf_capex_fy"]
                    fcf_fy = stmts["cf_fcf_fy"]
                    if ocf_fy is not None and stmts["cf_ocf_label"]:
                        tags_used["operating_cash_flow_fy_latest"] = f"yfinance:cashflow[{stmts['cf_ocf_label']}]"
                    if capex_fy is not None and stmts["cf_capex_label"]:
                        tags_used["capex_fy_latest"] = f"yfinance:cashflow[{stmts['cf_capex_label']}]"
                    if ocf_ttm is None and ocf_fy is not None:
                        financials_basis = "fy"
                        financials_period_end = stmts["cf_period_end"] or stmts["bs_period_end"]
                    elif financials_period_end is None:
                        financials_period_end = stmts["bs_period_end"] or stmts["cf_period_end"]

                    # El estado de resultados anual (`Ticker.financials`) es la
                    # fuente FY fiable para `operating_income_fy_latest` cuando
                    # `.info` no lo ofrece (p. ej. ITX.MC). Su fecha de cierre
                    # real prevalece para el periodo FY del snapshot.
                    if financials_basis == "fy" and stmts["fin_period_end"]:
                        financials_period_end = stmts["fin_period_end"]
                    elif financials_period_end is None and stmts["fin_period_end"]:
                        financials_period_end = stmts["fin_period_end"]

                    # Balance: preferir DataFrame (incluye short-term investments y leases separados).
                    cash_eq = stmts["bs_cash"]
                    st_inv = stmts["bs_st_inv"]
                    cash_st = stmts["bs_cash_st"]
                    if cash_eq is None and st_inv is None:
                        cash_st = _to_float(info.get("totalCash"))
                    if cash_eq is not None and stmts["bs_cash_label"]:
                        tags_used["cash_and_equivalents"] = f"yfinance:balance_sheet[{stmts['bs_cash_label']}]"
                    if st_inv is not None and stmts["bs_st_inv_label"]:
                        tags_used["short_term_investments"] = f"yfinance:balance_sheet[{stmts['bs_st_inv_label']}]"

                    total_debt = _first_not_none(stmts["bs_total_debt"], info.get("totalDebt"))
                    if stmts["bs_total_debt"] is not None:
                        tags_used["total_debt"] = "yfinance:balance_sheet[Total Debt]"

                    bv = _to_float(info.get("bookValue"))
                    sh = _to_float(info.get("sharesOutstanding"))
                    total_equity = bv * sh if (bv is not None and sh is not None and sh > 0) else None

                    rev_ttm = _to_float(info.get("totalRevenue"))
                    rev_growth = _to_float(info.get("revenueGrowth"))
                    rev_prev = (
                        rev_ttm / (1.0 + rev_growth)
                        if (rev_ttm is not None and rev_growth is not None and (1.0 + rev_growth) > 0)
                        else None
                    )
                    net_inc_ttm = _to_float(info.get("netIncomeToCommon"))
                    ni_growth = _to_float(info.get("earningsGrowth"))
                    ni_prev = (
                        net_inc_ttm / (1.0 + ni_growth)
                        if (net_inc_ttm is not None and ni_growth is not None and (1.0 + ni_growth) > 0)
                        else None
                    )
                    op_inc_ttm = (
                        rev_ttm * _to_float(info.get("operatingMargins"))
                        if (rev_ttm is not None and _to_float(info.get("operatingMargins")) is not None)
                        else None
                    )

                    fundamentals = {
                        "revenue_ttm": rev_ttm,
                        "gross_profit_ttm": _to_float(info.get("grossProfits")),
                        "operating_income_ttm": op_inc_ttm,
                        "ebitda_ttm": _to_float(info.get("ebitda")),
                        "net_income_ttm": net_inc_ttm,
                        "operating_cash_flow_ttm": ocf_ttm,
                        "capex_ttm": capex_ttm,
                        "free_cash_flow_ttm": fcf_ttm,
                        "eps_ttm": eps_ttm,
                        "revenue_fy_latest": rev_ttm if financials_basis == "fy" else None,
                        "revenue_prev_fy": rev_prev,
                        "net_income_fy_latest": net_inc_ttm if financials_basis == "fy" else None,
                        "net_income_prev_fy": ni_prev,
                        "operating_income_fy_latest": operating_income_fy_latest,
                        "operating_cash_flow_fy_latest": ocf_fy,
                        "capex_fy_latest": capex_fy,
                        "free_cash_flow_fy_latest": fcf_fy,
                        "cash_and_equivalents": cash_eq,
                        "short_term_investments": st_inv,
                        "cash_and_st_investments": cash_st,
                        "short_term_debt": stmts["bs_st_debt"],
                        "long_term_debt": stmts["bs_lt_debt"],
                        "lease_liabilities": stmts["bs_lease"],
                        "total_debt": total_debt,
                        "total_equity": total_equity,
                        "shares_diluted": sh,
                        "xbrl_tags_used": tags_used,
                    }

                    reconciliation = {
                        "info_revenue_ttm": rev_ttm,
                        "info_net_income_ttm": net_inc_ttm,
                        "info_ocf_ttm": info_ocf,
                        "info_fcf_ttm": info_fcf,
                        "info_total_cash": _to_float(info.get("totalCash")),
                        "info_total_debt": _to_float(info.get("totalDebt")),
                        "info_shares": sh,
                        "bs_period_end": stmts["bs_period_end"],
                        "bs_cash_and_equivalents": stmts["bs_cash"],
                        "bs_short_term_investments": stmts["bs_st_inv"],
                        "bs_cash_and_st_investments": stmts["bs_cash_st"],
                        "bs_total_debt": stmts["bs_total_debt"],
                        "cf_period_end": stmts["cf_period_end"],
                        "fin_period_end": stmts["fin_period_end"],
                        "fin_operating_income_fy": stmts["fin_operating_income_fy"],
                        "cf_ocf_fy": stmts["cf_ocf_fy"],
                        "cf_capex_fy": stmts["cf_capex_fy"],
                        "cf_fcf_fy": stmts["cf_fcf_fy"],
                    }

                headlines: list[dict[str, Any]] = []
                try:
                    raw_news = tk.get_news() if hasattr(tk, "get_news") else getattr(tk, "news", None)
                    headlines = _extract_yfinance_news(raw_news)
                except Exception:
                    warnings.append(f"yfinance news no disponible para {symbol}")

                if price is None and not info:
                    warnings.append(f"yfinance devolvió datos vacíos para {symbol}")
                    return None, warnings

                return {
                    "source": "yfinance",
                    "trading_currency": trading_currency,
                    "reporting_currency": reporting_currency,
                    "financials_period_end": financials_period_end,
                    "financials_basis": financials_basis,
                    "market": market,
                    "fundamentals": fundamentals,
                    "reconciliation": reconciliation,
                    "etf_metrics": etf_metrics,
                    "headlines": headlines,
                }, warnings
            except Exception as exc:
                last_exc = exc
                if _is_rate_limit_error(exc) and attempt < self.max_retries:
                    delay = self.base_backoff_seconds * (2 ** attempt) + random.uniform(0.0, 0.25)
                    warnings.append(
                        f"yfinance rate limit/429 para {symbol} (intento {attempt + 1}); retry en {delay:.2f}s"
                    )
                    self._sleep(delay)
                    continue
                break

        warnings.append(f"yfinance falló para {symbol}: {type(last_exc).__name__}: {last_exc}")
        return None, warnings

    def _fetch_fmp_quote(self, symbol: str) -> dict[str, Any] | None:
        key = self.api_keys.get("FMP_API_KEY")
        if not key:
            return None
        try:
            resp = self._default_get(
                "https://financialmodelingprep.com/stable/quote",
                {"symbol": symbol, "apikey": key},
                self.timeout,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], dict):
                q = data[0]
                return {
                    "source": "fmp",
                    "current_price": _to_float(q.get("price")),
                    "market_cap": _to_float(q.get("marketCap")),
                    "high_52w": _to_float(q.get("yearHigh")),
                    "low_52w": _to_float(q.get("yearLow")),
                }
        except Exception:
            return None
        return None

    def _fetch_finnhub_quote(self, symbol: str) -> dict[str, Any] | None:
        key = self.api_keys.get("FINNHUB_API_KEY")
        if not key:
            return None
        try:
            resp = self._default_get(
                "https://finnhub.io/api/v1/quote",
                {"symbol": symbol, "token": key},
                self.timeout,
            )
            if resp.status_code != 200:
                return None
            q = resp.json()
            if isinstance(q, dict) and _to_float(q.get("c")) is not None:
                return {
                    "source": "finnhub",
                    "current_price": _to_float(q.get("c")),
                }
        except Exception:
            return None
        return None

    def _fetch_twelvedata_price(self, symbol: str) -> dict[str, Any] | None:
        key = self.api_keys.get("TWELVE_DATA_API_KEY")
        if not key:
            return None
        try:
            resp = self._default_get(
                "https://api.twelvedata.com/price",
                {"symbol": symbol, "apikey": key},
                self.timeout,
            )
            if resp.status_code != 200:
                return None
            q = resp.json()
            if isinstance(q, dict) and _to_float(q.get("price")) is not None:
                return {
                    "source": "twelvedata",
                    "current_price": _to_float(q.get("price")),
                }
        except Exception:
            return None
        return None

    def fetch_market_data(self, ticker: str, asset_type: AssetType) -> dict[str, Any]:
        """Obtiene datos de mercado usando `yfinance` y fallbacks opcionales con caché."""
        symbol = ticker.strip().upper()
        cache_key = f"market_v2_{asset_type}_{symbol}"
        if self.cache is not None:
            cached = self.cache.get(cache_key, ttl_seconds=self.cache_ttl_seconds)
            if isinstance(cached, dict):
                return cached

        sources_used: list[str] = []
        warnings: list[str] = []
        primary, yf_warnings = self._fetch_yfinance(symbol, asset_type)
        warnings.extend(yf_warnings)

        if primary is not None:
            sources_used.append("yfinance")
            market = dict(primary["market"])
            fundamentals = dict(primary["fundamentals"])
            reconciliation = dict(primary["reconciliation"])
            etf_metrics = primary["etf_metrics"]
            trading_currency = primary["trading_currency"]
            reporting_currency = primary["reporting_currency"]
            financials_period_end = primary["financials_period_end"]
            financials_basis = primary["financials_basis"]
            headlines = list(primary["headlines"])
        else:
            market = {}
            fundamentals = {}
            reconciliation = {}
            etf_metrics = {} if asset_type == "etf" else None
            trading_currency = None
            reporting_currency = None
            financials_period_end = None
            financials_basis = None
            headlines = []

        if market.get("current_price") is None:
            for fetcher in (
                self._fetch_fmp_quote,
                self._fetch_finnhub_quote,
                self._fetch_twelvedata_price,
            ):
                fb = fetcher(symbol)
                if fb is None:
                    continue
                sources_used.append(fb["source"])
                for k, v in fb.items():
                    if k != "source" and market.get(k) is None and v is not None:
                        market[k] = v
                if market.get("current_price") is not None:
                    break

        ok = bool(sources_used) and (market.get("current_price") is not None or bool(fundamentals))
        result = {
            "ok": ok,
            "ticker": symbol,
            "sources_used": sources_used,
            "trading_currency": trading_currency,
            "reporting_currency": reporting_currency,
            "financials_period_end": financials_period_end,
            "financials_basis": financials_basis,
            "market": market,
            "fundamentals": fundamentals,
            "reconciliation": reconciliation,
            "etf_metrics": etf_metrics,
            "headlines": headlines,
            "warnings": warnings,
            "error": None if ok else f"Sin datos de mercado disponibles para {symbol}",
        }
        if ok and self.cache is not None:
            self.cache.set(cache_key, result)
        return result
