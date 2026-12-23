"""Cliente wrapper sobre `edgartools` con mapeo XBRL exacto y separación de periodos."""

from __future__ import annotations

import math
import re
import time
from typing import Any, Callable

from src.data.cache import JsonDiskCache

_META_COLS = {
    "concept",
    "standard_concept",
    "label",
    "level",
    "abstract",
    "dimension",
    "is_breakdown",
    "dimension_axis",
    "dimension_member",
    "dimension_member_label",
    "dimension_label",
    "balance",
    "weight",
    "preferred_sign",
    "parent_concept",
    "parent_abstract_concept",
    "unit",
    "point_in_time",
}

_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _to_float(value: Any) -> float | None:
    """Convierte a `float` finito o devuelve `None` (prohibido `or 0`)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_call(obj: Any, method_name: str, *args: Any, **kwargs: Any) -> Any | None:
    fn = getattr(obj, method_name, None)
    if not callable(fn):
        return None
    try:
        return fn(*args, **kwargs)
    except Exception:
        return None


def _stmt_to_df(statement: Any) -> tuple[Any | None, list[str]]:
    if statement is None:
        return None, []
    df = None
    if hasattr(statement, "to_dataframe"):
        try:
            df = statement.to_dataframe()
        except Exception:
            df = None
    if df is None and hasattr(statement, "iterrows"):
        df = statement
    if df is None or not hasattr(df, "columns") or not hasattr(df, "iterrows"):
        return None, []
    value_cols = [c for c in df.columns if c not in _META_COLS]
    return df, value_cols


def _extract_period_end(col_name: str | None) -> str | None:
    if not col_name:
        return None
    m = _DATE_RE.search(str(col_name))
    return m.group(1) if m else str(col_name)


def _iter_non_dimensional_rows(df: Any):
    for _, row in df.iterrows():
        dim_flag = row.get("dimension")
        abs_flag = row.get("abstract")
        is_dim = (
            bool(dim_flag)
            if dim_flag is not None and not (isinstance(dim_flag, float) and math.isnan(dim_flag))
            else False
        )
        is_abs = (
            bool(abs_flag)
            if abs_flag is not None and not (isinstance(abs_flag, float) and math.isnan(abs_flag))
            else False
        )
        if is_dim or is_abs:
            continue
        yield row


def _extract_by_exact_concept(
    statement: Any,
    concepts: tuple[str, ...],
    *,
    fallback_exact_labels: tuple[str, ...] = (),
    prefer_last_occurrence: bool = False,
) -> tuple[float | None, float | None, str | None, str | None]:
    """Busca primero por `concept` XBRL exacto (sin colisiones de substring).

    Devuelve `(latest_value, prev_value, matched_tag, latest_period_col)`.
    """
    df, value_cols = _stmt_to_df(statement)
    if df is None or not value_cols:
        return None, None, None, None

    rows = list(_iter_non_dimensional_rows(df))
    has_concept = "concept" in df.columns
    has_label = "label" in df.columns

    # 1. Match exacto por `concept` XBRL (en orden de prioridad).
    if has_concept:
        for target_concept in concepts:
            matches = [
                r
                for r in rows
                if r.get("concept") is not None and str(r.get("concept")).strip() == target_concept
            ]
            if matches:
                chosen = matches[-1] if prefer_last_occurrence else matches[0]
                vals: list[tuple[float, str]] = []
                for col in value_cols:
                    num = _to_float(chosen.get(col))
                    if num is not None:
                        vals.append((num, str(col)))
                    if len(vals) == 2:
                        break
                if vals:
                    return (
                        vals[0][0],
                        vals[1][0] if len(vals) > 1 else None,
                        target_concept,
                        vals[0][1],
                    )

    # 2. Fallback estricto: igualdad exacta de etiqueta normalizada (NUNCA substring).
    if has_label and fallback_exact_labels:
        for target_label in (lbl.lower().strip() for lbl in fallback_exact_labels):
            matches = [
                r
                for r in rows
                if r.get("label") is not None and str(r.get("label")).lower().strip() == target_label
            ]
            if matches:
                chosen = matches[-1] if prefer_last_occurrence else matches[0]
                vals = []
                for col in value_cols:
                    num = _to_float(chosen.get(col))
                    if num is not None:
                        vals.append((num, str(col)))
                    if len(vals) == 2:
                        break
                if vals:
                    tag = (
                        str(chosen.get("concept")).strip()
                        if has_concept and chosen.get("concept") is not None
                        else f"label:{target_label}"
                    )
                    return (
                        vals[0][0],
                        vals[1][0] if len(vals) > 1 else None,
                        tag,
                        vals[0][1],
                    )

    return None, None, None, None


class EdgarClient:
    """Adaptador seguro para SEC EDGAR vía `edgartools`."""

    def __init__(
        self,
        sec_user_agent: str,
        *,
        cache: JsonDiskCache | None = None,
        cache_ttl_seconds: int = 7 * 86400,
        min_interval_seconds: float = 0.15,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.sec_user_agent = (sec_user_agent or "").strip()
        self.cache = cache
        self.cache_ttl_seconds = cache_ttl_seconds
        self.min_interval_seconds = min_interval_seconds
        self._sleep = sleep_fn or time.sleep
        self._last_request_monotonic: float = 0.0

    def _respect_rate_limit(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_monotonic
        if self._last_request_monotonic > 0 and elapsed < self.min_interval_seconds:
            self._sleep(self.min_interval_seconds - elapsed)
        self._last_request_monotonic = time.monotonic()

    def fetch_company_fundamentals(self, ticker: str) -> dict[str, Any]:
        """Obtiene fundamentales anuales (FY) desde SEC EDGAR con tags XBRL exactos.

        Separa estrictamente:
        - `latest_filing_form` / `latest_filing_date` / `latest_filing_report_date`
        - `financials_period_end` / `financials_basis` (`"fy"` del último 10-K/20-F)
        Los campos `*_ttm` permanecen en `None` para no etiquetar FY como TTM.
        """
        symbol = ticker.strip().upper()
        if not self.sec_user_agent:
            return {
                "ok": False,
                "source": "edgar",
                "ticker": symbol,
                "reporting_currency": None,
                "filing_period": None,
                "latest_filing_form": None,
                "latest_filing_date": None,
                "latest_filing_report_date": None,
                "financials_period_end": None,
                "financials_basis": None,
                "fundamentals": {},
                "error": "SEC_USER_AGENT no proporcionado",
            }

        cache_key = f"edgar_fundamentals_v2_{symbol}"
        if self.cache is not None:
            cached = self.cache.get(cache_key, ttl_seconds=self.cache_ttl_seconds)
            if isinstance(cached, dict):
                return cached

        try:
            import edgar  # import local para mantener tests offline desacoplados
        except Exception as exc:  # pragma: no cover - entorno sin edgartools
            return {
                "ok": False,
                "source": "edgar",
                "ticker": symbol,
                "reporting_currency": None,
                "filing_period": None,
                "latest_filing_form": None,
                "latest_filing_date": None,
                "latest_filing_report_date": None,
                "financials_period_end": None,
                "financials_basis": None,
                "fundamentals": {},
                "error": f"No se pudo importar edgartools: {exc}",
            }

        try:
            edgar.set_identity(self.sec_user_agent)
            self._respect_rate_limit()
            company = edgar.Company(symbol)
            self._respect_rate_limit()
            financials = _safe_call(company, "get_financials")

            if financials is None:
                return {
                    "ok": False,
                    "source": "edgar",
                    "ticker": symbol,
                    "reporting_currency": None,
                    "filing_period": None,
                    "latest_filing_form": None,
                    "latest_filing_date": None,
                    "latest_filing_report_date": None,
                    "financials_period_end": None,
                    "financials_basis": None,
                    "fundamentals": {},
                    "error": f"Sin financials anuales en SEC EDGAR para {symbol}",
                }

            income_stmt = _safe_call(financials, "income_statement")
            balance_stmt = _safe_call(financials, "balance_sheet")
            cashflow_stmt = _safe_call(financials, "cash_flow_statement")

            tags_used: dict[str, str] = {}

            rev_fy, rev_prev, rev_tag, rev_col = _extract_by_exact_concept(
                income_stmt,
                (
                    "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax",
                    "us-gaap_Revenues",
                    "us-gaap_SalesRevenueNet",
                ),
                fallback_exact_labels=("revenue", "total revenue", "net sales"),
            )
            if rev_tag:
                tags_used["revenue_fy_latest"] = rev_tag

            gross_profit_fy, _, gp_tag, _ = _extract_by_exact_concept(
                income_stmt,
                ("us-gaap_GrossProfit",),
                fallback_exact_labels=("gross profit", "gross margin"),
            )
            if gp_tag:
                tags_used["gross_profit_fy_latest"] = gp_tag

            operating_income_fy, _, op_tag, _ = _extract_by_exact_concept(
                income_stmt,
                ("us-gaap_OperatingIncomeLoss",),
                fallback_exact_labels=("operating income",),
            )
            if op_tag:
                tags_used["operating_income_fy_latest"] = op_tag

            ni_fy, ni_prev, ni_tag, _ = _extract_by_exact_concept(
                income_stmt,
                ("us-gaap_NetIncomeLoss",),
                fallback_exact_labels=("net income",),
            )
            if ni_tag:
                tags_used["net_income_fy_latest"] = ni_tag

            eps_fy, _, eps_tag, _ = _extract_by_exact_concept(
                income_stmt,
                ("us-gaap_EarningsPerShareDiluted",),
                fallback_exact_labels=("diluted",),
            )
            if eps_tag:
                tags_used["eps_fy_latest"] = eps_tag

            shares_diluted, _, shares_tag, _ = _extract_by_exact_concept(
                income_stmt,
                ("us-gaap_WeightedAverageNumberOfDilutedSharesOutstanding",),
            )
            if shares_diluted is not None and shares_diluted <= 0:
                shares_diluted = None
            elif shares_tag:
                tags_used["shares_diluted"] = shares_tag

            # Cash Flow Statement (FY)
            da_fy, _, da_tag, _ = _extract_by_exact_concept(
                cashflow_stmt,
                (
                    "us-gaap_DepreciationDepletionAndAmortization",
                    "us-gaap_DepreciationAndAmortization",
                    "us-gaap_Depreciation",
                ),
                fallback_exact_labels=(
                    "depreciation, amortization, and other",
                    "depreciation and amortization",
                ),
            )
            if da_tag:
                tags_used["depreciation_amortization_fy"] = da_tag

            ebitda_fy = (
                (operating_income_fy + da_fy)
                if (operating_income_fy is not None and da_fy is not None)
                else None
            )

            ocf_fy, _, ocf_tag, _ = _extract_by_exact_concept(
                cashflow_stmt,
                ("us-gaap_NetCashProvidedByUsedInOperatingActivities",),
                fallback_exact_labels=("net cash from operations", "operating activities"),
            )
            if ocf_tag:
                tags_used["operating_cash_flow_fy_latest"] = ocf_tag

            capex_raw, _, capex_tag, _ = _extract_by_exact_concept(
                cashflow_stmt,
                (
                    "us-gaap_PaymentsToAcquirePropertyPlantAndEquipment",
                    "us-gaap_PaymentsToAcquireProductiveAssets",
                ),
                fallback_exact_labels=(
                    "additions to property and equipment",
                    "capital expenditures",
                ),
            )
            capex_fy = abs(capex_raw) if capex_raw is not None else None
            if capex_tag:
                tags_used["capex_fy_latest"] = capex_tag

            # Balance Sheet: Caja + Inversiones a corto plazo + Deuda + Arrendamientos
            cash, _, cash_tag, bal_col = _extract_by_exact_concept(
                balance_stmt,
                ("us-gaap_CashAndCashEquivalentsAtCarryingValue",),
                fallback_exact_labels=("cash and cash equivalents",),
            )
            if cash_tag:
                tags_used["cash_and_equivalents"] = cash_tag

            st_inv, _, st_inv_tag, _ = _extract_by_exact_concept(
                balance_stmt,
                (
                    "us-gaap_ShortTermInvestments",
                    "us-gaap_MarketableSecuritiesCurrent",
                ),
                fallback_exact_labels=("short-term investments", "marketable securities"),
            )
            if st_inv_tag:
                tags_used["short_term_investments"] = st_inv_tag

            cash_and_st, _, cash_st_tag, _ = _extract_by_exact_concept(
                balance_stmt,
                ("us-gaap_CashCashEquivalentsAndShortTermInvestments",),
                fallback_exact_labels=("total cash, cash equivalents, and short-term investments",),
            )
            if cash_and_st is not None and cash_st_tag:
                tags_used["cash_and_st_investments"] = cash_st_tag
            elif cash is not None and st_inv is not None:
                cash_and_st = cash + st_inv
                tags_used["cash_and_st_investments"] = (
                    f"{tags_used.get('cash_and_equivalents', 'cash')}+{tags_used.get('short_term_investments', 'st_inv')}"
                )

            # Deuda corriente vs largo plazo (tags XBRL exactos: sin doble conteo).
            st_debt, _, st_debt_tag, _ = _extract_by_exact_concept(
                balance_stmt,
                (
                    "us-gaap_LongTermDebtCurrent",
                    "us-gaap_DebtCurrent",
                    "us-gaap_ShortTermBorrowings",
                    "us-gaap_CommercialPaper",
                ),
                fallback_exact_labels=("current portion of long-term debt", "short-term debt"),
            )
            if st_debt_tag:
                tags_used["short_term_debt"] = st_debt_tag

            lt_debt, _, lt_debt_tag, _ = _extract_by_exact_concept(
                balance_stmt,
                (
                    "us-gaap_LongTermDebtNoncurrent",
                    "us-gaap_LongTermDebt",
                ),
                fallback_exact_labels=("long-term debt",),
            )
            if lt_debt_tag:
                tags_used["long_term_debt"] = lt_debt_tag

            # Obligaciones de arrendamiento (operativo y financiero si existen en balance).
            lease_parts: list[float] = []
            lease_tags: list[str] = []
            for concept in (
                "us-gaap_OperatingLeaseLiabilityCurrent",
                "us-gaap_OperatingLeaseLiabilityNoncurrent",
                "us-gaap_FinanceLeaseLiabilityCurrent",
                "us-gaap_FinanceLeaseLiabilityNoncurrent",
            ):
                lval, _, ltag, _ = _extract_by_exact_concept(balance_stmt, (concept,))
                if lval is not None and ltag is not None:
                    lease_parts.append(lval)
                    lease_tags.append(ltag)
            lease_liabilities: float | None = sum(lease_parts) if lease_parts else None
            if lease_tags:
                tags_used["lease_liabilities"] = "+".join(lease_tags)

            # Deuda total consolidada = deuda financiera (+ arrendamientos cuando existen).
            debt_parts: list[float] = []
            debt_tags: list[str] = []
            if st_debt is not None:
                debt_parts.append(st_debt)
                debt_tags.append(tags_used.get("short_term_debt", "short_term_debt"))
            if lt_debt is not None:
                debt_parts.append(lt_debt)
                debt_tags.append(tags_used.get("long_term_debt", "long_term_debt"))
            if lease_liabilities is not None:
                debt_parts.append(lease_liabilities)
                debt_tags.append(tags_used.get("lease_liabilities", "lease_liabilities"))
            total_debt: float | None = sum(debt_parts) if debt_parts else None
            if debt_tags:
                tags_used["total_debt"] = "+".join(debt_tags)

            total_equity, _, eq_tag, _ = _extract_by_exact_concept(
                balance_stmt,
                (
                    "us-gaap_StockholdersEquity",
                    "us-gaap_StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                ),
                fallback_exact_labels=(
                    "total stockholders' equity",
                    "total stockholders’ equity",
                    "total equity",
                ),
            )
            if eq_tag:
                tags_used["total_equity"] = eq_tag

            financials_period_end = _extract_period_end(rev_col) or _extract_period_end(bal_col)
            financials_basis = "fy"

            latest_filing_form: str | None = None
            latest_filing_date: str | None = None
            latest_filing_report_date: str | None = None
            filings = _safe_call(company, "get_filings", form=["10-K", "20-F", "10-Q"])
            if filings is not None:
                latest = _safe_call(filings, "latest", 1)
                if latest is not None:
                    f_form = getattr(latest, "form", None)
                    f_date = getattr(latest, "filing_date", None)
                    r_date = getattr(latest, "report_date", None)
                    latest_filing_form = str(f_form) if f_form is not None else None
                    latest_filing_date = str(f_date) if f_date is not None else None
                    latest_filing_report_date = str(r_date) if r_date is not None else None

            filing_period = (
                f"{latest_filing_form} {latest_filing_report_date or latest_filing_date or ''}".strip()
                if latest_filing_form
                else None
            )

            reporting_currency: str | None = "USD"
            if latest_filing_form == "20-F":
                reporting_currency = None

            result = {
                "ok": True,
                "source": "edgar",
                "ticker": symbol,
                "reporting_currency": reporting_currency,
                "filing_period": filing_period,
                "latest_filing_form": latest_filing_form,
                "latest_filing_date": latest_filing_date,
                "latest_filing_report_date": latest_filing_report_date,
                "financials_period_end": financials_period_end,
                "financials_basis": financials_basis,
                "fundamentals": {
                    # TTM estrictamente None: get_financials() devuelve estado anual FY del 10-K.
                    "revenue_ttm": None,
                    "gross_profit_ttm": None,
                    "operating_income_ttm": None,
                    "ebitda_ttm": None,
                    "net_income_ttm": None,
                    "operating_cash_flow_ttm": None,
                    "capex_ttm": None,
                    "free_cash_flow_ttm": None,
                    "eps_ttm": None,
                    # FY verificado
                    "revenue_fy_latest": rev_fy,
                    "revenue_prev_fy": rev_prev,
                    "gross_profit_fy_latest": gross_profit_fy,
                    "operating_income_fy_latest": operating_income_fy,
                    "ebitda_fy_latest": ebitda_fy,
                    "net_income_fy_latest": ni_fy,
                    "net_income_prev_fy": ni_prev,
                    "operating_cash_flow_fy_latest": ocf_fy,
                    "capex_fy_latest": capex_fy,
                    "free_cash_flow_fy_latest": None,  # calculado en metrics.py
                    "eps_fy_latest": eps_fy,
                    # Balance
                    "cash_and_equivalents": cash,
                    "short_term_investments": st_inv,
                    "cash_and_st_investments": cash_and_st,
                    "short_term_debt": st_debt,
                    "long_term_debt": lt_debt,
                    "lease_liabilities": lease_liabilities,
                    "total_debt": total_debt,
                    "total_equity": total_equity,
                    "shares_diluted": shares_diluted,
                    "xbrl_tags_used": tags_used,
                },
                "error": None,
            }
            if self.cache is not None:
                self.cache.set(cache_key, result)
            return result
        except Exception as exc:
            return {
                "ok": False,
                "source": "edgar",
                "ticker": symbol,
                "reporting_currency": None,
                "filing_period": None,
                "latest_filing_form": None,
                "latest_filing_date": None,
                "latest_filing_report_date": None,
                "financials_period_end": None,
                "financials_basis": None,
                "fundamentals": {},
                "error": f"{type(exc).__name__}: {exc}",
            }
