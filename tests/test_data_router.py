"""Tests offline para `src/data/router.py`, `edgar_client.py` y `market_client.py`."""

from __future__ import annotations

import httpx
import pandas as pd

from src.data.edgar_client import _extract_by_exact_concept
from src.data.market_client import MarketClient, _normalize_sub_currency
from src.data.router import fetch_ticker_bundle


class _FakeEdgarClient:
    def __init__(self, response: dict) -> None:
        self.calls: list[str] = []
        self._response = response

    def fetch_company_fundamentals(self, ticker: str) -> dict:
        self.calls.append(ticker)
        return self._response


class _FakeMarketClient:
    def __init__(self, response: dict) -> None:
        self.calls: list[tuple[str, str]] = []
        self._response = response

    def fetch_market_data(self, ticker: str, asset_type: str) -> dict:
        self.calls.append((ticker, asset_type))
        return self._response


class _FakeMacroClient:
    def fetch_us_10y_yield(self) -> dict:
        return {
            "risk_free_rate_10y": 4.25,
            "risk_free_rate_as_of": "2026-12-22",
            "source": "fred_dgs10",
            "warning": None,
        }

    def fetch_rss_headlines(self, url: str, *, source_name=None, limit=5) -> list[dict]:
        return [{"title": "Macro headline", "source": source_name, "published_at": None, "url": url}]


def test_router_equity_us_keeps_edgar_pure_and_warns_on_reconciliation() -> None:
    edgar = _FakeEdgarClient(
        {
            "ok": True,
            "source": "edgar",
            "ticker": "MSFT",
            "reporting_currency": "USD",
            "filing_period": "10-Q 2026-09-30",
            "latest_filing_form": "10-Q",
            "latest_filing_date": "2026-10-28",
            "latest_filing_report_date": "2026-09-30",
            "financials_period_end": "2026-06-30",
            "financials_basis": "fy",
            "fundamentals": {
                "revenue_ttm": None,
                "revenue_fy_latest": 330.0,
                "total_debt": 56.8,
                "cash_and_st_investments": 76.8,
            },
            "error": None,
        }
    )
    market = _FakeMarketClient(
        {
            "ok": True,
            "ticker": "MSFT",
            "sources_used": ["yfinance"],
            "trading_currency": "USD",
            "reporting_currency": "USD",
            "market": {"current_price": 450.0},
            "fundamentals": {"revenue_ttm": 346.0, "total_debt": 133.9},
            "reconciliation": {"info_total_debt": 133.9, "bs_total_debt": 56.8},
            "etf_metrics": None,
            "headlines": [],
            "warnings": [],
            "error": None,
        }
    )

    bundle = fetch_ticker_bundle(
        "msft",
        "equity_us",
        edgar_client=edgar,
        market_client=market,
        macro_client=_FakeMacroClient(),
    )
    assert edgar.calls == ["MSFT"]
    assert bundle["sources_used"] == ["edgar", "yfinance", "fred_dgs10"]
    assert bundle["latest_filing_form"] == "10-Q"
    assert bundle["financials_period_end"] == "2026-06-30"
    assert bundle["financials_basis"] == "fy"
    # NO mezcla silenciosamente revenue_ttm de yfinance en el snapshot EDGAR FY.
    assert bundle["fundamentals"]["revenue_ttm"] is None
    assert bundle["fundamentals"]["revenue_fy_latest"] == 330.0
    # Discrepancia >10% en info_total_debt genera warning explícito.
    assert any("info_total_debt_vs_edgar_fy" in w for w in bundle["reconciliation_warnings"])


def test_edgar_exact_concept_avoids_current_vs_noncurrent_collision() -> None:
    df = pd.DataFrame(
        [
            {
                "concept": "us-gaap_LongTermDebtCurrent",
                "label": "Current portion of long-term debt",
                "dimension": False,
                "abstract": False,
                "2026-06-30": 9.227e9,
                "2025-06-30": 2.999e9,
            },
            {
                "concept": "us-gaap_LongTermDebtNoncurrent",
                "label": "Long-term debt",
                "dimension": False,
                "abstract": False,
                "2026-06-30": 31.067e9,
                "2025-06-30": 40.152e9,
            },
        ]
    )
    st, _, st_tag, _ = _extract_by_exact_concept(df, ("us-gaap_LongTermDebtCurrent",))
    lt, _, lt_tag, _ = _extract_by_exact_concept(df, ("us-gaap_LongTermDebtNoncurrent",))
    assert st == 9.227e9
    assert lt == 31.067e9
    assert st_tag == "us-gaap_LongTermDebtCurrent"
    assert lt_tag == "us-gaap_LongTermDebtNoncurrent"


def test_router_equity_intl_skips_edgar_with_warning() -> None:
    edgar = _FakeEdgarClient({"ok": True})
    market = _FakeMarketClient(
        {
            "ok": True,
            "ticker": "ITX.MC",
            "sources_used": ["yfinance"],
            "trading_currency": "EUR",
            "reporting_currency": "EUR",
            "financials_period_end": "2026-01-31",
            "financials_basis": "fy",
            "market": {"current_price": 50.0},
            "fundamentals": {"revenue_fy_latest": 38000.0},
            "reconciliation": {},
            "etf_metrics": None,
            "headlines": [],
            "warnings": [],
            "error": None,
        }
    )

    bundle = fetch_ticker_bundle(
        "ITX.MC",
        "equity_intl",
        edgar_client=edgar,
        market_client=market,
        macro_client=_FakeMacroClient(),
    )
    assert edgar.calls == []
    assert any("SEC EDGAR omitido" in w for w in bundle["warnings"])
    assert "edgar" not in bundle["sources_used"]
    assert bundle["financials_period_end"] == "2026-01-31"


def test_router_etf_skips_edgar_and_drops_fundamentals() -> None:
    edgar = _FakeEdgarClient({"ok": True})
    market = _FakeMarketClient(
        {
            "ok": True,
            "ticker": "CSPX.L",
            "sources_used": ["yfinance"],
            "trading_currency": "USD",
            "reporting_currency": None,
            "market": {"current_price": 620.0},
            "fundamentals": {},
            "reconciliation": {},
            "etf_metrics": {"expense_ratio_pct": 0.07, "aum": 100.0},
            "headlines": [],
            "warnings": [],
            "error": None,
        }
    )

    bundle = fetch_ticker_bundle(
        "CSPX.L",
        "etf",
        edgar_client=edgar,
        market_client=market,
        macro_client=_FakeMacroClient(),
    )
    assert edgar.calls == []
    assert bundle["fundamentals"] is None
    assert bundle["etf_metrics"]["expense_ratio_pct"] == 0.07
    assert bundle["currencies"]["fx_mismatch"] is False


def test_market_client_cashflow_dataframe_fallback_when_info_missing() -> None:
    class _FakeIntlTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.balance_sheet = pd.DataFrame(
                {pd.Timestamp("2026-01-31"): [5276.0, 5684.0, 6095.0]},
                index=["Cash And Cash Equivalents", "Other Short Term Investments", "Total Debt"],
            )
            self.cashflow = pd.DataFrame(
                {pd.Timestamp("2026-01-31"): [9232.0, -2712.0, 6520.0]},
                index=["Operating Cash Flow", "Capital Expenditure", "Free Cash Flow"],
            )
            self.quarterly_cashflow = pd.DataFrame()

        def get_info(self) -> dict:
            return {
                "currency": "EUR",
                "financialCurrency": "EUR",
                "currentPrice": 59.44,
                "totalRevenue": 42218.0,
                "netIncomeToCommon": 6580.0,
                "sharesOutstanding": 3115.0,
            }

        def history(self, period: str = "1y", auto_adjust: bool = False):
            return pd.DataFrame({"Close": [55.0 + i * 0.2 for i in range(25)]})

        def get_news(self) -> list:
            return []

    client = MarketClient(ticker_factory=_FakeIntlTicker)
    res = client.fetch_market_data("ITX.MC", "equity_intl")
    assert res["ok"] is True
    assert res["financials_basis"] == "fy"
    assert res["financials_period_end"] == "2026-01-31"
    fund = res["fundamentals"]
    assert fund["operating_cash_flow_ttm"] is None  # nunca etiquetar FY como TTM
    assert fund["operating_cash_flow_fy_latest"] == 9232.0
    assert fund["capex_fy_latest"] == 2712.0
    assert fund["free_cash_flow_fy_latest"] == 6520.0
    assert fund["cash_and_st_investments"] == 10960.0


def test_market_client_normalizes_gbx_london_end_to_end() -> None:
    class _FakeLondonTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.funds_data = None

        def get_info(self) -> dict:
            return {
                "currency": "GBX",
                "regularMarketPrice": 1250.0,
                "fiftyTwoWeekHigh": 1500.0,
                "fiftyTwoWeekLow": 1000.0,
                "netExpenseRatio": 0.12,
                "totalAssets": 500000000.0,
            }

        def history(self, period: str = "1y", auto_adjust: bool = False):
            return pd.DataFrame({"Close": [1200.0, 1250.0]})

        def get_news(self) -> list:
            return []

    client = MarketClient(ticker_factory=_FakeLondonTicker)
    res = client.fetch_market_data("VWRL.L", "etf")
    assert res["trading_currency"] == "GBP"
    assert res["market"]["current_price"] == 12.5
    assert res["market"]["high_52w"] == 15.0
    assert res["market"]["low_52w"] == 10.0
    assert any("GBX normalizada a GBP" in w for w in res["warnings"])


def test_market_client_retries_429_and_uses_fmp_fallback() -> None:
    attempts = [0]
    sleeps: list[float] = []

    class _RateLimitedTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def get_info(self) -> dict:
            attempts[0] += 1
            raise RuntimeError("HTTP 429 Too Many Requests")

    def fake_http_get(url: str, params: dict, timeout: float) -> httpx.Response:
        if "financialmodelingprep.com" in url:
            return httpx.Response(
                200,
                json=[{"price": 123.45, "marketCap": 5000000, "yearHigh": 140.0, "yearLow": 90.0}],
                request=httpx.Request("GET", url),
            )
        return httpx.Response(404, request=httpx.Request("GET", url))

    client = MarketClient(
        api_keys={"FMP_API_KEY": "dummy-test-key"},
        max_retries=2,
        base_backoff_seconds=0.01,
        sleep_fn=sleeps.append,
        ticker_factory=_RateLimitedTicker,
        http_get=fake_http_get,
    )
    res = client.fetch_market_data("TEST", "equity_us")
    assert attempts[0] == 3
    assert len(sleeps) == 2
    assert res["ok"] is True
    assert res["sources_used"] == ["fmp"]
    assert res["market"]["current_price"] == 123.45
    assert any("429" in w for w in res["warnings"])


def test_normalize_gbp_pence_to_pounds() -> None:
    ccy, price, high, low, eps, eps_f, flag = _normalize_sub_currency(
        "GBp", 1250.0, 1500.0, 1000.0, 50.0, 60.0
    )
    assert flag is True
    assert ccy == "GBP"
    assert price == 12.5
    assert high == 15.0
    assert low == 10.0
    assert eps == 0.5
    assert eps_f == 0.6
