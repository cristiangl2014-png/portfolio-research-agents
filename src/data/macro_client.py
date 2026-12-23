"""Cliente macroeconómico (FRED `DGS10` público) y lectura básica RSS opcional."""

from __future__ import annotations

import csv
import io
import math
import xml.etree.ElementTree as ET
from typing import Any, Callable

import httpx

from src.data.cache import JsonDiskCache

FRED_DGS10_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"


def _parse_dgs10_csv(csv_text: str) -> tuple[float | None, str | None]:
    """Parsea el CSV público de FRED `DGS10`, ignorando valores `.` o no finitos."""
    reader = csv.reader(io.StringIO(csv_text))
    header = next(reader, None)
    if not header or len(header) < 2:
        return None, None
    last_rate: float | None = None
    last_date: str | None = None
    for row in reader:
        if len(row) < 2:
            continue
        date_str = row[0].strip()
        val_str = row[1].strip()
        if not val_str or val_str == ".":
            continue
        try:
            rate = float(val_str)
        except ValueError:
            continue
        if math.isfinite(rate):
            last_rate = rate
            last_date = date_str
    return last_rate, last_date


def _parse_rss_xml(xml_text: str, *, source_name: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
    """Extrae titulares básicos de feeds RSS 2.0 o Atom sin dependencias externas."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    headlines: list[dict[str, Any]] = []
    # RSS 2.0 <item>
    items = root.findall(".//item")
    for item in items:
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        link = (item.findtext("link") or "").strip() or None
        pub_date = (item.findtext("pubDate") or "").strip() or None
        headlines.append(
            {
                "title": title,
                "source": source_name,
                "published_at": pub_date,
                "url": link,
            }
        )
        if len(headlines) >= limit:
            return headlines

    # Atom <entry> fallback
    if not headlines:
        atom_ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall(".//atom:entry", atom_ns) or root.findall(".//entry")
        for entry in entries:
            title_el = entry.find("atom:title", atom_ns)
            if title_el is None:
                title_el = entry.find("title")
            title = (title_el.text or "").strip() if title_el is not None else ""
            if not title:
                continue
            link_el = entry.find("atom:link", atom_ns)
            if link_el is None:
                link_el = entry.find("link")
            link = link_el.attrib.get("href") if link_el is not None else None
            upd_el = entry.find("atom:updated", atom_ns)
            if upd_el is None:
                upd_el = entry.find("updated")
            pub_date = (upd_el.text or "").strip() if upd_el is not None else None
            headlines.append(
                {
                    "title": title,
                    "source": source_name,
                    "published_at": pub_date,
                    "url": link,
                }
            )
            if len(headlines) >= limit:
                break
    return headlines


class MacroClient:
    """Obtiene tasa libre de riesgo US 10Y (`DGS10`) y titulares RSS opcionales."""

    def __init__(
        self,
        *,
        cache: JsonDiskCache | None = None,
        cache_ttl_seconds: int = 12 * 3600,
        timeout: float = 15.0,
        http_get: Callable[[str, float], httpx.Response] | None = None,
    ) -> None:
        self.cache = cache
        self.cache_ttl_seconds = cache_ttl_seconds
        self.timeout = timeout
        self._http_get = http_get

    def _get(self, url: str) -> httpx.Response:
        if self._http_get is not None:
            return self._http_get(url, self.timeout)
        with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
            return client.get(url)

    def fetch_us_10y_yield(self) -> dict[str, Any]:
        """Devuelve el rendimiento del bono EE. UU. a 10 años en % (o `None` ante fallo)."""
        cache_key = "macro_fred_dgs10"
        if self.cache is not None:
            cached = self.cache.get(cache_key, ttl_seconds=self.cache_ttl_seconds)
            if isinstance(cached, dict):
                return cached

        try:
            resp = self._get(FRED_DGS10_CSV_URL)
            if resp.status_code != 200:
                return {
                    "risk_free_rate_10y": None,
                    "risk_free_rate_as_of": None,
                    "source": "fred_dgs10",
                    "warning": f"FRED DGS10 HTTP {resp.status_code}",
                }
            rate, as_of = _parse_dgs10_csv(resp.text)
            if rate is None:
                return {
                    "risk_free_rate_10y": None,
                    "risk_free_rate_as_of": None,
                    "source": "fred_dgs10",
                    "warning": "FRED DGS10 CSV sin observaciones numéricas válidas",
                }
            result = {
                "risk_free_rate_10y": rate,
                "risk_free_rate_as_of": as_of,
                "source": "fred_dgs10",
                "warning": None,
            }
            if self.cache is not None:
                self.cache.set(cache_key, result)
            return result
        except Exception as exc:
            return {
                "risk_free_rate_10y": None,
                "risk_free_rate_as_of": None,
                "source": "fred_dgs10",
                "warning": f"Error consultando FRED DGS10: {type(exc).__name__}: {exc}",
            }

    def fetch_rss_headlines(
        self,
        url: str,
        *,
        source_name: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Obtiene titulares desde un feed RSS/Atom. Fallo -> lista vacía, nunca crash."""
        try:
            resp = self._get(url)
            if resp.status_code != 200:
                return []
            return _parse_rss_xml(resp.text, source_name=source_name, limit=limit)
        except Exception:
            return []
