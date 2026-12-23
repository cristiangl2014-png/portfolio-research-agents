"""Tests offline para `src/data/cache.py`."""

from __future__ import annotations

import json
import math
from pathlib import Path

from src.data.cache import JsonDiskCache, atomic_write_json, sanitize_for_json


def test_sanitize_for_json_replaces_non_finite() -> None:
    payload = {"a": 1.5, "b": float("nan"), "c": float("inf"), "d": [float("-inf"), 0.0]}
    clean = sanitize_for_json(payload)
    assert clean == {"a": 1.5, "b": None, "c": None, "d": [None, 0.0]}


def test_cache_set_get_and_ttl_expiry(tmp_path: Path) -> None:
    now = [1000.0]
    cache = JsonDiskCache(tmp_path, default_ttl_seconds=60, clock=lambda: now[0])

    assert cache.get("market_equity_intl_ITX.MC") is None
    cache.set("market_equity_intl_ITX.MC", {"price": 50.25, "bad": math.nan})

    # Dentro del TTL
    now[0] = 1059.0
    got = cache.get("market_equity_intl_ITX.MC")
    assert got == {"price": 50.25, "bad": None}

    # Expirado
    now[0] = 1061.0
    assert cache.get("market_equity_intl_ITX.MC") is None


def test_cache_handles_corrupt_json_gracefully(tmp_path: Path) -> None:
    cache = JsonDiskCache(tmp_path, default_ttl_seconds=60)
    path = cache._path_for_key("broken_key")
    path.write_text("{not valid json", encoding="utf-8")
    assert cache.get("broken_key") is None


def test_cache_delete_and_atomic_write(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "sample.json"
    atomic_write_json(target, {"x": None, "y": 42})
    assert json.loads(target.read_text(encoding="utf-8")) == {"x": None, "y": 42}

    cache = JsonDiskCache(tmp_path)
    cache.set("k1", {"ok": True})
    assert cache.delete("k1") is True
    assert cache.get("k1") is None
    assert cache.delete("k1") is False
