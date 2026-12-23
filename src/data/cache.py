"""Caché JSON en disco con TTL configurable y escritura atómica local."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable


def sanitize_for_json(value: Any) -> Any:
    """Convierte `NaN`/`Infinity` en `None` recursivamente para JSON estricto."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    return value


def atomic_write_json(path: Path, data: Any) -> None:
    """Escribe un archivo JSON de forma atómica usando archivo temporal + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_data = sanitize_for_json(data)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(clean_data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class JsonDiskCache:
    """Caché clave-valor persistente en JSON con expiración por TTL."""

    def __init__(
        self,
        cache_dir: str | Path,
        default_ttl_seconds: int = 86400,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.default_ttl_seconds = default_ttl_seconds
        self._clock = clock or time.time
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for_key(self, key: str) -> Path:
        safe_prefix = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in key)[:40]
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{safe_prefix}_{digest}.json"

    def get(self, key: str, ttl_seconds: int | None = None) -> Any | None:
        """Devuelve el payload cacheado si existe y no ha expirado; en otro caso `None`."""
        path = self._path_for_key(key)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict) or "cached_at" not in raw or "payload" not in raw:
            return None
        cached_at = raw["cached_at"]
        if not isinstance(cached_at, (int, float)):
            return None
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if (self._clock() - float(cached_at)) > ttl:
            return None
        return raw["payload"]

    def set(self, key: str, payload: Any) -> Path:
        """Guarda un payload en disco de manera atómica."""
        path = self._path_for_key(key)
        envelope = {
            "key": key,
            "cached_at": float(self._clock()),
            "payload": sanitize_for_json(payload),
        }
        atomic_write_json(path, envelope)
        return path

    def delete(self, key: str) -> bool:
        """Elimina una entrada del caché si existe."""
        path = self._path_for_key(key)
        if path.exists():
            path.unlink(missing_ok=True)
            return True
        return False
