"""Process-wide OCR engine cache.

Model weights load once per process. Each engine is guarded by its own lock
because neither OCR backend is documented as thread-safe, while FastAPI runs
synchronous endpoints on a thread pool.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

from ..core.config import get_settings

_engines: dict[str, object] = {}
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


CLOUD_ENGINES = ("gemini", "groq")


def usable_engines() -> dict[str, str]:
    """Engines the web application may use: online (Gemini, Groq) only.

    Local models are reserved for the test suite (ALLOW_LOCAL_ENGINES=true).
    """
    import os

    from ..perception.ocr_engine import available_engines

    engines = available_engines()
    if os.environ.get("ALLOW_LOCAL_ENGINES", "").lower() in ("1", "true", "yes"):
        return engines
    return {k: v for k, v in engines.items() if k in CLOUD_ENGINES}


def engine_key(name: str | None) -> str:
    engines = usable_engines()
    if not engines:
        from fastapi import HTTPException, status

        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "No online model is configured. Set GEMINI_API_KEY or GROQ_API_KEY in .env and restart the server.",
        )
    key = (name or "").lower()
    if key in engines:
        return key
    return next((k for k in CLOUD_ENGINES if k in engines), next(iter(engines)))


@contextmanager
def ocr_engine(name: str | None = None):
    """Yield a ready engine, holding its lock for the duration of use."""
    from ..perception.ocr_engine import build_engine

    key = engine_key(name)
    with _guard:
        if key not in _engines:
            _engines[key] = build_engine(key)
            _locks[key] = threading.Lock()
        engine, lock = _engines[key], _locks[key]
    if getattr(engine, "parallel_safe", False):
        yield engine          # online engines hold no local model state
        return
    with lock:
        yield engine
