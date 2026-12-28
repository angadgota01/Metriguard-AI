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
LOCAL_PRIORITY = ("local", "rapidocr")


def usable_engines() -> dict[str, str]:
    """Engines the web application may use: local ML first, Gemini/Groq as fallback.

    The standalone ``custom`` CNN stays internal to ``LocalHybridOcrEngine`` and
    is not shown in the web dropdown. Cloud engines are only offered when their
    API keys are configured, and can be forced off with ENABLE_CLOUD_ENGINES=false.
    """
    import os

    from ..perception.ocr_engine import available_engines

    engines = available_engines()
    disable_cloud = os.environ.get("ENABLE_CLOUD_ENGINES", "").strip().lower() in (
        "0", "false", "no", "off",
    )
    allowed = LOCAL_PRIORITY if disable_cloud else (*LOCAL_PRIORITY, *CLOUD_ENGINES)
    return {k: v for k, v in engines.items() if k in allowed}


def engine_key(name: str | None) -> str:
    engines = usable_engines()
    if not engines:
        from fastapi import HTTPException, status

        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "No OCR engine is configured. Train the local ML models or configure an API key.",
        )
    key = (name or "").strip().lower()
    if key in engines:
        return key
    for candidate in (*LOCAL_PRIORITY, *CLOUD_ENGINES):
        if candidate in engines:
            return candidate
    return next(iter(engines))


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
