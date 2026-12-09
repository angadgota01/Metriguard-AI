"""FastAPI application: the REST API plus the compiled web client.

Run with ``python -m metriguard.api`` (see ``__main__``) or
``uvicorn metriguard.api.app:app``. The React client in ``web/`` is built to
``web/dist`` and served from the same origin, so the session cookie needs no
CORS configuration in production. During frontend development Vite proxies
``/api`` to this server.
"""

from __future__ import annotations

import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from ..core.config import ROOT_DIR, get_settings
from ..core.database import init_db
from .routes import admin, auth, data, inspections, insights, reports, violations

logger = logging.getLogger(__name__)

WEB_DIST = Path(os.environ.get("WEB_DIST", ROOT_DIR / "web" / "dist"))


def _session_secret() -> str:
    """SESSION_SECRET from the environment, else a per-installation random key."""
    env = os.environ.get("SESSION_SECRET", "").strip()
    if env:
        return env
    path = ROOT_DIR / "data" / ".session_secret"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(secrets.token_urlsafe(48), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="MetriGuard API",
        version="2.0.0",
        description="Legal Metrology (Packaged Commodities) Rules, 2011 label compliance screening.",
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(
        SessionMiddleware,
        secret_key=_session_secret(),
        session_cookie="metriguard_session",
        max_age=60 * 60 * 12,
        same_site="lax",
        https_only=settings.app_env.lower() in ("production", "prod"),
    )

    api = APIRouter(prefix="/api")
    for module in (auth, inspections, violations, reports, insights, data, admin):
        api.include_router(module.router)

    @api.get("/health", tags=["meta"])
    def health() -> dict:
        return {"status": "ok"}

    app.include_router(api)

    @app.exception_handler(ValueError)
    async def value_error(_request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    if WEB_DIST.is_dir():
        assets = WEB_DIST / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")
        index = WEB_DIST / "index.html"

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                return JSONResponse({"detail": "Not found"}, status_code=404)
            candidate = (WEB_DIST / path).resolve()
            if path and candidate.is_file() and WEB_DIST.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(index, headers={"Cache-Control": "no-cache"})
    else:
        @app.get("/", include_in_schema=False)
        def no_client():
            return JSONResponse({
                "detail": "Web client not built. Run `npm install && npm run build` in web/, "
                          "or use `npm run dev` for development. API docs: /api/docs",
            })

    return app


app = create_app()
