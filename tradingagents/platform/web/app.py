"""FastAPI application factory with Fail-Fast lifespan, migrations, and conditional SPA hosting."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from tradingagents.platform.db import migrate_db
from tradingagents.platform.paths import resolve_platform_paths
from tradingagents.platform.scanner import cleanup_stale_scans
from tradingagents.platform.web.routers import (
    account,
    analysis,
    backtest,
    plans,
    positions,
    scan,
    system,
    watchlist,
)

_DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[3] / "web" / "dist"


def create_app(
    *,
    data_dir: str | Path | None = None,
    static_dir: str | Path | None = None,
    profile_loader: Any = None,
    scanner_factory: Any = None,
    analysis_service_factory: Any = None,
    backtest_data_loader: Any = None,
) -> FastAPI:
    """Create the local Trader personal platform FastAPI application."""
    resolved_static = Path(static_dir) if static_dir is not None else _DEFAULT_STATIC_DIR

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        paths = resolve_platform_paths(explicit_dir=data_dir)
        migrate_db(paths.db_path, backups_dir=paths.backups_dir)
        cleanup_stale_scans(paths.db_path)
        app.state.paths = paths
        app.state.static_dir = resolved_static
        app.state.profile_loader = profile_loader
        app.state.scanner_factory = scanner_factory
        app.state.analysis_service_factory = analysis_service_factory
        app.state.backtest_data_loader = backtest_data_loader
        yield

    app = FastAPI(
        title="Trader Personal Quant Platform",
        version="0.7.0",
        lifespan=lifespan,
    )
    app.state.static_dir = resolved_static
    app.state.profile_loader = profile_loader
    app.state.scanner_factory = scanner_factory
    app.state.analysis_service_factory = analysis_service_factory
    app.state.backtest_data_loader = backtest_data_loader

    app.include_router(account.router)
    app.include_router(positions.router)
    app.include_router(watchlist.router)
    app.include_router(scan.router)
    app.include_router(plans.router)
    app.include_router(analysis.router)
    app.include_router(backtest.router)
    app.include_router(system.router)

    index_file = resolved_static / "index.html"
    assets_dir = resolved_static / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        if index_file.is_file():
            candidate = (resolved_static / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and candidate.is_relative_to(resolved_static.resolve())
            ):
                return FileResponse(candidate)
            return FileResponse(index_file)
        return HTMLResponse(
            content=(
                "<html><body><h2>Trader Platform API is running</h2>"
                "<p>Frontend build not found at <code>web/dist/</code>. "
                "Build with <code>cd web && npm install && npm run build</code> "
                "or access API docs at <a href='/docs'>/docs</a>.</p></body></html>"
            ),
            status_code=200,
        )

    return app
