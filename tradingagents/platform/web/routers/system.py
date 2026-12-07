"""System health and online SQLite backup REST endpoints."""
from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tradingagents.platform.db import backup_db
from tradingagents.platform.web.deps import get_paths

router = APIRouter(prefix="/api/v1/system", tags=["system"])


class BackupBody(BaseModel):
    tag: str | None = None


@router.get("/health")
def system_health(request: Request) -> dict[str, Any]:
    paths = get_paths(request)
    static_dir = request.app.state.static_dir
    return {
        "status": "ok",
        "data_dir": str(paths.root),
        "db_path": str(paths.db_path),
        "web_dist_ready": bool(static_dir and (static_dir / "index.html").is_file()),
    }


@router.post("/backup")
def trigger_backup(request: Request, body: BackupBody | None = None) -> dict[str, Any]:
    paths = get_paths(request)
    try:
        backup_path = backup_db(
            paths.db_path,
            paths.backups_dir,
            tag=body.tag if body else None,
        )
    except (FileNotFoundError, ValueError, sqlite3.Error, OSError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None
    return {
        "backup_path": str(backup_path),
        "filename": backup_path.name,
    }
