"""Scan trigger and scan run history REST endpoints (sync def for threadpool execution)."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tradingagents.default_config import build_default_config
from tradingagents.llm_clients import create_tier_client
from tradingagents.platform.scanner import EODScanner, ScanAlreadyRunningError
from tradingagents.platform.web.deps import get_paths, serialize_dataclass

router = APIRouter(prefix="/api/v1/scans", tags=["scans"])


class ScanRunBody(BaseModel):
    trade_date: str | None = None
    use_llm: bool = False


def _build_scanner(request: Request, *, use_llm: bool) -> EODScanner:
    paths = get_paths(request)
    factory = getattr(request.app.state, "scanner_factory", None)
    if factory is not None:
        return factory(paths, use_llm)
    llm_instance = None
    llm_model = "default"
    if use_llm:
        try:
            cfg = build_default_config()
            llm_instance = create_tier_client(cfg, "quick").get_llm()
            llm_model = str(cfg.get("quick_think_llm") or "default")
        except Exception:
            # Fail-Closed: leave llm=None so AnnouncementStore emits EventRiskLevel.UNAVAILABLE
            llm_instance = None
            llm_model = "unavailable"
    return EODScanner(
        paths.db_path,
        cache_dir=paths.market_cache_dir,
        llm=llm_instance,
        llm_model=llm_model,
    )


@router.post("/run")
def run_scan(body: ScanRunBody, request: Request) -> dict[str, Any]:
    day = body.trade_date or datetime.now().strftime("%Y-%m-%d")
    try:
        scanner = _build_scanner(request, use_llm=body.use_llm)
        run = scanner.run_scan(trade_date=day, trigger_source="WEB", use_llm=body.use_llm)
    except ScanAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(run)


@router.get("")
def list_scans(request: Request, limit: int = 50) -> list[dict[str, Any]]:
    scanner = EODScanner(get_paths(request).db_path)
    return [serialize_dataclass(r) for r in scanner.list_scans(limit=limit)]


@router.get("/{scan_id}")
def get_scan(scan_id: int, request: Request) -> dict[str, Any]:
    scanner = EODScanner(get_paths(request).db_path)
    try:
        return serialize_dataclass(scanner.get_scan(scan_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
