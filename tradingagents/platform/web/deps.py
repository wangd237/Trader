"""Shared FastAPI dependencies and serialization helpers for platform web routers."""
from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal
from typing import Any

from fastapi import Request

from tradingagents.platform.account_service import AccountService
from tradingagents.platform.announcement_store import AnnouncementStore
from tradingagents.platform.paths import PlatformPaths
from tradingagents.platform.plan_service import PlanService
from tradingagents.platform.watchlist_service import WatchlistService


def serialize_dataclass(obj: Any) -> dict[str, Any]:
    """Convert a dataclass tree to JSON-safe dict preserving Decimal strings accurately."""
    def _convert(val: Any) -> Any:
        if isinstance(val, Decimal):
            return str(val)
        if hasattr(val, "model_dump"):
            return val.model_dump(mode="json")
        if isinstance(val, dict):
            return {k: _convert(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_convert(v) for v in val]
        return val

    return _convert(asdict(obj))


def get_paths(request: Request) -> PlatformPaths:
    return request.app.state.paths


def get_account_service(request: Request) -> AccountService:
    return AccountService(get_paths(request).db_path)


def get_watchlist_service(request: Request) -> WatchlistService:
    loader = getattr(request.app.state, "profile_loader", None)
    if loader is None:
        from tradingagents.dataflows.vendors.ashare import load_security_profile

        loader = load_security_profile
    return WatchlistService(get_paths(request).db_path, profile_loader=loader)


def get_plan_service(request: Request) -> PlanService:
    return PlanService(get_paths(request).db_path)


def get_announcement_store(request: Request) -> AnnouncementStore:
    return AnnouncementStore(get_paths(request).db_path)
