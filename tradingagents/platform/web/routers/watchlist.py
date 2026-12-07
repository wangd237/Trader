"""Watchlist CRUD REST endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tradingagents.platform.web.deps import get_watchlist_service, serialize_dataclass
from tradingagents.quant.ashare_rules import normalize_ashare_ticker

router = APIRouter(prefix="/api/v1/watchlist", tags=["watchlist"])


class WatchlistCreateBody(BaseModel):
    ticker: str
    name: str = ""
    group_name: str = "默认分组"
    industry: str | None = None
    notes: str = ""
    fetch_profile: bool = True


class WatchlistPatchBody(BaseModel):
    name: str | None = None
    group_name: str | None = None
    industry: str | None = None
    notes: str | None = None
    is_active: bool | None = None


@router.get("")
def list_watchlist(
    request: Request,
    group_name: str | None = None,
    active_only: bool = True,
) -> list[dict[str, Any]]:
    svc = get_watchlist_service(request)
    return [
        serialize_dataclass(item)
        for item in svc.list_items(group_name=group_name, active_only=active_only)
    ]


@router.post("", status_code=201)
def add_watchlist_item(body: WatchlistCreateBody, request: Request) -> dict[str, Any]:
    svc = get_watchlist_service(request)
    try:
        item = svc.add_item(
            body.ticker,
            name=body.name,
            group_name=body.group_name,
            industry=body.industry,
            notes=body.notes,
            fetch_profile=body.fetch_profile,
        )
    except ValueError as exc:
        status_code = 409 if "already" in str(exc).lower() else 422
        raise HTTPException(status_code=status_code, detail=str(exc)) from None
    return serialize_dataclass(item)


@router.patch("/{ticker}")
def update_watchlist_item(
    ticker: str, body: WatchlistPatchBody, request: Request
) -> dict[str, Any]:
    svc = get_watchlist_service(request)
    try:
        item = svc.update_item(
            ticker,
            name=body.name,
            group_name=body.group_name,
            industry=body.industry,
            notes=body.notes,
            is_active=body.is_active,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(item)


@router.delete("/{ticker}")
def delete_watchlist_item(ticker: str, request: Request) -> dict[str, Any]:
    svc = get_watchlist_service(request)
    try:
        svc.remove_item(ticker)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return {"removed": normalize_ashare_ticker(ticker)}
