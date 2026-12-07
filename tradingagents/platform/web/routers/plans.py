"""Trade plans query, cancel, and atomic budget swap REST endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tradingagents.platform.plan_service import PlanSwapError
from tradingagents.platform.web.deps import get_plan_service, serialize_dataclass

router = APIRouter(prefix="/api/v1/plans", tags=["plans"])


class PlanCancelBody(BaseModel):
    reason: str = ""


class PlanSwapBody(BaseModel):
    target_plan_id: int
    source_plan_id: int
    price_map: dict[str, str | float | int] | None = None


@router.get("")
def list_plans(
    request: Request,
    status: str | None = None,
    ticker: str | None = None,
    trade_date: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    svc = get_plan_service(request)
    try:
        items = svc.list_plans(status=status, ticker=ticker, trade_date=trade_date, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return [serialize_dataclass(p) for p in items]


@router.post("/{plan_id}/cancel")
def cancel_plan(plan_id: int, body: PlanCancelBody, request: Request) -> dict[str, Any]:
    svc = get_plan_service(request)
    try:
        plan = svc.cancel_plan(plan_id, reason=body.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(plan)


@router.post("/swap")
def swap_plans(body: PlanSwapBody, request: Request) -> dict[str, Any]:
    svc = get_plan_service(request)
    try:
        activated, cancelled = svc.swap_plans(
            target_plan_id=body.target_plan_id,
            source_plan_id=body.source_plan_id,
            price_map=body.price_map,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except PlanSwapError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {
        "activated": serialize_dataclass(activated),
        "cancelled": serialize_dataclass(cancelled),
    }
