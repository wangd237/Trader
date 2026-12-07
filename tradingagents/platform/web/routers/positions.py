"""Positions, executions, and corporate actions REST endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tradingagents.platform.account_service import AccountNotInitializedError
from tradingagents.platform.ledger import LedgerValidationError
from tradingagents.platform.web.deps import get_account_service, serialize_dataclass

router = APIRouter(prefix="/api/v1", tags=["positions"])


class RiskLevelsPatch(BaseModel):
    current_stop_loss: str | float | int | None = None
    tp1: str | float | int | None = None
    tp2: str | float | int | None = None
    highest_since_entry: str | float | int | None = None
    tp1_hit: bool | None = None


class ExecutionCreateBody(BaseModel):
    ticker: str
    direction: str
    shares: int
    price: str | float | int
    trade_date: str
    executed_at: str | None = None
    commission: str | float | int | None = None
    stamp_duty: str | float | int | None = None
    transfer_fee: str | float | int | None = None
    other_fee: str | float | int | None = None
    total_fee: str | float | int | None = None
    plan_id: int | None = None
    init_stop_loss: str | float | int | None = None
    init_tp1: str | float | int | None = None
    init_tp2: str | float | int | None = None
    note: str = ""


class CorporateActionCreateBody(BaseModel):
    ticker: str
    ex_date: str
    action_type: str
    cash_amount: str | float | int = "0.00"
    share_delta: int = 0
    note: str = ""


class VoidReasonBody(BaseModel):
    reason: str = ""


@router.get("/positions")
def list_positions(request: Request, as_of: str | None = None) -> list[dict[str, Any]]:
    svc = get_account_service(request)
    try:
        items = svc.list_positions(as_of_date=as_of)
    except AccountNotInitializedError:
        return []
    except (LedgerValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return [serialize_dataclass(p) for p in items]


@router.patch("/positions/{ticker}/risk-levels")
def patch_position_risk_levels(
    ticker: str, body: RiskLevelsPatch, request: Request
) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        pos = svc.update_position_risk_levels(
            ticker,
            current_stop_loss=body.current_stop_loss,
            tp1=body.tp1,
            tp2=body.tp2,
            highest_since_entry=body.highest_since_entry,
            tp1_hit=body.tp1_hit,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except (LedgerValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(pos)


@router.get("/executions")
def list_executions(
    request: Request, ticker: str | None = None, include_voided: bool = True
) -> list[dict[str, Any]]:
    svc = get_account_service(request)
    try:
        svc.get_account_summary()
    except AccountNotInitializedError:
        return []
    return [
        serialize_dataclass(e)
        for e in svc.list_executions(ticker=ticker, include_voided=include_voided)
    ]


@router.post("/executions", status_code=201)
def create_execution(body: ExecutionCreateBody, request: Request) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        rec = svc.record_execution(
            ticker=body.ticker,
            direction=body.direction,
            shares=body.shares,
            price=body.price,
            trade_date=body.trade_date,
            executed_at=body.executed_at,
            commission=body.commission,
            stamp_duty=body.stamp_duty,
            transfer_fee=body.transfer_fee,
            other_fee=body.other_fee,
            total_fee=body.total_fee,
            plan_id=body.plan_id,
            init_stop_loss=body.init_stop_loss,
            init_tp1=body.init_tp1,
            init_tp2=body.init_tp2,
            note=body.note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except (LedgerValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(rec)


@router.post("/executions/{exec_id}/void")
def void_execution(exec_id: int, body: VoidReasonBody, request: Request) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        rec = svc.void_execution(exec_id, reason=body.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except (LedgerValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(rec)


@router.get("/corporate-actions")
def list_corporate_actions(request: Request, include_voided: bool = True) -> list[dict[str, Any]]:
    svc = get_account_service(request)
    try:
        svc.get_account_summary()
    except AccountNotInitializedError:
        return []
    return [
        serialize_dataclass(ca)
        for ca in svc.list_corporate_actions(include_voided=include_voided)
    ]


@router.post("/corporate-actions", status_code=201)
def create_corporate_action(body: CorporateActionCreateBody, request: Request) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        ca = svc.record_corporate_action(
            ticker=body.ticker,
            ex_date=body.ex_date,
            action_type=body.action_type,
            cash_amount=body.cash_amount,
            share_delta=body.share_delta,
            note=body.note,
        )
    except (LedgerValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(ca)


@router.post("/corporate-actions/{action_id}/void")
def void_corporate_action(action_id: int, body: VoidReasonBody, request: Request) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        ca = svc.void_corporate_action(action_id, reason=body.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except (LedgerValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(ca)
