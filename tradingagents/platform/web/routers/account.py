"""Account, config, equity curve, and cash flow REST endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from tradingagents.platform.account_service import AccountNotInitializedError
from tradingagents.platform.ledger import LedgerValidationError
from tradingagents.platform.web.deps import get_account_service, serialize_dataclass
from tradingagents.quant.models import PortfolioRiskConfig, StrategyConfig

router = APIRouter(prefix="/api/v1/account", tags=["account"])


class AccountInitBody(BaseModel):
    initial_cash: str | float | int
    name: str = "默认实盘账户"
    trade_date: str | None = None
    strategy: dict[str, Any] | None = None
    portfolio_risk: dict[str, Any] | None = None


class AccountConfigPatch(BaseModel):
    name: str | None = None
    strategy: dict[str, Any] | None = None
    portfolio_risk: dict[str, Any] | None = None


class CashFlowCreateBody(BaseModel):
    flow_type: str
    amount: str | float | int
    trade_date: str
    note: str = ""


class VoidBody(BaseModel):
    reason: str = Field(default="")


@router.get("")
def get_account(request: Request) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        summary = svc.get_account_summary()
    except AccountNotInitializedError:
        return {"initialized": False}
    except LedgerValidationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None
    data = serialize_dataclass(summary)
    data["initialized"] = True
    return data


@router.post("/init", status_code=201)
def init_account(body: AccountInitBody, request: Request) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        strat = StrategyConfig.model_validate(body.strategy) if body.strategy else None
        risk = PortfolioRiskConfig.model_validate(body.portfolio_risk) if body.portfolio_risk else None
        summary = svc.init_account(
            initial_cash=body.initial_cash,
            name=body.name,
            trade_date=body.trade_date,
            strategy_config=strat,
            portfolio_risk_config=risk,
        )
    except LedgerValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    data = serialize_dataclass(summary)
    data["initialized"] = True
    return data


@router.patch("/config")
def patch_account_config(body: AccountConfigPatch, request: Request) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        cur = svc.get_account_summary()
        strat = (
            StrategyConfig.model_validate({**cur.strategy_config.model_dump(), **body.strategy})
            if body.strategy
            else None
        )
        risk = (
            PortfolioRiskConfig.model_validate(
                {**cur.portfolio_risk_config.model_dump(), **body.portfolio_risk}
            )
            if body.portfolio_risk
            else None
        )
        updated = svc.update_account_config(
            name=body.name,
            strategy_config=strat,
            portfolio_risk_config=risk,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    data = serialize_dataclass(updated)
    data["initialized"] = True
    return data


@router.get("/equity-curve")
def get_equity_curve(request: Request) -> list[dict[str, Any]]:
    svc = get_account_service(request)
    try:
        snaps = svc.list_equity_snapshots()
    except AccountNotInitializedError:
        return []
    return [serialize_dataclass(s) for s in snaps]


@router.get("/cash-flows")
def list_cash_flows(request: Request, include_voided: bool = True) -> list[dict[str, Any]]:
    svc = get_account_service(request)
    try:
        svc.get_account_summary()
    except AccountNotInitializedError:
        return []
    return [serialize_dataclass(cf) for cf in svc.list_cash_flows(include_voided=include_voided)]


@router.post("/cash-flows", status_code=201)
def create_cash_flow(body: CashFlowCreateBody, request: Request) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        cf = svc.record_cash_flow(
            flow_type=body.flow_type,
            amount=body.amount,
            trade_date=body.trade_date,
            note=body.note,
        )
    except (LedgerValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(cf)


@router.post("/cash-flows/{flow_id}/void")
def void_cash_flow(flow_id: int, body: VoidBody, request: Request) -> dict[str, Any]:
    svc = get_account_service(request)
    try:
        cf = svc.void_cash_flow(flow_id, reason=body.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except (LedgerValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return serialize_dataclass(cf)
