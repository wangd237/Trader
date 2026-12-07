"""Stock K-line analysis, manual Fail-Closed LLM screening, and execution ATR stop estimation routes."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tradingagents.dataflows.errors import VendorError
from tradingagents.platform.analysis_service import AnalysisService
from tradingagents.platform.web.deps import get_paths

router = APIRouter(prefix="/api/v1", tags=["analysis"])


class ManualLLMEventBody(BaseModel):
    trade_date: str | None = None


class EstimateStopsBody(BaseModel):
    ticker: str
    trade_date: str
    entry_price: float


def _build_analysis_service(request: Request) -> AnalysisService:
    paths = get_paths(request)
    factory = getattr(request.app.state, "analysis_service_factory", None)
    if factory is not None:
        return factory(paths)
    return AnalysisService(paths.db_path, cache_dir=paths.market_cache_dir)


@router.get("/analysis/{ticker}")
def get_stock_analysis(
    ticker: str,
    request: Request,
    trade_date: str | None = None,
    lookback_bars: int = 120,
    capital: float | None = None,
) -> dict[str, Any]:
    svc = _build_analysis_service(request)
    try:
        return svc.get_stock_analysis(
            ticker,
            trade_date=trade_date,
            lookback_bars=lookback_bars,
            capital=capital,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except (VendorError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


@router.post("/analysis/{ticker}/llm-event")
def trigger_llm_event(
    ticker: str,
    body: ManualLLMEventBody,
    request: Request,
) -> dict[str, Any]:
    svc = _build_analysis_service(request)
    try:
        assessment = svc.trigger_manual_llm_event(ticker, trade_date=body.trade_date)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return assessment.model_dump(mode="json")


@router.post("/executions/estimate-stops")
def estimate_execution_stops(body: EstimateStopsBody, request: Request) -> dict[str, Any]:
    svc = _build_analysis_service(request)
    try:
        return svc.estimate_stops(
            ticker=body.ticker,
            trade_date=body.trade_date,
            entry_price=body.entry_price,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Market data unavailable for stop estimation (manual entry unaffected): {exc}",
        ) from None
