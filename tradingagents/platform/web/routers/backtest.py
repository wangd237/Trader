"""Single-stock daily bar-level backtest REST endpoint (sync def for threadpool execution)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tradingagents.backtest import run_backtest
from tradingagents.dataflows.errors import VendorError
from tradingagents.platform.web.deps import get_paths
from tradingagents.quant.ashare_rules import normalize_ashare_ticker
from tradingagents.quant.models import StrategyConfig

router = APIRouter(prefix="/api/v1/backtest", tags=["backtest"])


class BacktestRunBody(BaseModel):
    ticker: str
    start_date: str
    end_date: str
    initial_capital: float = 100_000.0
    strategy: dict[str, Any] | None = None


@router.post("/run")
def execute_backtest(body: BacktestRunBody, request: Request) -> dict[str, Any]:
    paths = get_paths(request)
    try:
        ticker = normalize_ashare_ticker(body.ticker)
        cfg = StrategyConfig.model_validate(body.strategy) if body.strategy else StrategyConfig()
        data_loader = getattr(request.app.state, "backtest_data_loader", None)
        stock_df = None
        index_df = None
        if data_loader is not None:
            stock_df, index_df = data_loader(
                ticker, body.start_date, body.end_date, cache_dir=paths.market_cache_dir
            )
        report = run_backtest(
            ticker,
            body.start_date,
            body.end_date,
            initial_capital=body.initial_capital,
            config=cfg,
            use_llm=False,
            cache_dir=paths.market_cache_dir,
            stock_df=stock_df,
            index_df=index_df,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except (VendorError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    return report.model_dump(mode="json")
