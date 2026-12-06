"""Initial state construction and graph invocation args for the 4-node quant pipeline."""
from __future__ import annotations

from typing import Any

from tradingagents.quant.models import PositionState


class Propagator:
    """负责量化工作流初始状态的构建与图参数组装。"""

    def __init__(self, max_recur_limit: int = 100):
        self.max_recur_limit = max_recur_limit

    def create_initial_state(
        self,
        ticker: str,
        trade_date: str,
        *,
        capital: float = 100_000.0,
        available_cash: float | None = None,
        portfolio_context: str = "",
        position_state: PositionState | None = None,
        use_llm: bool = False,
        market_bundle: dict[str, Any] | None = None,
        is_st: bool | None = None,
        historical_mode: bool = False,
    ) -> dict[str, Any]:
        """创建 4 节点量化图初始状态。"""
        norm_ticker = ticker.strip().upper()
        cash = float(available_cash) if available_cash is not None else float(capital)
        state: dict[str, Any] = {
            "ticker": norm_ticker,
            "trade_date": str(trade_date),
            "capital": float(capital),
            "available_cash": cash,
            "portfolio_context": portfolio_context,
            "position_state": position_state or PositionState(ticker=norm_ticker),
            "use_llm": bool(use_llm),
            "historical_mode": bool(historical_mode),
            "is_st": is_st,
            "company_name": "",
            "industry": "",
            "index_symbol": "",
            "quant_draft": None,
            "event_assessment": None,
            "trade_signal": None,
        }
        if market_bundle is not None:
            state["market_bundle"] = market_bundle
        return state

    def get_graph_args(self, callbacks: list | None = None) -> dict[str, Any]:
        """生成调用 LangGraph 图的参数。"""
        config: dict[str, Any] = {"recursion_limit": self.max_recur_limit}
        if callbacks:
            config["callbacks"] = callbacks
        return {
            "stream_mode": "values",
            "config": config,
        }
