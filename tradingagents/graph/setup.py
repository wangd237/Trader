"""Minimal 4-node LangGraph setup: MarketData -> (QuantSignal || EventCatalyst) -> RiskGate."""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from langgraph.graph import END, START, StateGraph

from tradingagents.agents.state import AgentState
from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.vendors import ashare
from tradingagents.quant.event_filter import assess_events
from tradingagents.quant.models import PositionState, StrategyConfig
from tradingagents.quant.risk_gate import apply_risk_gate
from tradingagents.quant.signal_engine import evaluate_quant_signal

logger = logging.getLogger(__name__)


class GraphSetup:
    """构建 4 节点确定性 A 股量化交易信号工作流。"""

    def __init__(
        self,
        *,
        strategy_config: StrategyConfig | None = None,
        cache_dir: str | None = None,
        llm: Any = None,
    ):
        self.strategy_config = strategy_config or StrategyConfig()
        self.cache_dir = cache_dir
        self.llm = llm

    def _market_data_node(self, state: AgentState) -> dict[str, Any]:
        ticker = state["ticker"].strip().upper()
        trade_date = state["trade_date"]
        index_symbol = ashare.resolve_index_for_ashare(ticker)
        bundle = dict(state.get("market_bundle") or {})

        if "stock_df" not in bundle or "index_df" not in bundle:
            end_ts = pd.Timestamp(trade_date)
            warmup_days = max(240, self.strategy_config.warmup_days * 2)
            warmup_start = (end_ts - pd.Timedelta(days=warmup_days)).strftime("%Y-%m-%d")
            if "stock_df" not in bundle:
                bundle["stock_df"] = ashare.load_dual_ohlcv(
                    ticker, warmup_start, trade_date, cache_dir=self.cache_dir
                )
            if "index_df" not in bundle:
                bundle["index_df"] = ashare.load_index_ohlcv(
                    index_symbol, warmup_start, trade_date, cache_dir=self.cache_dir
                )

        is_st = state.get("is_st")
        company_name = state.get("company_name", "")
        industry = state.get("industry", "")
        if is_st is None and not state.get("historical_mode", False):
            try:
                profile = ashare.load_security_profile(ticker)
                is_st = bool(profile.get("is_st"))
                company_name = str(profile.get("company_name", ""))
                industry = str(profile.get("industry", ""))
            except (VendorUnavailableError, NoMarketDataError, ValueError) as exc:
                logger.warning("Failed to load live security profile for %s: %s", ticker, exc)
                is_st = None

        return {
            "index_symbol": index_symbol,
            "market_bundle": bundle,
            "is_st": is_st,
            "company_name": company_name,
            "industry": industry,
        }

    def _quant_signal_node(self, state: AgentState) -> dict[str, Any]:
        bundle = state["market_bundle"]
        draft = evaluate_quant_signal(
            bundle["stock_df"],
            bundle["index_df"],
            ticker=state["ticker"],
            index_symbol=state["index_symbol"],
            trade_date=state["trade_date"],
            config=self.strategy_config,
            is_st=bool(state.get("is_st")),
        )
        return {"quant_draft": draft}

    def _event_catalyst_node(self, state: AgentState) -> dict[str, Any]:
        bundle = state.get("market_bundle") or {}
        use_llm = bool(state.get("use_llm", False))
        preloaded = bundle.get("announcements")
        fetcher = None
        if preloaded is None and (use_llm or self.strategy_config.enable_announcement_filter):
            fetcher = ashare.load_announcements

        assessment = assess_events(
            ticker=state["ticker"],
            trade_date=state["trade_date"],
            announcements=preloaded,
            fetcher=fetcher,
            use_llm=use_llm,
            llm=self.llm,
            config=self.strategy_config,
        )
        return {"event_assessment": assessment}

    def _risk_gate_node(self, state: AgentState) -> dict[str, Any]:
        draft = state["quant_draft"]
        event = state["event_assessment"]
        assert draft is not None and event is not None

        pos = state.get("position_state") or PositionState(ticker=draft.ticker)
        avail_cash = float(state.get("available_cash", self.strategy_config.default_capital))
        capital = state.get("capital")
        if pos.shares > 0 and capital is None:
            total_equity = avail_cash + pos.shares * draft.raw_close
        else:
            total_equity = float(capital) if capital is not None else avail_cash

        signal = apply_risk_gate(
            draft,
            event,
            position=pos,
            total_equity=total_equity,
            available_cash=avail_cash,
            config=self.strategy_config,
            is_st=state.get("is_st"),
            historical_mode=bool(state.get("historical_mode", False)),
        )
        return {"trade_signal": signal}

    def setup_graph(self) -> StateGraph:
        """构建 4 节点 DAG 工作流（未编译），供编译与检查点复用。"""
        workflow = StateGraph(AgentState)
        workflow.add_node("MarketData", self._market_data_node)
        workflow.add_node("QuantSignal", self._quant_signal_node)
        workflow.add_node("EventCatalyst", self._event_catalyst_node)
        workflow.add_node("RiskGate", self._risk_gate_node)

        workflow.add_edge(START, "MarketData")
        workflow.add_edge("MarketData", "QuantSignal")
        workflow.add_edge("MarketData", "EventCatalyst")
        workflow.add_edge(["QuantSignal", "EventCatalyst"], "RiskGate")
        workflow.add_edge("RiskGate", END)
        return workflow
