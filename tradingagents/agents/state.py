"""Structured LangGraph state contract for the 4-node A-share quant pipeline."""
from __future__ import annotations

from typing import Annotated, Any

from typing_extensions import TypedDict

from tradingagents.quant.models import (
    EventAssessment,
    PositionState,
    QuantSignalDraft,
    TradeSignal,
)


class AgentState(TypedDict, total=False):
    ticker: Annotated[str, "A-share ticker symbol, e.g. 600519.SH"]
    trade_date: Annotated[str, "EOD analysis date YYYY-MM-DD"]
    capital: Annotated[float, "Total equity budget in RMB"]
    available_cash: Annotated[float, "Available cash in RMB"]
    portfolio_context: Annotated[str, "Rendered caller portfolio summary"]
    position_state: Annotated[PositionState | None, "Existing PositionState for ticker"]
    use_llm: Annotated[bool, "Whether EventCatalyst invokes single-call LLM"]
    historical_mode: Annotated[bool, "True when historical PIT ST data is unavailable"]
    is_st: Annotated[bool | None, "Security ST/*ST/delisting flag"]
    company_name: Annotated[str, "Resolved company short name"]
    industry: Annotated[str, "Industry classification"]
    index_symbol: Annotated[str, "Matched A-share benchmark index"]
    market_bundle: Annotated[dict[str, Any], "Preloaded dual stock OHLCV, index OHLCV, and disclosures"]
    quant_draft: Annotated[QuantSignalDraft | None, "Deterministic QuantSignalDraft"]
    event_assessment: Annotated[EventAssessment | None, "Event risk and catalyst assessment"]
    trade_signal: Annotated[TradeSignal | None, "Final RiskGate TradeSignal output"]
