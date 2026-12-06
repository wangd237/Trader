"""CLI models for the A-share quantitative signal and backtest runner."""
from __future__ import annotations

from enum import StrEnum


class AnalysisMode(StrEnum):
    """Execution mode for EventCatalyst node."""

    QUANT = "quant"
    LLM = "llm"
