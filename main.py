"""Quick programmatic example for A-share quantitative signal evaluation."""
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

if __name__ == "__main__":
    config = DEFAULT_CONFIG.copy()
    ta = TradingAgentsGraph(use_llm=False, config=config)
    _, signal = ta.propagate("600519.SH", "2026-09-30")
    print(signal.model_dump_json(indent=2))
