# Trader Repository Guide (AGENTS.md)

## Overview

Trader is an A-share short-to-medium-term (3–20 trading days, long-only) quantitative trading signal and risk-control framework built around deterministic quant calculation, hard risk gating, optional single-call LLM announcement risk/catalyst screening, and daily bar-level backtesting.

## Environment & Test Commands

### Windows (Conda `trader` environment)
- Project tests and CLI depend on the `trader` Conda environment (`conda activate trader`):
  - Run unit tests:
    ```powershell
    D:\Apps\Conda\envs\trader\python.exe -m pytest -q
    ```
  - Run targeted tests:
    ```powershell
    D:\Apps\Conda\envs\trader\python.exe -m pytest -q tests/test_ashare_rules.py
    ```
  - Note: Do not run `pytest` using bare system Python if `questionary`/`langgraph` are only installed in the `trader` Conda environment. On Windows, integration tests remain deselected by default via `pyproject.toml` (`-m "not integration"`).

### Linting
- Check style and lint rules:
  ```powershell
  ruff check tradingagents tests cli
  ```
- Line length is 100; target Python 3.11+ (`select = ["E", "W", "F", "I", "B", "UP", "C4", "SIM"]`, `ignore = ["E501"]`).

## Directory Structure

- `tradingagents/quant/` — Zero-LangGraph pure-Python quantitative core (`models.py`, `ashare_rules.py`, `indicators.py`, `signal_engine.py`, `event_filter.py`, `risk_gate.py`).
- `tradingagents/dataflows/` — A-share dual-track OHLCV (`raw` + `hfq`), index data, local cache, and CNINFO disclosure adapters (`vendors/ashare.py`).
- `tradingagents/graph/` — Minimal 4-node LangGraph orchestration (`MarketData` -> `QuantSignal` || `EventCatalyst` -> `RiskGate`).
- `tradingagents/backtest.py` — Daily bar-level A-share backtest engine (T+1, price limits, gap/intraday stops, partial take-profit, realistic fees).
- `tradingagents/reporting.py` & `tradingagents/report_html.py` — Trade signal sheet and backtest report rendering.
- `cli/` — Typer CLI (`trader` single-date analysis and `trader backtest`).
- `tests/` — Offline unit and E2E test suites (`_no_network` fixture blocks real network calls unless marked `@pytest.mark.integration`).

## Architecture Invariants

1. **Dual-Track OHLCV Separation**: Technical indicators (`MA/EMA/ATR/ADX/RSI/BOLL/RS`) are strictly computed on `hfq` (back-adjusted) prices without lookahead bias (`bfill` across suspension gaps is forbidden). Execution prices, turnover checks, limit up/down checks, 100-share lot sizing, and cashflows strictly use `raw` (unadjusted) prices mapped via `adj_factor = hfq_close / raw_close` with `Decimal` `ROUND_HALF_UP` to 0.01 RMB.
2. **Zero LangGraph Dependency in `tradingagents/quant/`**: Research/live orchestration and historical backtesting must reuse the exact same pure functions and `PositionState` / `StrategyConfig` contracts.
3. **Fail-Fast & Fail-Closed**:
   - Invalid adjustment factors (`<= 0` or `NaN`), malformed symbols, or broken data feeds fail fast.
   - When `use_llm=True`, announcement fetch or LLM failures produce `EventRiskLevel.UNAVAILABLE` and block new long entries rather than silently passing.
4. **No Fake Defaults / No Mocked Core Logic**: Do not suppress errors or fabricate passing defaults.
