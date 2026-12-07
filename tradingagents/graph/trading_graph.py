"""Orchestration entry point for the 4-node A-share quantitative signal workflow."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import tradingagents
from tradingagents.dataflows.config import run_config, run_config_context, set_config
from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_tier_client, tier_provider
from tradingagents.portfolio import PortfolioContext
from tradingagents.quant.models import PositionState, StrategyConfig, TradeSignal
from tradingagents.reporting import write_report_tree

from .checkpointer import checkpoint_step, clear_checkpoint, get_checkpointer, thread_id
from .propagation import Propagator
from .setup import GraphSetup

logger = logging.getLogger(__name__)


def _validate_trade_date(trade_date) -> str:
    """将运行日期规范化为不晚于今天的 ``YYYY-MM-DD`` 字符串。"""
    value = str(trade_date)
    try:
        canonical = datetime.strptime(value, "%Y-%m-%d").strftime("%Y-%m-%d") == value
    except ValueError:
        canonical = False
    if not canonical:
        raise ValueError(f"trade_date must be a date in YYYY-MM-DD format, got {trade_date!r}")
    if value > get_current_date():
        raise ValueError(f"trade_date cannot be in the future: {value}")
    return value


_NOT_IN_SIGNATURE = frozenset(
    {
        "results_dir",
        "data_cache_dir",
        "memory_log_path",
        "checkpoint_enabled",
        "llm_max_retries",
    }
)


class TradingAgentsGraph:
    """A 股量化信号与硬风控 4 节点编排入口。"""

    def __init__(
        self,
        *,
        use_llm: bool | None = None,
        debug: bool = False,
        config: dict[str, Any] | None = None,
        callbacks: list | None = None,
        llm: Any = None,
    ):
        self.debug = debug
        self.config = dict(config or DEFAULT_CONFIG)
        self.callbacks = callbacks or []
        self.use_llm = bool(self.config.get("use_llm", False) if use_llm is None else use_llm)
        self.config["use_llm"] = self.use_llm

        set_config(self.config)

        os.makedirs(self.config["data_cache_dir"], exist_ok=True)
        os.makedirs(self.config["results_dir"], exist_ok=True)

        self.strategy_config = StrategyConfig.model_validate(self.config.get("strategy") or {})

        if llm is not None:
            self.llm = llm
        elif self.use_llm:
            extra = {"callbacks": self.callbacks} if self.callbacks else {}
            self.llm = create_tier_client(self.config, "quick", **extra).get_llm()
        else:
            self.llm = None

        max_recur_limit = int(self.config.get("max_recur_limit", 100))
        self.graph_setup = GraphSetup(
            strategy_config=self.strategy_config,
            cache_dir=self.config.get("data_cache_dir"),
            llm=self.llm,
        )
        self.propagator = Propagator(max_recur_limit=max_recur_limit)
        self.workflow = self.graph_setup.setup_graph()
        self.graph = self.workflow.compile()
        self._checkpointer_ctx = None
        self._resuming = False

    def _run_signature(self, asset_type: str = "stock", portfolio: PortfolioContext | None = None) -> str:
        settings = {k: v for k, v in self.config.items() if k not in _NOT_IN_SIGNATURE}
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:12]
        use_llm = bool(getattr(self, "use_llm", self.config.get("use_llm", False)))
        return "|".join(
            [
                "quant=4node",
                f"use_llm={use_llm}",
                f"asset={asset_type}",
                f"portfolio={portfolio.fingerprint() if portfolio is not None else 'none'}",
                f"settings={digest}",
            ]
        )

    def _resolve_portfolio_inputs(
        self,
        ticker: str,
        portfolio: PortfolioContext | None,
        capital: float | None,
    ) -> tuple[PositionState, float, float | None, str]:
        norm_ticker = ticker.strip().upper()
        default_cap = float(capital) if capital is not None else self.strategy_config.default_capital
        if portfolio is None:
            return PositionState(ticker=norm_ticker), default_cap, default_cap, ""

        held = portfolio.position_in(norm_ticker)
        shares = int(held.quantity) if held is not None and held.quantity > 0 else 0
        pos_state = PositionState(
            ticker=norm_ticker,
            shares=shares,
            available_shares=shares,
            entry_price=held.average_price if held is not None else None,
            holding_days=1 if shares > 0 else 0,
        )
        avail_cash = float(portfolio.cash) if portfolio.cash is not None else default_cap
        # If shares are held and caller did not explicitly pass capital, let RiskGate add mark-to-market equity.
        explicit_cap = float(capital) if capital is not None else (None if shares > 0 and portfolio.cash is not None else avail_cash)
        return pos_state, avail_cash, explicit_cap, portfolio.render(norm_ticker)

    def create_run_state(
        self,
        ticker: str,
        trade_date: str,
        portfolio: PortfolioContext | None = None,
        capital: float | None = None,
        *,
        market_bundle: dict[str, Any] | None = None,
        is_st: bool | None = None,
        historical_mode: bool | None = None,
    ) -> dict[str, Any]:
        pos_state, avail_cash, resolved_cap, rendered_port = self._resolve_portfolio_inputs(
            ticker, portfolio, capital
        )
        resolved_historical = (
            (is_st is None and str(trade_date) < get_current_date())
            if historical_mode is None
            else bool(historical_mode)
        )
        state = self.propagator.create_initial_state(
            ticker,
            trade_date,
            capital=resolved_cap if resolved_cap is not None else avail_cash,
            available_cash=avail_cash,
            portfolio_context=rendered_port,
            position_state=pos_state,
            use_llm=self.use_llm,
            market_bundle=market_bundle,
            is_st=is_st,
            historical_mode=resolved_historical,
        )
        if resolved_cap is None:
            state.pop("capital", None)
        return state

    def propagate(
        self,
        ticker: str,
        trade_date: str,
        portfolio: PortfolioContext | None = None,
        capital: float | None = None,
        *,
        market_bundle: dict[str, Any] | None = None,
        is_st: bool | None = None,
        historical_mode: bool | None = None,
    ) -> tuple[dict[str, Any], TradeSignal]:
        """执行 4 节点量化分析并返回 ``(final_state, TradeSignal)``。"""
        trade_date = _validate_trade_date(trade_date)

        with run_config(self.config), self.checkpoint_scope(ticker, trade_date, "stock", portfolio) as tid:
            return self._run_graph(
                ticker,
                trade_date,
                portfolio=portfolio,
                capital=capital,
                checkpoint_thread_id=tid,
                market_bundle=market_bundle,
                is_st=is_st,
                historical_mode=historical_mode,
            )

    def begin_checkpoint(
        self, company_name: str, trade_date: str, asset_type: str = "stock", portfolio=None
    ) -> str | None:
        self._resuming = False
        if not self.config.get("checkpoint_enabled"):
            return None
        signature = self._run_signature(asset_type, portfolio)
        self._checkpointer_ctx = get_checkpointer(self.config["data_cache_dir"], company_name)
        saver = self._checkpointer_ctx.__enter__()
        self.graph = self.workflow.compile(checkpointer=saver)

        step = checkpoint_step(
            self.config["data_cache_dir"], company_name, str(trade_date), signature
        )
        self._resuming = step is not None
        if step is not None:
            logger.info("Resuming from step %d for %s on %s", step, company_name, trade_date)
        else:
            logger.info("Starting fresh for %s on %s", company_name, trade_date)
        return thread_id(company_name, str(trade_date), signature)

    def checkpoint_input(self, init_state):
        return None if self._resuming else init_state

    def end_checkpoint(self):
        if self._checkpointer_ctx is not None:
            self._checkpointer_ctx.__exit__(None, None, None)
            self._checkpointer_ctx = None
            self.graph = self.workflow.compile()
        self._resuming = False

    @contextmanager
    def checkpoint_scope(self, company_name, trade_date, asset_type: str = "stock", portfolio=None):
        try:
            yield self.begin_checkpoint(company_name, trade_date, asset_type, portfolio)
        finally:
            self.end_checkpoint()

    def clear_checkpoint_on_success(self, company_name, trade_date, asset_type: str = "stock", portfolio=None):
        if self.config.get("checkpoint_enabled"):
            clear_checkpoint(
                self.config["data_cache_dir"],
                company_name,
                str(trade_date),
                self._run_signature(asset_type, portfolio),
            )

    def run_settings(self) -> dict[str, Any]:
        """生成白名单运行配置摘要（不含端点凭据或本地绝对路径）。"""
        cfg = self.config
        use_llm = bool(getattr(self, "use_llm", cfg.get("use_llm", False)))
        return {
            "version": tradingagents.__version__,
            "use_llm": use_llm,
            "llm_provider": cfg.get("llm_provider") if use_llm else None,
            "quick_think_provider": tier_provider(cfg, "quick") if (use_llm and cfg.get("llm_provider")) else None,
            "quick_think_llm": cfg.get("quick_think_llm") if use_llm else None,
            "output_language": cfg.get("output_language"),
            "data_vendors": dict(cfg.get("data_vendors") or {}),
            "tool_vendors": dict(cfg.get("tool_vendors") or {}),
        }

    def default_report_path(self, ticker: str) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Path(self.config["results_dir"]) / "reports" / f"{safe_ticker_component(ticker)}_{stamp}"

    def save_reports(self, final_state: dict[str, Any], ticker: str, save_path=None, html: bool = True) -> Path:
        if save_path is None:
            save_path = self.default_report_path(ticker)
        return write_report_tree(final_state, ticker, save_path, settings=self.run_settings(), html=html)

    def _run_graph(
        self,
        ticker: str,
        trade_date: str,
        *,
        portfolio: PortfolioContext | None = None,
        capital: float | None = None,
        checkpoint_thread_id: str | None = None,
        market_bundle: dict[str, Any] | None = None,
        is_st: bool | None = None,
        historical_mode: bool | None = None,
    ) -> tuple[dict[str, Any], TradeSignal]:
        init_state = self.create_run_state(
            ticker,
            trade_date,
            portfolio=portfolio,
            capital=capital,
            market_bundle=market_bundle,
            is_st=is_st,
            historical_mode=historical_mode,
        )
        args = self.propagator.get_graph_args(
            callbacks=getattr(self, "callbacks", None) or None
        )
        if checkpoint_thread_id is not None:
            args.setdefault("config", {}).setdefault("configurable", {})["thread_id"] = checkpoint_thread_id

        graph_input = self.checkpoint_input(init_state)
        context = run_config_context(self.config)
        final_state = context.run(self.graph.invoke, graph_input, **args)

        self._log_state(trade_date, final_state)
        self.clear_checkpoint_on_success(ticker, trade_date, "stock", portfolio)

        signal = final_state.get("trade_signal")
        if not isinstance(signal, TradeSignal):
            signal = TradeSignal.model_validate(signal)
        return final_state, signal

    def _log_state(self, trade_date: str, final_state: dict[str, Any]) -> None:
        ticker = str(final_state.get("ticker", "UNKNOWN"))
        safe_ticker = safe_ticker_component(ticker)
        directory = Path(self.config["results_dir"]) / safe_ticker / "TradingAgentsStrategy_logs"
        directory.mkdir(parents=True, exist_ok=True)

        draft = final_state.get("quant_draft")
        event = final_state.get("event_assessment")
        signal = final_state.get("trade_signal")

        def _dump(obj: Any) -> Any:
            return obj.model_dump(mode="json") if hasattr(obj, "model_dump") else obj

        entry = {
            "ticker": ticker,
            "trade_date": trade_date,
            "company_name": final_state.get("company_name", ""),
            "industry": final_state.get("industry", ""),
            "index_symbol": final_state.get("index_symbol", ""),
            "quant_draft": _dump(draft),
            "event_assessment": _dump(event),
            "trade_signal": _dump(signal),
            "run_settings": self.run_settings(),
        }
        log_path = directory / f"full_states_log_{trade_date}.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=4, ensure_ascii=False)
