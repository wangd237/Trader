"""Offline end-to-end tests for the 4-node deterministic Quant LangGraph pipeline (Ticket 6)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import ashare
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.portfolio import PortfolioContext, Position
from tradingagents.quant.models import EventRiskLevel, TradeAction, TradeSignal


def _make_pullback_frames(n_days: int = 100) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    dates = pd.bdate_range("2026-01-05", periods=n_days)
    idx_close = 3500.0 * (1.001 ** np.arange(n_days))
    index_df = pd.DataFrame({
        "Date": dates,
        "Open": idx_close * 0.998,
        "High": idx_close * 1.005,
        "Low": idx_close * 0.995,
        "Close": idx_close,
        "Volume": np.full(n_days, 1e9),
        "Amount": np.full(n_days, 3e11),
    })

    hfq_close = 20.0 * (1.005 ** np.arange(n_days))
    hfq_open = hfq_close * 0.995
    hfq_high = hfq_close * 1.012
    hfq_low = hfq_close * 0.990
    volume = np.full(n_days, 5_000_000.0)
    stock_df = pd.DataFrame({
        "Date": dates,
        "Open": hfq_open,
        "High": hfq_high,
        "Low": hfq_low,
        "Close": hfq_close,
        "Volume": volume,
        "Amount": hfq_close * volume,
        "HfqOpen": hfq_open,
        "HfqHigh": hfq_high,
        "HfqLow": hfq_low,
        "HfqClose": hfq_close,
        "AdjFactor": np.ones(n_days),
    })
    for k in range(n_days - 5, n_days - 1):
        stock_df.loc[k, "Volume"] = 2_500_000.0
        stock_df.loc[k, "HfqClose"] = stock_df.loc[k - 1, "HfqClose"] * 0.995
        stock_df.loc[k, "HfqOpen"] = stock_df.loc[k, "HfqClose"] * 1.003
        stock_df.loc[k, "HfqLow"] = stock_df.loc[k, "HfqClose"] * 0.995
        stock_df.loc[k, "HfqHigh"] = stock_df.loc[k, "HfqOpen"] * 1.002

    last = n_days - 1
    ema10 = stock_df["HfqClose"].iloc[n_days - 15 : n_days - 1].ewm(span=10, adjust=False).mean().iloc[-1]
    stock_df.loc[last, "Volume"] = 2_800_000.0
    stock_df.loc[last, "HfqOpen"] = ema10 * 0.998
    stock_df.loc[last, "HfqLow"] = ema10 * 0.992
    stock_df.loc[last, "HfqClose"] = ema10 * 1.010
    stock_df.loc[last, "HfqHigh"] = ema10 * 1.012
    for col in ("Open", "High", "Low", "Close"):
        stock_df[col] = stock_df[f"Hfq{col}"]
    stock_df["Amount"] = stock_df["Close"] * stock_df["Volume"]
    trade_date = dates[-1].strftime("%Y-%m-%d")
    return stock_df, index_df, trade_date


def _patch_ashare(monkeypatch, stock_df, index_df, announcements=None, *, is_st=False, ann_error=None):
    monkeypatch.setattr(ashare, "load_dual_ohlcv", lambda *a, **k: stock_df)
    monkeypatch.setattr(ashare, "load_index_ohlcv", lambda *a, **k: index_df)
    monkeypatch.setattr(
        ashare, "load_security_profile",
        lambda sym: {"symbol": sym, "company_name": "*ST测试" if is_st else "贵州茅台", "industry": "白酒", "is_st": is_st},
    )
    if ann_error is not None:
        def fail_ann(*a, **k):
            raise ann_error

        monkeypatch.setattr(ashare, "load_announcements", fail_ann)
    else:
        monkeypatch.setattr(ashare, "load_announcements", lambda *a, **k: announcements or [])


@pytest.mark.unit
def test_4_node_graph_topology_and_use_llm_false_e2e(tmp_path, monkeypatch):
    stock_df, index_df, trade_date = _make_pullback_frames()
    _patch_ashare(monkeypatch, stock_df, index_df, announcements=[])

    cfg = {
        **DEFAULT_CONFIG,
        "results_dir": str(tmp_path / "results"),
        "data_cache_dir": str(tmp_path / "cache"),
        "use_llm": False,
    }
    graph = TradingAgentsGraph(use_llm=False, config=cfg)

    node_names = set(graph.graph.get_graph().nodes.keys())
    assert {"MarketData", "QuantSignal", "EventCatalyst", "RiskGate"}.issubset(node_names)
    assert "Bull Researcher" not in node_names
    assert "Portfolio Manager" not in node_names

    final_state, signal = graph.propagate("600519.SH", trade_date, capital=500_000.0)
    assert isinstance(signal, TradeSignal)
    assert signal.action == TradeAction.BUY
    assert signal.suggested_shares >= 100
    assert len(signal.risk_checks) == 8
    assert final_state["trade_signal"] == signal

    # 状态日志与指令单落盘
    log_path = tmp_path / "results" / "600519.SH" / "TradingAgentsStrategy_logs" / f"full_states_log_{trade_date}.json"
    assert log_path.is_file()
    logged = json.loads(log_path.read_text(encoding="utf-8"))
    assert logged["trade_signal"]["action"] == "BUY"

    report_md = graph.save_reports(final_state, "600519.SH", save_path=tmp_path / "reports", html=True)
    assert report_md.is_file()
    assert (tmp_path / "reports" / "complete_report.html").is_file()
    assert (tmp_path / "reports" / "trade_signal.json").is_file()


@pytest.mark.unit
def test_use_llm_true_positive_catalyst_and_fail_closed_e2e(tmp_path, monkeypatch):
    stock_df, index_df, trade_date = _make_pullback_frames()
    anns = [{"title": "关于签署重大日常经营合同的公告", "published_date": trade_date, "published_at": f"{trade_date} 18:00:00"}]
    _patch_ashare(monkeypatch, stock_df, index_df, announcements=anns)

    class GoodLLM:
        def with_structured_output(self, schema):
            return SimpleNamespace(
                invoke=lambda p: {"event_risk_level": "LOW", "catalyst_score": 2, "summary": "大额订单催化"}
            )

    cfg = {
        **DEFAULT_CONFIG,
        "results_dir": str(tmp_path / "results"),
        "data_cache_dir": str(tmp_path / "cache"),
        "use_llm": True,
    }
    graph_ok = TradingAgentsGraph(use_llm=True, config=cfg, llm=GoodLLM())
    _, sig_ok = graph_ok.propagate("600519.SH", trade_date, capital=500_000.0)
    assert sig_ok.action == TradeAction.BUY
    assert sig_ok.event_assessment.used_llm is True
    assert sig_ok.event_assessment.catalyst_score == 2

    # LLM 调用异常 -> 严格 Fail-Closed 拦截开仓
    class FailingLLM:
        def with_structured_output(self, schema):
            return SimpleNamespace(invoke=lambda p: (_ for _ in ()).throw(RuntimeError("LLM gateway 503")))

    graph_fail = TradingAgentsGraph(use_llm=True, config=cfg, llm=FailingLLM())
    _, sig_fail = graph_fail.propagate("600519.SH", trade_date, capital=500_000.0)
    assert sig_fail.event_assessment.event_risk_level == EventRiskLevel.UNAVAILABLE
    assert sig_fail.action == TradeAction.NO_TRADE
    assert any("event_risk_check" in r for r in sig_fail.blocking_reasons)

    # 公告数据源异常 -> 同样 Fail-Closed
    _patch_ashare(monkeypatch, stock_df, index_df, ann_error=VendorUnavailableError("CNINFO down"))
    _, sig_ann_err = graph_ok.propagate("600519.SH", trade_date, capital=500_000.0)
    assert sig_ann_err.event_assessment.event_risk_level == EventRiskLevel.UNAVAILABLE
    assert sig_ann_err.action == TradeAction.NO_TRADE


@pytest.mark.unit
def test_holding_portfolio_context_emits_hold_or_sell_on_veto(tmp_path, monkeypatch):
    stock_df, index_df, trade_date = _make_pullback_frames()
    _patch_ashare(monkeypatch, stock_df, index_df, announcements=[])
    cfg = {
        **DEFAULT_CONFIG,
        "results_dir": str(tmp_path / "results"),
        "data_cache_dir": str(tmp_path / "cache"),
        "use_llm": False,
    }
    portfolio = PortfolioContext(
        cash=100_000.0,
        currency="CNY",
        positions=[Position(ticker="600519.SH", quantity=200, average_price=24.0)],
    )
    graph = TradingAgentsGraph(use_llm=False, config=cfg)
    _, sig_hold = graph.propagate("600519.SH", trade_date, portfolio=portfolio)
    assert sig_hold.action == TradeAction.HOLD

    # 公告触发 VETO -> 持仓状态机应触发 SELL
    veto_anns = [{"title": "关于公司收到立案调查通知书的公告", "published_date": trade_date, "published_at": f"{trade_date} 18:00:00"}]
    _patch_ashare(monkeypatch, stock_df, index_df, announcements=veto_anns)
    _, sig_sell = graph.propagate("600519.SH", trade_date, portfolio=portfolio)
    assert sig_sell.action == TradeAction.SELL


@pytest.mark.unit
def test_historical_single_date_auto_skips_live_st_profile(tmp_path, monkeypatch):
    stock_df, index_df, trade_date = _make_pullback_frames()
    monkeypatch.setattr(ashare, "load_dual_ohlcv", lambda *a, **k: stock_df)
    monkeypatch.setattr(ashare, "load_index_ohlcv", lambda *a, **k: index_df)
    monkeypatch.setattr(ashare, "load_announcements", lambda *a, **k: [])
    monkeypatch.setattr(
        ashare,
        "load_security_profile",
        lambda sym: (_ for _ in ()).throw(AssertionError("historical run must not fetch live ST profile")),
    )
    cfg = {
        **DEFAULT_CONFIG,
        "results_dir": str(tmp_path / "results"),
        "data_cache_dir": str(tmp_path / "cache"),
        "use_llm": False,
    }
    graph = TradingAgentsGraph(use_llm=False, config=cfg)
    _, sig = graph.propagate("600519.SH", trade_date, capital=200_000.0)
    st_check = next(c for c in sig.risk_checks if c.rule == "st_delist_check")
    assert st_check.passed is True
    assert st_check.severity == "SKIPPED_HISTORICAL"
    assert any("survivorship_bias_warning" in w for w in sig.warnings)
