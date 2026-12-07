"""CLI tests for A-share quant single-date signal analysis and bar-level backtest (Ticket 7)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import cli.main as cli_main
from tradingagents.dataflows.vendors import ashare
from tradingagents.quant.models import BacktestReport, TradeRecord


def _mock_pullback_data(n_days: int = 100) -> tuple[pd.DataFrame, pd.DataFrame, str]:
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
    return stock_df, index_df, dates[-1].strftime("%Y-%m-%d")


@pytest.mark.unit
def test_cli_single_signal_no_llm_and_save_reports(tmp_path, monkeypatch):
    stock_df, index_df, trade_date = _mock_pullback_data()
    monkeypatch.setattr(ashare, "load_dual_ohlcv", lambda *a, **k: stock_df)
    monkeypatch.setattr(ashare, "load_index_ohlcv", lambda *a, **k: index_df)
    monkeypatch.setattr(
        ashare, "load_security_profile",
        lambda sym: {"symbol": sym, "company_name": "贵州茅台", "industry": "白酒", "is_st": False},
    )
    monkeypatch.setattr(ashare, "load_announcements", lambda *a, **k: [])
    monkeypatch.setenv("TRADINGAGENTS_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("TRADINGAGENTS_CACHE_DIR", str(tmp_path / "cache"))

    runner = CliRunner()
    result = runner.invoke(
        cli_main.app,
        [
            "--ticker", "600519.SH",
            "--date", trade_date,
            "--no-llm",
            "--capital", "500000",
            "--save",
            "--show",
            "--html",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "600519.SH" in result.output
    assert "BUY" in result.output
    saved_md = list((tmp_path / "results").rglob("complete_report.md"))
    saved_html = list((tmp_path / "results").rglob("complete_report.html"))
    assert len(saved_md) == 1
    assert len(saved_html) == 1


@pytest.mark.unit
def test_cli_backtest_command_parses_and_saves_report(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADINGAGENTS_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("TRADINGAGENTS_CACHE_DIR", str(tmp_path / "cache"))

    fake_report = BacktestReport(
        ticker="600519.SH",
        index_symbol="000300.SH",
        start_date="2026-01-05",
        end_date="2026-09-30",
        initial_capital=200_000.0,
        final_equity=215_000.0,
        total_return=0.075,
        annualized_return=0.10,
        benchmark_return=0.03,
        excess_return=0.045,
        max_drawdown=0.025,
        sharpe_ratio=1.6,
        total_trades=1,
        winning_trades=1,
        losing_trades=0,
        win_rate=1.0,
        total_fees=50.0,
        trading_days=180,
        low_sample_warning=True,
        survivorship_bias_warning=True,
        warnings=["low_sample_warning: total_trades < 15"],
        trades=[
            TradeRecord(
                ticker="600519.SH",
                signal_date="2026-03-01",
                entry_date="2026-03-02",
                exit_date="2026-03-10",
                shares_entered=100,
                shares_exited=100,
                entry_price=1500.0,
                exit_price=1650.0,
                gross_pnl=15000.0,
                net_pnl=14950.0,
                total_fees=50.0,
                return_pct=0.0996,
                holding_days=6,
                exit_reason="TP1_FULL",
            )
        ],
    )
    called = []
    monkeypatch.setattr(
        cli_main, "run_backtest",
        lambda ticker, start, end, **kw: called.append((ticker, start, end, kw)) or fake_report,
    )

    runner = CliRunner()
    result = runner.invoke(
        cli_main.app,
        [
            "backtest", "600519.SH",
            "--start", "2026-01-05",
            "--end", "2026-09-30",
            "--capital", "200000",
            "--no-llm",
            "--save",
        ],
    )
    assert result.exit_code == 0, result.output
    assert called[0][0] == "600519.SH"
    assert called[0][3]["use_llm"] is False
    assert called[0][3]["initial_capital"] == 200_000.0
    assert "215,000.00" in result.output
    assert "600519.SH" in result.output
    assert len(list((tmp_path / "results").rglob("backtest_report.md"))) == 1
    assert len(list((tmp_path / "results").rglob("backtest_report.json"))) == 1


@pytest.mark.unit
def test_cli_validation_and_portfolio_flag(tmp_path, monkeypatch):
    stock_df, index_df, trade_date = _mock_pullback_data()
    monkeypatch.setattr(ashare, "load_dual_ohlcv", lambda *a, **k: stock_df)
    monkeypatch.setattr(ashare, "load_index_ohlcv", lambda *a, **k: index_df)
    monkeypatch.setattr(
        ashare, "load_security_profile",
        lambda sym: {"symbol": sym, "company_name": "贵州茅台", "industry": "白酒", "is_st": False},
    )
    monkeypatch.setattr(ashare, "load_announcements", lambda *a, **k: [])

    portfolio_file = tmp_path / "port.json"
    portfolio_file.write_text(
        json.dumps({"cash": 100_000.0, "currency": "CNY", "positions": [{"ticker": "600519.SH", "quantity": 200, "average_price": 24.0}]}),
        encoding="utf-8",
    )

    runner = CliRunner()
    res_port = runner.invoke(
        cli_main.app,
        [
            "--ticker", "600519.SH",
            "--date", trade_date,
            "--no-llm",
            "--portfolio", str(portfolio_file),
            "--no-save",
            "--show",
        ],
    )
    assert res_port.exit_code == 0, res_port.output
    assert "HOLD" in res_port.output

    # 非 A 股 ticker 与非法回测日期应明确报错退出 code=1
    res_bad_ticker = runner.invoke(
        cli_main.app,
        ["--ticker", "AAPL", "--date", trade_date, "--no-llm", "--no-save", "--no-show"],
    )
    assert res_bad_ticker.exit_code == 1

    res_bad_date = runner.invoke(
        cli_main.app,
        ["backtest", "600519.SH", "--start", "June", "--end", "2026-09-30"],
    )
    assert res_bad_date.exit_code == 1


@pytest.mark.unit
def test_cli_portfolio_without_capital_flag_uses_portfolio_equity(tmp_path, monkeypatch):
    stock_df, index_df, trade_date = _mock_pullback_data()
    monkeypatch.setattr(ashare, "load_dual_ohlcv", lambda *a, **k: stock_df)
    monkeypatch.setattr(ashare, "load_index_ohlcv", lambda *a, **k: index_df)
    monkeypatch.setattr(ashare, "load_announcements", lambda *a, **k: [])

    portfolio_file = tmp_path / "big_port.json"
    portfolio_file.write_text(
        json.dumps({"cash": 500_000.0, "currency": "CNY", "positions": []}),
        encoding="utf-8",
    )

    captured: dict[str, object] = {}
    orig_propagate = cli_main.run_analysis

    from tradingagents.graph.trading_graph import TradingAgentsGraph

    real_prop = TradingAgentsGraph.propagate

    def spy_propagate(self, *args, **kwargs):
        captured["capital"] = kwargs.get("capital")
        final_state, sig = real_prop(self, *args, **kwargs)
        captured["signal"] = sig
        return final_state, sig

    monkeypatch.setattr(TradingAgentsGraph, "propagate", spy_propagate)
    assert orig_propagate is not None

    runner = CliRunner()
    res = runner.invoke(
        cli_main.app,
        [
            "--ticker", "600519.SH",
            "--date", trade_date,
            "--no-llm",
            "--portfolio", str(portfolio_file),
            "--no-save",
            "--no-show",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["capital"] is None
    # With 500,000 RMB equity (25% cap = 125,000 RMB) vs 100,000 RMB (25% cap = 25,000 RMB)
    assert captured["signal"].suggested_notional > 25_000.0


@pytest.mark.unit
def test_cli_backtest_llm_wires_llm_and_announcements_fetcher(monkeypatch):
    captured: dict[str, object] = {}
    sentinel_llm = object()

    monkeypatch.setattr(cli_main, "check_quick_provider", lambda *a, **k: captured.setdefault("checked", True))
    monkeypatch.setattr(
        cli_main,
        "create_tier_client",
        lambda cfg, tier: type("C", (), {"get_llm": lambda self: sentinel_llm})(),
    )

    def fake_run_backtest(ticker, start, end, **kwargs):
        captured["kwargs"] = kwargs
        return BacktestReport(
            ticker=ticker,
            index_symbol="000300.SH",
            start_date=start,
            end_date=end,
            initial_capital=100_000.0,
            final_equity=100_000.0,
            total_return=0.0,
            max_drawdown=0.0,
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            total_fees=0.0,
            trading_days=5,
            trades=[
                TradeRecord(
                    ticker=ticker,
                    signal_date=start,
                    entry_date=start,
                    exit_date=end,
                    shares_entered=100,
                    shares_exited=100,
                    entry_price=10.0,
                    exit_price=10.0,
                    gross_pnl=0.0,
                    net_pnl=0.0,
                    total_fees=0.0,
                    return_pct=0.0,
                    holding_days=1,
                    exit_reason="TEST",
                    setup_type="PULLBACK",
                )
            ],
        )

    monkeypatch.setattr(cli_main, "run_backtest", fake_run_backtest)
    runner = CliRunner()
    res = runner.invoke(
        cli_main.app,
        ["backtest", "600519.SH", "--start", "2026-01-05", "--end", "2026-01-12", "--llm"],
    )
    assert res.exit_code == 0, res.output
    assert captured.get("checked") is True
    assert captured["kwargs"]["use_llm"] is True
    assert captured["kwargs"]["llm"] is sentinel_llm
    assert captured["kwargs"]["announcements_fetcher"] is cli_main.load_announcements
    assert captured["kwargs"]["config"] is not None
