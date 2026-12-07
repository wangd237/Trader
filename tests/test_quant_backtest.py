"""Unit tests for daily bar-level A-share backtest engine (Ticket 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradingagents import backtest as bt
from tradingagents.quant.ashare_rules import calc_limit_prices
from tradingagents.quant.models import (
    MarketRegime,
    QuantSignalDraft,
    StrategyConfig,
)


def _base_dual_and_index(n_days: int = 130, *, base_price: float = 10.0) -> tuple[pd.DataFrame, pd.DataFrame]:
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

    closes = base_price * (1.0015 ** np.arange(n_days))
    vol = np.full(n_days, 10_000_000.0)
    stock_df = pd.DataFrame({
        "Date": dates,
        "Open": closes * 0.998,
        "High": closes * 1.010,
        "Low": closes * 0.990,
        "Close": closes,
        "Volume": vol,
        "Amount": closes * vol,
        "HfqOpen": closes * 0.998,
        "HfqHigh": closes * 1.010,
        "HfqLow": closes * 0.990,
        "HfqClose": closes,
        "AdjFactor": np.ones(n_days),
    })
    return stock_df, index_df


def _scripted_evaluator(signal_bar_idx: int, *, entry_ref: float, stop_loss: float, tp1: float, tp2: float):
    """Return a deterministic evaluate_quant_signal replacement for extreme scenario tests."""
    def _eval(ind_df, index_df=None, *, ticker, index_symbol, trade_date=None, row_idx=None, config=None, is_st=False):
        row = ind_df.iloc[row_idx]
        d_str = pd.Timestamp(row["Date"]).strftime("%Y-%m-%d")
        prev_c = float(ind_df.iloc[row_idx - 1]["Close"]) if row_idx > 0 else None
        lim_up = lim_down = None
        if prev_c:
            lim_up, lim_down = calc_limit_prices(ticker, prev_c, d_str, is_st=is_st)
        is_sig = row_idx == signal_bar_idx
        c = float(row["Close"])
        return QuantSignalDraft(
            ticker=ticker,
            trade_date=d_str,
            stock_regime=MarketRegime.BULL_TREND,
            market_regime=MarketRegime.BULL_TREND,
            index_symbol=index_symbol,
            setup_type="PULLBACK" if is_sig else "NONE",
            has_setup=is_sig,
            raw_open=float(row["Open"]),
            raw_high=float(row["High"]),
            raw_low=float(row["Low"]),
            raw_close=c,
            prev_raw_close=prev_c,
            adj_factor=1.0,
            limit_up=lim_up,
            limit_down=lim_down,
            entry_ref=entry_ref if is_sig else c,
            entry_upper=round(entry_ref * 1.03, 2) if is_sig else round(c * 1.03, 2),
            stop_loss=stop_loss,
            stop_distance=round(entry_ref - stop_loss, 2),
            stop_distance_valid=True,
            tp1=tp1,
            tp2=tp2,
            rr_ratio=2.0,
            atr14_hfq=0.4,
            atr14_raw=0.4,
            adx14=25.0,
            rsi14=55.0,
            bias_ma20=0.02,
            volume_ratio_20=1.2,
            avg_turnover_20d=100_000_000.0,
            rs20=0.03,
            rs60=0.05,
            available_bars=row_idx + 1,
            score=80.0 if is_sig else 50.0,
        )
    return _eval


def _set_bar(df: pd.DataFrame, idx: int, o: float, h: float, low: float, c: float) -> None:
    for prefix in ("", "Hfq"):
        df.loc[idx, f"{prefix}Open"] = o
        df.loc[idx, f"{prefix}High"] = h
        df.loc[idx, f"{prefix}Low"] = low
        df.loc[idx, f"{prefix}Close"] = c
    df.loc[idx, "Amount"] = c * df.loc[idx, "Volume"]


@pytest.mark.unit
def test_t1_lock_prevents_same_day_exit_on_entry_bar(monkeypatch):
    stock_df, index_df = _base_dual_and_index(130, base_price=10.0)
    sig_idx = 110
    _set_bar(stock_df, sig_idx, 10.0, 10.1, 9.9, 10.0)
    # T+1 开盘可成交 (10.0)，但盘中急跌跌破止损 (9.0 < 9.5) 且收盘低于止损 -> T+1 当天绝对不能卖出！
    _set_bar(stock_df, sig_idx + 1, 10.0, 10.1, 9.1, 9.2)
    # T+2 开盘 9.30 执行平仓
    _set_bar(stock_df, sig_idx + 2, 9.3, 9.4, 9.2, 9.3)

    monkeypatch.setattr(bt, "evaluate_quant_signal", _scripted_evaluator(sig_idx, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75))
    start_d = stock_df["Date"].iloc[sig_idx].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[sig_idx + 5].strftime("%Y-%m-%d")

    report = bt.run_backtest(
        "600519.SH", start_d, end_d, initial_capital=100_000.0, stock_df=stock_df, index_df=index_df
    )
    assert report.total_trades == 1
    trade = report.trades[0]
    assert trade.entry_date == stock_df["Date"].iloc[sig_idx + 1].strftime("%Y-%m-%d")
    assert trade.exit_date == stock_df["Date"].iloc[sig_idx + 2].strftime("%Y-%m-%d")
    assert trade.holding_days >= 1


@pytest.mark.unit
def test_one_word_limit_up_and_out_of_zone_skip_entry(monkeypatch):
    stock_df, index_df = _base_dual_and_index(130, base_price=10.0)
    sig_idx = 110
    _set_bar(stock_df, sig_idx, 10.0, 10.0, 10.0, 10.0)
    # T+1 一字涨停 11.00
    _set_bar(stock_df, sig_idx + 1, 11.0, 11.0, 11.0, 11.0)

    monkeypatch.setattr(bt, "evaluate_quant_signal", _scripted_evaluator(sig_idx, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75))
    start_d = stock_df["Date"].iloc[sig_idx].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[sig_idx + 4].strftime("%Y-%m-%d")

    report = bt.run_backtest("600519.SH", start_d, end_d, stock_df=stock_df, index_df=index_df)
    assert report.total_trades == 0
    assert report.skipped_entries
    assert report.skipped_entries[0]["reason"] == "one_word_limit_up"

    # T+1 高开超出 entry_upper (10.30) -> 同样跳过
    _set_bar(stock_df, sig_idx + 1, 10.50, 10.60, 10.40, 10.50)
    report2 = bt.run_backtest("600519.SH", start_d, end_d, stock_df=stock_df, index_df=index_df)
    assert report2.total_trades == 0
    assert report2.skipped_entries[0]["reason"] == "open_above_entry_upper"


@pytest.mark.unit
def test_one_word_limit_down_locks_position_and_forces_exit_next_open(monkeypatch):
    stock_df, index_df = _base_dual_and_index(130, base_price=10.0)
    sig_idx = 110
    _set_bar(stock_df, sig_idx, 10.0, 10.0, 10.0, 10.0)
    # T+1 正常买入
    _set_bar(stock_df, sig_idx + 1, 10.0, 10.1, 9.9, 10.0)
    # T+2 一字跌停 (10.0 * 0.90 = 9.00)，无法卖出！
    _set_bar(stock_df, sig_idx + 2, 9.0, 9.0, 9.0, 9.0)
    # T+3 打开跌停，开盘 8.50 强制平仓
    _set_bar(stock_df, sig_idx + 3, 8.5, 8.7, 8.4, 8.6)

    monkeypatch.setattr(bt, "evaluate_quant_signal", _scripted_evaluator(sig_idx, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75))
    start_d = stock_df["Date"].iloc[sig_idx].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[sig_idx + 5].strftime("%Y-%m-%d")

    report = bt.run_backtest("600519.SH", start_d, end_d, stock_df=stock_df, index_df=index_df)
    assert report.total_trades == 1
    trade = report.trades[0]
    assert trade.exit_date == stock_df["Date"].iloc[sig_idx + 3].strftime("%Y-%m-%d")
    assert trade.exit_reason == "FORCED_EXIT_AFTER_LIMIT_DOWN"
    assert trade.exit_price == pytest.approx(8.5 * (1.0 - StrategyConfig().slippage))


@pytest.mark.unit
def test_same_bar_stop_and_tp_prefers_stop_loss_conservatively(monkeypatch):
    stock_df, index_df = _base_dual_and_index(130, base_price=10.0)
    sig_idx = 110
    _set_bar(stock_df, sig_idx, 10.0, 10.0, 10.0, 10.0)
    # T+1 买入
    _set_bar(stock_df, sig_idx + 1, 10.0, 10.1, 9.9, 10.0)
    # T+2 同日振幅极大，既触及 tp1=11.0 又触及 stop_loss=9.5 -> 保守先按止损成交！
    _set_bar(stock_df, sig_idx + 2, 10.0, 11.2, 9.4, 10.8)

    monkeypatch.setattr(bt, "evaluate_quant_signal", _scripted_evaluator(sig_idx, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75))
    start_d = stock_df["Date"].iloc[sig_idx].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[sig_idx + 4].strftime("%Y-%m-%d")

    report = bt.run_backtest("600519.SH", start_d, end_d, stock_df=stock_df, index_df=index_df)
    assert report.total_trades == 1
    trade = report.trades[0]
    assert trade.exit_reason == "STOP_LOSS"
    assert trade.exit_price == pytest.approx(9.5 * (1.0 - StrategyConfig().slippage))


@pytest.mark.unit
def test_partial_take_profit_100_shares_vs_multi_lot(monkeypatch):
    # Case 1: 100 股 -> 触及 tp1 直接全平（不拆零股）
    stock_df, index_df = _base_dual_and_index(130, base_price=10.0)
    sig_idx = 110
    _set_bar(stock_df, sig_idx, 10.0, 10.0, 10.0, 10.0)
    _set_bar(stock_df, sig_idx + 1, 10.0, 10.1, 9.9, 10.0)
    _set_bar(stock_df, sig_idx + 2, 10.5, 11.1, 10.4, 11.0)

    monkeypatch.setattr(bt, "evaluate_quant_signal", _scripted_evaluator(sig_idx, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75))
    start_d = stock_df["Date"].iloc[sig_idx].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[sig_idx + 5].strftime("%Y-%m-%d")

    # 小资金只够买 100 股 (capital=1200, 放宽单票上限以便专门验证 100 股全平逻辑)
    rep_100 = bt.run_backtest(
        "600519.SH",
        start_d,
        end_d,
        initial_capital=1200.0,
        config=StrategyConfig(max_position_pct=1.0, max_risk_per_trade=0.05),
        stock_df=stock_df,
        index_df=index_df,
    )
    assert rep_100.total_trades == 1
    assert rep_100.trades[0].shares_entered == 100
    assert rep_100.trades[0].exit_reason == "TP1_FULL"

    # Case 2: >=200 股 -> tp1 卖半仓并上移保本止损，T+3 触及 tp2 卖剩余仓位
    _set_bar(stock_df, sig_idx + 3, 11.2, 11.8, 11.1, 11.7)
    rep_multi = bt.run_backtest("600519.SH", start_d, end_d, initial_capital=100_000.0, stock_df=stock_df, index_df=index_df)
    assert rep_multi.total_trades == 1
    tr = rep_multi.trades[0]
    assert tr.shares_entered >= 200
    assert tr.shares_exited == tr.shares_entered
    assert tr.tp1_executed is True
    assert tr.exit_reason == "TP1_TP2"
    assert tr.total_fees > 0
    assert tr.net_pnl == pytest.approx(tr.gross_pnl - tr.total_fees, rel=1e-6)


@pytest.mark.unit
def test_zero_trades_zero_division_safety_and_warnings(monkeypatch):
    stock_df, index_df = _base_dual_and_index(130, base_price=10.0)
    # 永不触发买点
    monkeypatch.setattr(bt, "evaluate_quant_signal", _scripted_evaluator(-1, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75))
    start_d = stock_df["Date"].iloc[110].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[129].strftime("%Y-%m-%d")

    report = bt.run_backtest("600519.SH", start_d, end_d, initial_capital=100_000.0, stock_df=stock_df, index_df=index_df)
    assert report.total_trades == 0
    assert report.final_equity == pytest.approx(100_000.0)
    assert report.total_return == pytest.approx(0.0)
    assert report.win_rate is None
    assert report.payoff_ratio is None
    assert report.profit_factor is None
    assert report.expectancy is None
    assert report.sharpe_ratio is None
    assert report.low_sample_warning is True
    assert report.survivorship_bias_warning is True
    assert any("low_sample_warning" in w for w in report.warnings)
    assert any("survivorship_bias_warning" in w for w in report.warnings)


@pytest.mark.unit
def test_event_fetcher_failure_blocks_backtest_entry_fail_closed(monkeypatch):
    stock_df, index_df = _base_dual_and_index(130, base_price=10.0)
    sig_idx = 110
    monkeypatch.setattr(bt, "evaluate_quant_signal", _scripted_evaluator(sig_idx, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75))
    start_d = stock_df["Date"].iloc[sig_idx].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[sig_idx + 4].strftime("%Y-%m-%d")

    def failing_fetcher(*args):
        raise RuntimeError("CNINFO unreachable")

    report = bt.run_backtest(
        "600519.SH",
        start_d,
        end_d,
        use_llm=True,
        announcements_fetcher=failing_fetcher,
        stock_df=stock_df,
        index_df=index_df,
    )
    assert report.total_trades == 0


@pytest.mark.unit
def test_gap_down_stop_and_time_stop_exit(monkeypatch):
    # Case 1: 跳空低开低于止损价 -> 按 min(Open, stop_loss) * (1 - slippage) = Open * (1 - slippage) 成交
    stock_df, index_df = _base_dual_and_index(130, base_price=10.0)
    sig_idx = 110
    _set_bar(stock_df, sig_idx, 10.0, 10.0, 10.0, 10.0)
    _set_bar(stock_df, sig_idx + 1, 10.0, 10.1, 9.9, 10.0)
    _set_bar(stock_df, sig_idx + 2, 9.2, 9.4, 9.1, 9.3)  # Open=9.2 < stop=9.5 (非一字跌停)

    monkeypatch.setattr(bt, "evaluate_quant_signal", _scripted_evaluator(sig_idx, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75))
    start_d = stock_df["Date"].iloc[sig_idx].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[sig_idx + 5].strftime("%Y-%m-%d")
    rep_gap = bt.run_backtest("600519.SH", start_d, end_d, stock_df=stock_df, index_df=index_df)
    assert rep_gap.total_trades == 1
    assert rep_gap.trades[0].exit_price == pytest.approx(9.2 * (1.0 - StrategyConfig().slippage))

    # Case 2: 最大持仓天数时间止损 (max_holding_days=3)
    stock_df2, index_df2 = _base_dual_and_index(130, base_price=10.0)
    for k in range(sig_idx, sig_idx + 8):
        _set_bar(stock_df2, k, 10.0, 10.2, 9.9, 10.0)
    monkeypatch.setattr(bt, "evaluate_quant_signal", _scripted_evaluator(sig_idx, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75))
    rep_time = bt.run_backtest(
        "600519.SH",
        start_d,
        stock_df2["Date"].iloc[sig_idx + 7].strftime("%Y-%m-%d"),
        config=StrategyConfig(max_holding_days=3),
        stock_df=stock_df2,
        index_df=index_df2,
    )
    assert rep_time.total_trades == 1
    assert rep_time.trades[0].exit_reason == "SIGNAL_SELL"
    assert rep_time.trades[0].holding_days == 3


@pytest.mark.unit
def test_open_position_at_end_date_includes_open_trade_fees(monkeypatch):
    stock_df, index_df = _base_dual_and_index(130, base_price=10.0)
    sig_idx = 110
    _set_bar(stock_df, sig_idx, 10.0, 10.0, 10.0, 10.0)
    _set_bar(stock_df, sig_idx + 1, 10.0, 10.2, 9.9, 10.1)  # entry day
    _set_bar(stock_df, sig_idx + 2, 10.1, 10.3, 10.0, 10.2)  # end_date still open

    monkeypatch.setattr(
        bt,
        "evaluate_quant_signal",
        _scripted_evaluator(sig_idx, entry_ref=10.0, stop_loss=9.5, tp1=11.0, tp2=11.75),
    )
    start_d = stock_df["Date"].iloc[sig_idx].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[sig_idx + 2].strftime("%Y-%m-%d")
    rep = bt.run_backtest("600519.SH", start_d, end_d, stock_df=stock_df, index_df=index_df)
    assert rep.total_trades == 0
    assert any("open_position_at_end_date" in w for w in rep.warnings)
    assert rep.total_fees > 0.0
