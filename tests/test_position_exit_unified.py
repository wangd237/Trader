"""Tests for Ticket 2: Unified position exit evaluation, adj_factor scaling, and backtest sync."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradingagents import backtest as bt
from tradingagents.quant.ashare_rules import calc_limit_prices
from tradingagents.quant.models import (
    EventRiskLevel,
    MarketRegime,
    PortfolioRiskConfig,
    PositionEvaluation,
    PositionState,
    QuantSignalDraft,
    StrategyConfig,
    TradeAction,
)
from tradingagents.quant.risk_gate import (
    evaluate_position_exit,
    scale_position_levels_for_adj_factor,
)


def _pos(**overrides) -> PositionState:
    base = {
        "ticker": "600519.SH",
        "shares": 500,
        "available_shares": 500,
        "entry_date": "2026-09-01",
        "entry_price": 20.0,
        "current_stop_loss": 19.0,
        "tp1": 22.0,
        "tp2": 23.5,
        "highest_since_entry": 20.5,
        "last_adj_factor": 1.0,
        "holding_days": 5,
        "tp1_hit": False,
    }
    base.update(overrides)
    return PositionState(**base)


@pytest.mark.unit
def test_portfolio_risk_config_defaults():
    cfg = PortfolioRiskConfig()
    assert cfg.max_total_position_pct == 0.80
    assert cfg.max_single_position_pct == 0.25
    assert cfg.max_industry_pct == 0.35
    assert cfg.max_portfolio_risk_pct == 0.06


@pytest.mark.unit
def test_evaluate_position_exit_priority_order():
    # Priority 1: Intraday stop breach overrides TP1 hit on same bar
    res_stop = evaluate_position_exit(
        _pos(),
        raw_close=21.5,
        raw_high=22.5,
        raw_low=19.0,
        intraday_mode=True,
    )
    assert isinstance(res_stop, PositionEvaluation)
    assert res_stop.action == TradeAction.SELL
    assert res_stop.exit_reason == "STOP_LOSS"
    assert res_stop.sell_shares == 500

    # Live EOD: raw_close == current_stop_loss does NOT trigger (strict <), whereas < triggers
    res_eod_eq = evaluate_position_exit(
        _pos(),
        raw_close=19.0,
        raw_high=19.5,
        raw_low=18.8,
        intraday_mode=False,
    )
    assert res_eod_eq.action == TradeAction.HOLD

    res_eod_below = evaluate_position_exit(
        _pos(),
        raw_close=18.99,
        raw_high=19.5,
        raw_low=18.8,
        intraday_mode=False,
    )
    assert res_eod_below.action == TradeAction.SELL

    # VETO and BEAR_TREND override TP1
    res_veto = evaluate_position_exit(
        _pos(),
        raw_close=22.2,
        raw_high=22.5,
        event_risk_level=EventRiskLevel.VETO,
    )
    assert res_veto.action == TradeAction.SELL

    res_bear = evaluate_position_exit(
        _pos(),
        raw_close=22.2,
        raw_high=22.5,
        stock_regime=MarketRegime.BEAR_TREND,
    )
    assert res_bear.action == TradeAction.SELL


@pytest.mark.unit
def test_evaluate_position_exit_tp1_partial_vs_small_lot_and_tp2():
    # shares < 200 (100 or 150 odd lot) -> SELL all at TP1
    for small_shares in (100, 150):
        res_small = evaluate_position_exit(
            _pos(shares=small_shares, available_shares=small_shares),
            raw_close=22.1,
            raw_high=22.2,
            raw_low=21.0,
        )
        assert res_small.action == TradeAction.SELL
        assert res_small.exit_reason == "TP1_FULL"
        assert res_small.sell_shares == small_shares

    # shares = 500 -> REDUCE 200 shares (floor(500/2/100)*100), set tp1_hit=True, stop raised to entry_price=20.0
    res_reduce = evaluate_position_exit(
        _pos(shares=500, available_shares=500, entry_price=20.0, current_stop_loss=19.0),
        raw_close=22.0,
        raw_high=22.3,
        raw_low=21.2,
    )
    assert res_reduce.action == TradeAction.REDUCE
    assert res_reduce.sell_shares == 200
    assert res_reduce.tp1_hit is True
    assert res_reduce.new_stop_loss == pytest.approx(20.0)
    assert res_reduce.updated_position.tp1_hit is True
    assert res_reduce.updated_position.current_stop_loss == pytest.approx(20.0)

    # tp1_hit=True and trigger_high >= tp2 -> SELL remaining
    res_tp2 = evaluate_position_exit(
        _pos(shares=300, available_shares=300, tp1_hit=True, current_stop_loss=20.0),
        raw_close=23.4,
        raw_high=23.6,
        raw_low=22.8,
    )
    assert res_tp2.action == TradeAction.SELL
    assert res_tp2.exit_reason == "TP2_EXIT"
    assert res_tp2.sell_shares == 300


@pytest.mark.unit
def test_evaluate_position_exit_20_day_stagnation_warning_not_forced_exit():
    cfg = StrategyConfig()
    assert cfg.max_holding_days is None
    assert cfg.stagnation_review_days == 20

    # Unprofitable at 20 days -> HOLD + stagnation_warning=True + WARN
    res_stag = evaluate_position_exit(
        _pos(holding_days=20, entry_price=20.0, current_stop_loss=18.5),
        raw_close=19.8,
        raw_high=20.1,
        raw_low=19.5,
        config=cfg,
    )
    assert res_stag.action == TradeAction.HOLD
    assert res_stag.stagnation_warning is True
    assert res_stag.updated_position.stagnation_warning is True
    assert any("低效持仓重估" in w for w in res_stag.warnings)

    # Profitable at 20 days -> HOLD + stagnation_warning=False
    res_profit = evaluate_position_exit(
        _pos(holding_days=20, entry_price=20.0, current_stop_loss=18.5),
        raw_close=21.0,
        raw_high=21.2,
        raw_low=20.5,
        config=cfg,
    )
    assert res_profit.action == TradeAction.HOLD
    assert res_profit.stagnation_warning is False

    # Backward-compatible explicit max_holding_days
    res_legacy = evaluate_position_exit(
        _pos(holding_days=20),
        raw_close=21.0,
        raw_high=21.2,
        raw_low=20.5,
        config=StrategyConfig(max_holding_days=20),
    )
    assert res_legacy.action == TradeAction.SELL


@pytest.mark.unit
def test_scale_position_levels_for_adj_factor_decimal_rounding_and_validation():
    pos = _pos(
        current_stop_loss=19.01,  # 19.01 * 0.5 = 9.505 -> ROUND_HALF_UP = 9.51
        tp1=22.03,                # 22.03 * 0.5 = 11.015 -> ROUND_HALF_UP = 11.02
        tp2=23.51,                # 23.51 * 0.5 = 11.755 -> ROUND_HALF_UP = 11.76
        highest_since_entry=21.05,  # 21.05 * 0.5 = 10.525 -> 10.53
        last_adj_factor=1.0,
    )
    scaled = scale_position_levels_for_adj_factor(
        pos,
        prev_adj_factor=1.0,
        curr_adj_factor=2.0,
    )
    assert scaled.current_stop_loss == 9.51
    assert scaled.tp1 == 11.02
    assert scaled.tp2 == 11.76
    assert scaled.highest_since_entry == 10.53
    assert scaled.last_adj_factor == 2.0

    with pytest.raises(ValueError):
        scale_position_levels_for_adj_factor(pos, prev_adj_factor=1.0, curr_adj_factor=0.0)
    with pytest.raises(ValueError):
        scale_position_levels_for_adj_factor(pos, prev_adj_factor=float("nan"), curr_adj_factor=1.0)


@pytest.mark.unit
def test_backtest_20_days_unprofitable_emits_stagnation_warning_without_forced_exit(monkeypatch):
    n_days = 145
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
    closes = np.full(n_days, 10.0)
    vol = np.full(n_days, 10_000_000.0)
    stock_df = pd.DataFrame({
        "Date": dates,
        "Open": np.full(n_days, 10.0),
        "High": np.full(n_days, 10.1),
        "Low": np.full(n_days, 9.9),
        "Close": closes,
        "Volume": vol,
        "Amount": closes * vol,
        "HfqOpen": np.full(n_days, 10.0),
        "HfqHigh": np.full(n_days, 10.1),
        "HfqLow": np.full(n_days, 9.9),
        "HfqClose": closes,
        "AdjFactor": np.ones(n_days),
    })

    sig_idx = 110

    def _eval(ind_df, index_df=None, *, ticker, index_symbol, trade_date=None, row_idx=None, config=None, is_st=False):
        row = ind_df.iloc[row_idx]
        d_str = pd.Timestamp(row["Date"]).strftime("%Y-%m-%d")
        prev_c = float(ind_df.iloc[row_idx - 1]["Close"]) if row_idx > 0 else None
        lim_up, lim_down = calc_limit_prices(ticker, prev_c, d_str, is_st=is_st)
        is_sig = row_idx == sig_idx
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
            raw_close=float(row["Close"]),
            prev_raw_close=prev_c,
            adj_factor=1.0,
            limit_up=lim_up,
            limit_down=lim_down,
            entry_ref=10.0,
            entry_upper=10.3,
            stop_loss=9.5,
            stop_distance=0.5,
            stop_distance_valid=True,
            tp1=11.0,
            tp2=11.75,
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

    monkeypatch.setattr(bt, "evaluate_quant_signal", _eval)
    start_d = stock_df["Date"].iloc[sig_idx].strftime("%Y-%m-%d")
    end_d = stock_df["Date"].iloc[sig_idx + 25].strftime("%Y-%m-%d")
    report = bt.run_backtest(
        "600519.SH",
        start_d,
        end_d,
        initial_capital=100_000.0,
        config=StrategyConfig(),
        stock_df=stock_df,
        index_df=index_df,
    )
    # Default config must NOT force exit after 20 days; position remains open with stagnation_warning
    assert report.total_trades == 0
    assert any("stagnation_warning" in w for w in report.warnings)
    assert any(pt.get("stagnation_warning") is True for pt in report.equity_curve)


@pytest.mark.unit
def test_quant_package_has_zero_external_framework_imports():
    quant_dir = Path(__file__).resolve().parents[1] / "tradingagents" / "quant"
    forbidden = {"langgraph", "fastapi", "sqlite3", "uvicorn", "httpx"}
    offenders: list[tuple[str, set[str]]] = []
    for py_file in sorted(quant_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imported.add(node.module.split(".")[0])
        hits = imported & forbidden
        if hits:
            offenders.append((py_file.name, hits))
    assert offenders == []
