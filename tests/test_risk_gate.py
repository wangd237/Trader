"""Unit tests for deterministic 8-gate RiskGate and PositionState transitions (Ticket 4)."""
from __future__ import annotations

import pytest

from tradingagents.quant.models import (
    EventAssessment,
    EventRiskLevel,
    MarketRegime,
    PositionState,
    QuantSignalDraft,
    StrategyConfig,
    TradeAction,
)
from tradingagents.quant.risk_gate import apply_risk_gate


def _draft(**overrides) -> QuantSignalDraft:
    base = {
        "ticker": "600519.SH",
        "trade_date": "2026-09-30",
        "stock_regime": MarketRegime.BULL_TREND,
        "market_regime": MarketRegime.BULL_TREND,
        "index_symbol": "000300.SH",
        "setup_type": "PULLBACK",
        "has_setup": True,
        "raw_open": 19.8,
        "raw_high": 20.2,
        "raw_low": 19.6,
        "raw_close": 20.0,
        "prev_raw_close": 19.5,
        "adj_factor": 1.0,
        "limit_up": 21.45,
        "limit_down": 17.55,
        "is_limit_up": False,
        "is_limit_down": False,
        "is_one_word_limit_up": False,
        "is_one_word_limit_down": False,
        "entry_ref": 20.0,
        "entry_upper": 20.6,
        "stop_loss": 19.0,
        "stop_distance": 1.0,
        "stop_distance_valid": True,
        "tp1": 22.0,
        "tp2": 23.5,
        "rr_ratio": 2.0,
        "atr14_hfq": 0.6,
        "atr14_raw": 0.6,
        "adx14": 25.0,
        "rsi14": 58.0,
        "bias_ma20": 0.03,
        "volume_ratio_20": 1.2,
        "avg_turnover_20d": 120_000_000.0,
        "rs20": 0.05,
        "rs60": 0.08,
        "available_bars": 120,
        "score": 80.0,
    }
    base.update(overrides)
    return QuantSignalDraft(**base)


def _event(level: EventRiskLevel = EventRiskLevel.NONE, reason: str = "") -> EventAssessment:
    return EventAssessment(
        ticker="600519.SH",
        trade_date="2026-09-30",
        event_risk_level=level,
        catalyst_score=0,
        fail_closed_reason=reason,
    )


def _check_map(sig):
    return {c.rule: c for c in sig.risk_checks}


@pytest.mark.unit
def test_all_gates_pass_emits_buy_with_100_lot_sizing():
    cfg = StrategyConfig()
    sig = apply_risk_gate(
        _draft(),
        _event(EventRiskLevel.NONE),
        total_equity=100_000.0,
        available_cash=100_000.0,
        config=cfg,
        is_st=False,
    )
    assert sig.action == TradeAction.BUY
    # risk_budget = 1500 / 1.0 = 1500 shares; max_notional = 25000 -> ~1200 shares
    assert sig.suggested_shares == 1200
    assert sig.blocking_reasons == []
    checks = _check_map(sig)
    assert all(c.passed for c in checks.values())


@pytest.mark.unit
def test_individual_risk_gates_veto_and_scale():
    cfg = StrategyConfig()

    # 1. 实盘 ST 拦截 vs 历史模式 SKIPPED_HISTORICAL
    sig_st = apply_risk_gate(_draft(), _event(), is_st=True)
    assert sig_st.action == TradeAction.NO_TRADE
    assert _check_map(sig_st)["st_delist_check"].severity == "VETO"

    sig_hist = apply_risk_gate(_draft(), _event(), is_st=None, historical_mode=True, total_equity=100_000.0)
    assert sig_hist.action == TradeAction.BUY
    assert _check_map(sig_hist)["st_delist_check"].severity == "SKIPPED_HISTORICAL"
    assert any("survivorship_bias_warning" in w for w in sig_hist.warnings)

    # 2. 次新股 < 60 交易日
    sig_age = apply_risk_gate(_draft(available_bars=40), _event(), is_st=False)
    assert sig_age.action == TradeAction.NO_TRADE
    assert _check_map(sig_age)["listing_age_check"].passed is False

    # 3. 流动性不足 5000 万
    sig_liq = apply_risk_gate(_draft(avg_turnover_20d=30_000_000.0), _event(), is_st=False)
    assert sig_liq.action == TradeAction.NO_TRADE
    assert _check_map(sig_liq)["liquidity_check"].passed is False

    # 4. 涨停封板 / 追高乖离 > 12%
    sig_lim = apply_risk_gate(_draft(is_limit_up=True), _event(), is_st=False)
    assert sig_lim.action == TradeAction.NO_TRADE
    assert _check_map(sig_lim)["limit_and_overheat_check"].passed is False

    sig_bias = apply_risk_gate(_draft(bias_ma20=0.15), _event(), is_st=False)
    assert sig_bias.action == TradeAction.NO_TRADE
    assert _check_map(sig_bias)["limit_and_overheat_check"].passed is False

    # 5. 大盘 BEAR_TREND 拦截；RANGE 仓位上限乘以 0.6
    sig_bear = apply_risk_gate(_draft(market_regime=MarketRegime.BEAR_TREND), _event(), is_st=False)
    assert sig_bear.action == TradeAction.NO_TRADE
    assert _check_map(sig_bear)["market_regime_check"].passed is False

    sig_range = apply_risk_gate(
        _draft(market_regime=MarketRegime.RANGE),
        _event(),
        total_equity=100_000.0,
        available_cash=100_000.0,
        config=cfg,
        is_st=False,
    )
    assert sig_range.action == TradeAction.BUY
    # 25_000 * 0.6 = 15_000 -> ~700 股
    assert sig_range.suggested_shares == 700

    # 6. 止损超界 & 盈亏比 < 1.5
    sig_stop = apply_risk_gate(_draft(stop_distance_valid=False, stop_invalid_reason="too wide"), _event(), is_st=False)
    assert sig_stop.action == TradeAction.NO_TRADE
    assert _check_map(sig_stop)["stop_and_rr_check"].passed is False

    sig_rr = apply_risk_gate(_draft(rr_ratio=1.2), _event(), is_st=False)
    assert sig_rr.action == TradeAction.NO_TRADE
    assert _check_map(sig_rr)["stop_and_rr_check"].passed is False

    # 7. 事件 VETO / UNAVAILABLE 拦截；HIGH 系数乘以 0.5
    for bad_lvl in (EventRiskLevel.VETO, EventRiskLevel.UNAVAILABLE):
        sig_evt = apply_risk_gate(_draft(), _event(bad_lvl, "fail-closed"), is_st=False)
        assert sig_evt.action == TradeAction.NO_TRADE
        assert _check_map(sig_evt)["event_risk_check"].passed is False

    sig_high = apply_risk_gate(
        _draft(),
        _event(EventRiskLevel.HIGH),
        total_equity=100_000.0,
        available_cash=100_000.0,
        config=cfg,
        is_st=False,
    )
    assert sig_high.action == TradeAction.BUY
    # 25_000 * 0.5 = 12_500 -> ~600 股
    assert sig_high.suggested_shares == 600

    # 8. 小资金不足 100 股（包含 5 元最低佣金预留）-> NO_TRADE
    sig_poor = apply_risk_gate(
        _draft(entry_ref=10.0, raw_close=10.0, stop_loss=9.5, stop_distance=0.5, tp1=11.0, tp2=11.75),
        _event(),
        total_equity=100_000.0,
        available_cash=1_005.0,
        is_st=False,
    )
    assert sig_poor.action == TradeAction.NO_TRADE
    assert sig_poor.suggested_shares == 0
    assert "insufficient_capital_for_one_lot" in _check_map(sig_poor)["position_sizing_check"].detail

    # 无 Setup 时即使全部风控通过也只能 NO_TRADE
    sig_no_setup = apply_risk_gate(_draft(has_setup=False, setup_type="NONE"), _event(), is_st=False)
    assert sig_no_setup.action == TradeAction.NO_TRADE


@pytest.mark.unit
def test_holding_position_state_machine_hold_trailing_and_sell_triggers():
    pos = PositionState(
        ticker="600519.SH",
        shares=500,
        available_shares=500,
        entry_date="2026-09-20",
        entry_price=19.0,
        current_stop_loss=18.0,
        tp1=24.0,
        tp2=26.0,
        highest_since_entry=20.0,
        holding_days=5,
    )

    # 1. HOLD 且移动止损随新高上移 (highest=21.5 - 2*0.6 = 20.3 > 18.0)
    sig_hold_up = apply_risk_gate(
        _draft(raw_high=21.5, raw_close=21.2, atr14_raw=0.6),
        _event(),
        position=pos,
        is_st=False,
    )
    assert sig_hold_up.action == TradeAction.HOLD
    assert sig_hold_up.updated_position is not None
    assert sig_hold_up.updated_position.highest_since_entry == pytest.approx(21.5)
    assert sig_hold_up.updated_position.current_stop_loss == pytest.approx(20.3)

    # 2. 价格回落但未跌破止损，移动止损绝不下移
    pos_raised = sig_hold_up.updated_position
    sig_hold_flat = apply_risk_gate(
        _draft(raw_high=20.8, raw_close=20.5, atr14_raw=0.6),
        _event(),
        position=pos_raised,
        is_st=False,
    )
    assert sig_hold_flat.action == TradeAction.HOLD
    assert sig_hold_flat.updated_position.current_stop_loss == pytest.approx(20.3)

    # 3. 三个 SELL 触发条件：Close < stop / BEAR_TREND / Event VETO
    assert apply_risk_gate(_draft(raw_close=20.2), _event(), position=pos_raised, is_st=False).action == TradeAction.SELL
    assert apply_risk_gate(
        _draft(stock_regime=MarketRegime.BEAR_TREND, raw_close=21.0),
        _event(),
        position=pos_raised,
        is_st=False,
    ).action == TradeAction.SELL
    assert apply_risk_gate(
        _draft(raw_close=21.0),
        _event(EventRiskLevel.VETO),
        position=pos_raised,
        is_st=False,
    ).action == TradeAction.SELL

    # 4. 取消默认 20 天强平：持仓满 20 天且未盈利时 HOLD 并产出 stagnation_warning
    sig_stag = apply_risk_gate(
        _draft(raw_high=19.2, raw_close=18.9, atr14_raw=0.4),
        _event(),
        position=pos.model_copy(update={"holding_days": 20, "current_stop_loss": 18.0}),
        is_st=False,
    )
    assert sig_stag.action == TradeAction.HOLD
    assert sig_stag.updated_position is not None
    assert sig_stag.updated_position.stagnation_warning is True
    assert any("低效持仓重估" in w for w in sig_stag.warnings)

    # 5. TP1 触发减半 + 保本止损，TP2 触发全平
    sig_tp1 = apply_risk_gate(
        _draft(raw_high=24.2, raw_close=24.0, atr14_raw=0.6),
        _event(),
        position=pos,
        is_st=False,
    )
    assert sig_tp1.action == TradeAction.REDUCE
    assert sig_tp1.suggested_shares == 200
    assert sig_tp1.updated_position is not None
    assert sig_tp1.updated_position.tp1_hit is True
    assert sig_tp1.updated_position.current_stop_loss == pytest.approx(19.0)

    sig_tp2 = apply_risk_gate(
        _draft(raw_high=26.2, raw_close=26.0, atr14_raw=0.6),
        _event(),
        position=sig_tp1.updated_position.model_copy(update={"shares": 300, "available_shares": 300}),
        is_st=False,
    )
    assert sig_tp2.action == TradeAction.SELL
    assert sig_tp2.suggested_shares == 300
