"""Unit tests for quant domain models and A-share rules (Ticket 1)."""
from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from tradingagents.quant.ashare_rules import (
    BoardType,
    calc_adj_factor,
    calc_buy_costs,
    calc_limit_prices,
    calc_lot_shares_with_fee_reserve,
    calc_sell_costs,
    classify_board,
    hfq_to_raw,
    is_limit_down,
    is_limit_up,
    is_one_word_limit_down,
    is_one_word_limit_up,
    is_st_name,
    limit_pct,
    normalize_ashare_ticker,
    raw_to_hfq,
    round_lot_shares,
    round_price,
)
from tradingagents.quant.models import (
    BacktestReport,
    EventAssessment,
    EventRiskLevel,
    MarketRegime,
    PositionState,
    QuantSignalDraft,
    RiskCheckResult,
    StrategyConfig,
    TradeAction,
    TradeRecord,
    TradeSignal,
)


@pytest.mark.unit
def test_board_classification_and_invalid_symbols():
    assert classify_board("600519.SH") == BoardType.MAIN
    assert classify_board("600519.ss") == BoardType.MAIN
    assert classify_board("000001.SZ") == BoardType.MAIN
    assert classify_board("002594.SZ") == BoardType.MAIN
    assert classify_board("300750.SZ") == BoardType.CHINEXT
    assert classify_board("301269.SZ") == BoardType.CHINEXT
    assert classify_board("688981.SH") == BoardType.STAR
    assert classify_board("689009.SH") == BoardType.STAR
    assert classify_board("430047.BJ") == BoardType.BSE
    assert classify_board("830799.BJ") == BoardType.BSE
    assert classify_board("870204.BJ") == BoardType.BSE
    assert classify_board("920001.BJ") == BoardType.BSE

    for bad in ("AAPL", "0700.HK", "300750.SH", "600519.SZ", "688981.SZ", "830799.SH", "999999.SH", ""):
        with pytest.raises(ValueError):
            classify_board(bad)


@pytest.mark.unit
def test_user_ticker_normalization_keeps_board_validation_strict():
    for raw, expected in (
        ("603259", "603259.SH"),
        ("000001", "000001.SZ"),
        ("300750", "300750.SZ"),
        ("688981", "688981.SH"),
        ("830799", "830799.BJ"),
        (" 603259.ss ", "603259.SH"),
    ):
        assert normalize_ashare_ticker(raw) == expected
    for invalid in ("123456", "603259.SZ", "60325", "603259x"):
        with pytest.raises(ValueError):
            normalize_ashare_ticker(invalid)


@pytest.mark.unit
def test_st_name_detection():
    assert is_st_name("ST沪科") is True
    assert is_st_name("*ST康美") is True
    assert is_st_name("st_test") is True
    assert is_st_name("退市海润") is True
    assert is_st_name("贵州茅台") is False
    assert is_st_name("") is False


@pytest.mark.unit
def test_limit_pct_by_board_date_and_st():
    # 主板：10%，ST 5%
    assert limit_pct("600519.SH", "2026-09-30", is_st=False) == Decimal("0.10")
    assert limit_pct("600519.SH", "2026-09-30", is_st=True) == Decimal("0.05")
    assert limit_pct("000001.SZ", "2020-08-20", is_st=True) == Decimal("0.05")

    # 创业板：2020-08-24 注册制分界（之前 10% / ST 5%，之后含 ST 均为 20%）
    assert limit_pct("300750.SZ", "2020-08-21", is_st=False) == Decimal("0.10")
    assert limit_pct("300750.SZ", "2020-08-21", is_st=True) == Decimal("0.05")
    assert limit_pct("300750.SZ", "2020-08-24", is_st=False) == Decimal("0.20")
    assert limit_pct("300750.SZ", "2020-08-24", is_st=True) == Decimal("0.20")
    assert limit_pct("301269.SZ", "2026-09-30", is_st=True) == Decimal("0.20")

    # 科创板：含 ST 均为 20%
    assert limit_pct("688981.SH", "2026-09-30", is_st=False) == Decimal("0.20")
    assert limit_pct("688981.SH", "2026-09-30", is_st=True) == Decimal("0.20")

    # 北交所：30%
    assert limit_pct("830799.BJ", "2026-09-30", is_st=False) == Decimal("0.30")
    assert limit_pct("830799.BJ", "2026-09-30", is_st=True) == Decimal("0.30")


@pytest.mark.unit
def test_limit_prices_decimal_round_half_up_boundaries():
    # 10.05 * 1.10 = 11.055 -> ROUND_HALF_UP => 11.06
    # 10.05 * 0.90 = 9.045  -> ROUND_HALF_UP => 9.05
    up, down = calc_limit_prices("600519.SH", 10.05, "2026-09-30")
    assert up == 11.06
    assert down == 9.05

    # 10.04 * 1.10 = 11.044 -> 11.04; 10.04 * 0.90 = 9.036 -> 9.04
    up2, down2 = calc_limit_prices("000001.SZ", 10.04, "2026-09-30")
    assert up2 == 11.04
    assert down2 == 9.04

    # 科创板 20%
    up_star, down_star = calc_limit_prices("688981.SH", 25.025, "2026-09-30")
    # 25.025 * 1.20 = 30.030 -> 30.03; 25.025 * 0.80 = 20.020 -> 20.02
    assert up_star == 30.03
    assert down_star == 20.02

    # 北交所 30%
    up_bse, down_bse = calc_limit_prices("920001.BJ", 10.05, "2026-09-30")
    # 10.05 * 1.30 = 13.065 -> 13.07; 10.05 * 0.70 = 7.035 -> 7.04
    assert up_bse == 13.07
    assert down_bse == 7.04

    for bad_price in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            calc_limit_prices("600519.SH", bad_price, "2026-09-30")


@pytest.mark.unit
def test_limit_and_one_word_board_detection():
    # prev_close = 10.00 -> limit_up = 11.00, limit_down = 9.00
    assert is_limit_up(11.00, 11.00) is True
    assert is_limit_up(10.99, 11.00) is False
    assert is_limit_down(9.00, 9.00) is True
    assert is_limit_down(9.01, 9.00) is False

    # 一字涨停 vs 盘中开板涨停
    assert is_one_word_limit_up(11.00, 11.00, 11.00, 11.00, 11.00) is True
    assert is_one_word_limit_up(10.50, 11.00, 10.45, 11.00, 11.00) is False
    assert is_one_word_limit_up(10.99, 10.99, 10.99, 10.99, 11.00) is False

    # 一字跌停 vs 盘中撬板跌停
    assert is_one_word_limit_down(9.00, 9.00, 9.00, 9.00, 9.00) is True
    assert is_one_word_limit_down(9.20, 9.25, 9.00, 9.00, 9.00) is False
    assert is_one_word_limit_down(9.01, 9.01, 9.01, 9.01, 9.00) is False


@pytest.mark.unit
def test_adj_factor_and_price_mapping():
    factor = calc_adj_factor(hfq_close=300.0, raw_close=15.0)
    assert factor == pytest.approx(20.0)
    # 300.31 / 20.0 = 15.0155 -> ROUND_HALF_UP => 15.02
    assert hfq_to_raw(300.31, factor) == 15.02
    assert raw_to_hfq(15.0, factor) == pytest.approx(300.0)
    assert round_price(12.345) == 12.35

    for bad_hfq, bad_raw in ((0.0, 10.0), (10.0, 0.0), (-1.0, 10.0), (float("nan"), 10.0)):
        with pytest.raises(ValueError):
            calc_adj_factor(bad_hfq, bad_raw)
    with pytest.raises(ValueError):
        hfq_to_raw(100.0, 0.0)


@pytest.mark.unit
def test_lot_sizing_with_fee_reserve_and_trade_costs():
    cfg = StrategyConfig()
    assert round_lot_shares(299.9) == 200
    assert round_lot_shares(99.9) == 0
    assert round_lot_shares(-10) == 0

    # 仅够买 100 股裸价 (1001 元)，但加上 5 元最低佣金会超支 -> 应拒绝为 0 股
    shares_tight = calc_lot_shares_with_fee_reserve(
        entry_ref=10.00,
        stop_dist=0.50,
        total_equity=100_000.0,
        available_cash=1_005.0,
        config=cfg,
    )
    assert shares_tight == 0

    # 资金足够覆盖滑点 + 5 元最低佣金 + 过户费 -> 100 股
    shares_ok = calc_lot_shares_with_fee_reserve(
        entry_ref=10.00,
        stop_dist=0.50,
        total_equity=100_000.0,
        available_cash=1_007.0,
        config=cfg,
    )
    assert shares_ok == 100

    # 风险预算限制：total_equity=100_000, risk=1.5% -> 1500 / 1.0 = 1500 股 -> 按 25% 上限 25_000 / ~10 = 2400 -> min=1500
    shares_risk = calc_lot_shares_with_fee_reserve(
        entry_ref=10.00,
        stop_dist=1.00,
        total_equity=100_000.0,
        available_cash=100_000.0,
        config=cfg,
    )
    assert shares_risk == 1500

    # 买入成本：无印花税，最低佣金 5 元，过户费 0.001%
    buy_cost = calc_buy_costs(price=10.0, shares=100, config=cfg)
    assert buy_cost.notional == pytest.approx(1000.0)
    assert buy_cost.commission == pytest.approx(5.0)
    assert buy_cost.stamp_duty == pytest.approx(0.0)
    assert buy_cost.transfer_fee == pytest.approx(0.01)
    assert buy_cost.total_fee == pytest.approx(5.01)

    # 卖出成本：含 0.05% 印花税 + 佣金（>=5元） + 0.001% 过户费
    sell_cost = calc_sell_costs(price=100.0, shares=500, config=cfg)
    assert sell_cost.notional == pytest.approx(50_000.0)
    assert sell_cost.commission == pytest.approx(12.5)
    assert sell_cost.stamp_duty == pytest.approx(25.0)
    assert sell_cost.transfer_fee == pytest.approx(0.5)
    assert sell_cost.total_fee == pytest.approx(38.0)


@pytest.mark.unit
def test_quant_domain_models_immutability_and_serialization():
    cfg = StrategyConfig()
    with pytest.raises(ValidationError):
        cfg.min_rr = 2.0  # type: ignore[misc]

    pos = PositionState(ticker="600519.SH", shares=100, entry_price=1500.0, current_stop_loss=1440.0)
    with pytest.raises(ValidationError):
        pos.shares = 200  # type: ignore[misc]

    draft = QuantSignalDraft(
        ticker="600519.SH",
        trade_date="2026-09-30",
        stock_regime=MarketRegime.BULL_TREND,
        market_regime=MarketRegime.BULL_TREND,
        index_symbol="000300.SH",
        setup_type="PULLBACK",
        has_setup=True,
        raw_close=1500.0,
        raw_open=1490.0,
        raw_high=1510.0,
        raw_low=1485.0,
        adj_factor=10.0,
        entry_ref=1500.0,
        entry_upper=1545.0,
        stop_loss=1440.0,
        stop_distance=60.0,
        stop_distance_valid=True,
        tp1=1620.0,
        tp2=1710.0,
        rr_ratio=2.0,
        available_bars=120,
    )
    event = EventAssessment(
        ticker="600519.SH",
        trade_date="2026-09-30",
        event_risk_level=EventRiskLevel.NONE,
        catalyst_score=1,
    )
    check = RiskCheckResult(rule="st_delist_check", passed=True, severity="INFO", detail="ok")
    sig = TradeSignal(
        ticker="600519.SH",
        trade_date="2026-09-30",
        action=TradeAction.BUY,
        setup_type="PULLBACK",
        stock_regime=MarketRegime.BULL_TREND,
        market_regime=MarketRegime.BULL_TREND,
        index_symbol="000300.SH",
        entry_ref=1500.0,
        entry_upper=1545.0,
        stop_loss=1440.0,
        tp1=1620.0,
        tp2=1710.0,
        rr_ratio=2.0,
        suggested_shares=100,
        suggested_notional=150000.0,
        position_pct=0.15,
        risk_amount=6000.0,
        event_assessment=event,
        risk_checks=[check],
        quant_draft=draft,
    )
    roundtrip = TradeSignal.model_validate_json(sig.model_dump_json())
    assert roundtrip.action == TradeAction.BUY

    rec = TradeRecord(
        ticker="600519.SH",
        signal_date="2026-09-30",
        entry_date="2026-10-08",
        exit_date="2026-10-15",
        shares_entered=100,
        shares_exited=100,
        entry_price=1501.5,
        exit_price=1620.0,
        gross_pnl=11850.0,
        net_pnl=11700.0,
        total_fees=150.0,
        return_pct=0.0779,
        holding_days=5,
        exit_reason="TP1_FULL",
    )
    report = BacktestReport(
        ticker="600519.SH",
        index_symbol="000300.SH",
        start_date="2025-09-30",
        end_date="2026-09-30",
        initial_capital=1_000_000.0,
        final_equity=1_011_700.0,
        total_return=0.0117,
        max_drawdown=0.02,
        total_trades=1,
        winning_trades=1,
        losing_trades=0,
        win_rate=1.0,
        low_sample_warning=True,
        survivorship_bias_warning=True,
        trades=[rec],
    )
    assert report.total_trades == 1
