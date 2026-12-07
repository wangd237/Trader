"""Unit tests for Ticket 3: Pure Decimal ledger replay engine and dynamic T+1 calculation."""
from __future__ import annotations

from decimal import Decimal

import pytest

from tradingagents.platform.ledger import (
    CashFlowRecord,
    CorporateActionRecord,
    ExecutionRecord,
    LedgerValidationError,
    compute_available_shares,
    replay_ledger,
)


@pytest.mark.unit
def test_replay_sequence_deposit_buy_add_sell_dividend_bonus_exact_decimal():
    cash_flows = [
        CashFlowRecord(id=1, flow_type="INITIAL_DEPOSIT", amount=Decimal("5000.00"), trade_date="2026-12-01"),
        # Same-day DEPOSIT (priority 2) must replay before same-day BUY (priority 3)
        CashFlowRecord(id=2, flow_type="DEPOSIT", amount=Decimal("6000.00"), trade_date="2026-12-02"),
        CashFlowRecord(id=3, flow_type="DEPOSIT", amount=Decimal("10000.00"), trade_date="2026-12-03"),
    ]
    executions = [
        ExecutionRecord(
            id=1,
            ticker="600519.SH",
            direction="BUY",
            trade_date="2026-12-02",
            executed_at="2026-12-02T10:00:00",
            shares=1000,
            price=Decimal("10.00"),
            total_fee=Decimal("5.00"),
        ),
        ExecutionRecord(
            id=2,
            ticker="600519.SH",
            direction="BUY",
            trade_date="2026-12-03",
            executed_at="2026-12-03T10:00:00",
            shares=500,
            price=Decimal("12.00"),
            total_fee=Decimal("5.00"),
        ),
        ExecutionRecord(
            id=3,
            ticker="600519.SH",
            direction="SELL",
            trade_date="2026-12-06",
            executed_at="2026-12-06T10:00:00",
            shares=800,
            price=Decimal("9.00"),
            total_fee=Decimal("8.60"),
        ),
    ]
    corp_actions = [
        CorporateActionRecord(
            id=1,
            ticker="600519.SH",
            ex_date="2026-12-04",
            action_type="CASH_DIVIDEND",
            cash_amount=Decimal("750.00"),
            share_delta=0,
        ),
        CorporateActionRecord(
            id=2,
            ticker="600519.SH",
            ex_date="2026-12-05",
            action_type="BONUS_SHARES",
            cash_amount=Decimal("0.00"),
            share_delta=500,
        ),
    ]

    res = replay_ledger(cash_flows, executions, corp_actions)

    # Buy1: 1000*10 + 5 = 10005.00; Buy2: 500*12 + 5 = 6005.00 => cost 16010.00 (1500 sh, avg 10.67)
    # Div: -750.00 => cost 15260.00 (avg 10.17); Bonus +500 => 2000 sh, avg = 15260 / 2000 = 7.63
    # Sell 800 @ 9.00 - 8.60 = 7191.40; cost_removed = 7.63 * 800 = 6104.00 => realized = +1087.40
    # Remaining: 1200 sh, total_cost = 9156.00, avg_cost = 7.63
    # Cash: 5000 + 6000 + 10000 - 10005 - 6005 + 750 + 7191.40 = 12931.40
    assert res.cash == Decimal("12931.40")
    assert res.realized_pnl_cum == Decimal("1087.40")
    pos = res.positions["600519.SH"]
    assert pos.shares == 1200
    assert pos.total_cost == Decimal("9156.00")
    assert pos.avg_cost == Decimal("7.63")
    assert pos.entry_date == "2026-12-02"
    assert pos.last_trade_date == "2026-12-06"

    # Accounting conservation identity: cash + total_cost - realized_pnl == total external net cash inflow
    net_external = Decimal("21000.00")
    assert res.cash + pos.total_cost - res.realized_pnl_cum == net_external


@pytest.mark.unit
def test_replay_rejects_negative_cash_and_negative_shares():
    # Overdraw cash
    with pytest.raises(LedgerValidationError, match="(?i)cash"):
        replay_ledger(
            [
                CashFlowRecord(id=1, flow_type="INITIAL_DEPOSIT", amount=Decimal("1000.00"), trade_date="2026-12-01"),
                CashFlowRecord(id=2, flow_type="WITHDRAW", amount=Decimal("1500.00"), trade_date="2026-12-01"),
            ],
            [],
            [],
        )

    # Oversell shares (e.g. if earlier BUY was voided)
    with pytest.raises(LedgerValidationError, match="shares"):
        replay_ledger(
            [CashFlowRecord(id=1, flow_type="INITIAL_DEPOSIT", amount=Decimal("50000.00"), trade_date="2026-12-01")],
            [
                ExecutionRecord(
                    id=1,
                    ticker="600519.SH",
                    direction="BUY",
                    trade_date="2026-12-01",
                    executed_at="2026-12-01T10:00:00",
                    shares=200,
                    price=Decimal("10.00"),
                    total_fee=Decimal("5.00"),
                ),
                ExecutionRecord(
                    id=2,
                    ticker="600519.SH",
                    direction="SELL",
                    trade_date="2026-12-02",
                    executed_at="2026-12-02T10:00:00",
                    shares=300,
                    price=Decimal("11.00"),
                    total_fee=Decimal("5.00"),
                ),
            ],
            [],
        )


@pytest.mark.unit
def test_dynamic_t1_available_shares():
    execs = [
        ExecutionRecord(
            id=1,
            ticker="600519.SH",
            direction="BUY",
            trade_date="2026-12-01",
            executed_at="2026-12-01T10:00:00",
            shares=500,
            price=Decimal("10.00"),
            total_fee=Decimal("5.00"),
        ),
        ExecutionRecord(
            id=2,
            ticker="600519.SH",
            direction="BUY",
            trade_date="2026-12-02",
            executed_at="2026-12-02T10:00:00",
            shares=300,
            price=Decimal("10.50"),
            total_fee=Decimal("5.00"),
        ),
        ExecutionRecord(
            id=3,
            ticker="600519.SH",
            direction="SELL",
            trade_date="2026-12-02",
            executed_at="2026-12-02T14:00:00",
            shares=200,
            price=Decimal("11.00"),
            total_fee=Decimal("5.00"),
        ),
    ]
    assert compute_available_shares(500, "600519.SH", "2026-12-01", execs[:1]) == 0
    assert compute_available_shares(500, "600519.SH", "2026-12-02", execs[:1]) == 500
    assert compute_available_shares(800, "600519.SH", "2026-12-02", execs[:2]) == 500
    assert compute_available_shares(600, "600519.SH", "2026-12-02", execs) == 300
    assert compute_available_shares(600, "600519.SH", "2026-12-03", execs) == 600
