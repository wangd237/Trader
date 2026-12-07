"""Integration tests for Ticket 3: AccountService, SQLite ledger persistence, TWR, and CLI."""
from __future__ import annotations

from contextlib import closing
from decimal import Decimal

import pytest
from typer.testing import CliRunner

import cli.main as cli_main
from tradingagents.platform.account_service import AccountService
from tradingagents.platform.db import connect_db, migrate_db
from tradingagents.platform.ledger import LedgerValidationError
from tradingagents.platform.paths import resolve_platform_paths


def _setup_service(tmp_path) -> tuple[AccountService, object]:
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)
    return AccountService(paths.db_path), paths


@pytest.mark.unit
def test_account_lifecycle_void_rollback_and_risk_anchor_isolation(tmp_path):
    svc, paths = _setup_service(tmp_path)

    acct = svc.init_account(initial_cash="100000.00", trade_date="2026-12-01")
    assert acct.cash == Decimal("100000.00")

    # Buy stock A with initial risk anchors
    buy_a = svc.record_execution(
        ticker="600519.SH",
        direction="BUY",
        shares=400,
        price="20.00",
        trade_date="2026-12-01",
        executed_at="2026-12-01T10:00:00",
        commission="5.00",
        init_stop_loss="18.50",
        init_tp1="23.00",
        init_tp2="25.00",
    )
    # Simulate scanner / user raising trailing stop and TP1 hit on stock A
    svc.update_position_risk_levels(
        "600519.SH",
        current_stop_loss="19.80",
        highest_since_entry="22.10",
        tp1_hit=True,
    )

    # Record a wrong execution on stock B, then void it -> stock A's dynamic risk anchors stay untouched
    wrong_b = svc.record_execution(
        ticker="000001.SZ",
        direction="BUY",
        shares=1000,
        price="10.00",
        trade_date="2026-12-02",
        executed_at="2026-12-02T10:00:00",
        commission="5.00",
        init_stop_loss="9.20",
    )
    positions_after_b = {p.ticker: p for p in svc.list_positions(as_of_date="2026-12-02")}
    assert "000001.SZ" in positions_after_b
    assert positions_after_b["600519.SH"].current_stop_loss == Decimal("19.80")
    assert positions_after_b["600519.SH"].highest_since_entry == Decimal("22.10")
    assert positions_after_b["600519.SH"].tp1_hit is True
    assert positions_after_b["600519.SH"].available_shares == 400
    assert positions_after_b["000001.SZ"].available_shares == 0

    svc.void_execution(wrong_b.id, reason="录入错单")
    positions_after_void_b = {p.ticker: p for p in svc.list_positions(as_of_date="2026-12-02")}
    assert "000001.SZ" not in positions_after_void_b
    assert positions_after_void_b["600519.SH"].current_stop_loss == Decimal("19.80")
    assert positions_after_void_b["600519.SH"].highest_since_entry == Decimal("22.10")
    assert positions_after_void_b["600519.SH"].tp1_hit is True

    # Sell 200 shares of A; then attempting to void A's original BUY must fail and roll back cleanly
    sell_a1 = svc.record_execution(
        ticker="600519.SH",
        direction="SELL",
        shares=200,
        price="22.00",
        trade_date="2026-12-03",
        executed_at="2026-12-03T10:00:00",
        commission="5.00",
        stamp_duty="2.20",
    )
    cash_before_bad_void = svc.get_account_summary().cash
    with pytest.raises(LedgerValidationError):
        svc.void_execution(buy_a.id, reason="非法作废测试")
    assert svc.get_account_summary().cash == cash_before_bad_void
    assert svc.list_positions()[0].shares == 200

    # Sell remaining 200 shares -> position row must be deleted from positions table
    assert sell_a1.id > 0
    svc.record_execution(
        ticker="600519.SH",
        direction="SELL",
        shares=200,
        price="23.00",
        trade_date="2026-12-04",
        executed_at="2026-12-04T10:00:00",
        commission="5.00",
        stamp_duty="2.30",
    )
    assert svc.list_positions() == []
    with closing(connect_db(paths.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 0


@pytest.mark.unit
def test_execution_updates_bound_trade_plan_and_tp1_breakeven_stop(tmp_path):
    svc, paths = _setup_service(tmp_path)
    svc.init_account(initial_cash="100000.00", trade_date="2026-12-01")

    with closing(connect_db(paths.db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO signals (ticker, trade_date, engine_kind, action, event_risk_level, payload_json, created_at) "
            "VALUES ('600519.SH', '2026-12-01', 'ENTRY', 'BUY', 'NONE', '{}', '2026-12-01T15:30:00Z')"
        )
        sig_buy_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO trade_plans (account_id, signal_id, ticker, trade_date, valid_for_date, direction, status, "
            "entry_ref, stop_loss, tp1, tp2, suggested_shares, created_at, updated_at) "
            "VALUES (1, ?, '600519.SH', '2026-12-01', '2026-12-02', 'BUY', 'ACTIVE', "
            "'20.00', '18.50', '22.00', '24.00', 400, '2026-12-01T15:30:00Z', '2026-12-01T15:30:00Z')",
            (sig_buy_id,),
        )
        buy_plan_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute("COMMIT")

    ex1 = svc.record_execution(
        ticker="600519.SH",
        direction="BUY",
        shares=200,
        price="20.00",
        trade_date="2026-12-02",
        executed_at="2026-12-02T09:35:00",
        commission="5.00",
        init_stop_loss="18.50",
        init_tp1="22.00",
        init_tp2="24.00",
        plan_id=buy_plan_id,
    )
    with closing(connect_db(paths.db_path)) as conn:
        row = conn.execute("SELECT executed_shares, status FROM trade_plans WHERE id = ?", (buy_plan_id,)).fetchone()
        assert row["executed_shares"] == 200
        assert row["status"] == "PARTIALLY_EXECUTED"

    ex2 = svc.record_execution(
        ticker="600519.SH",
        direction="BUY",
        shares=200,
        price="20.00",
        trade_date="2026-12-02",
        executed_at="2026-12-02T10:05:00",
        commission="5.00",
        plan_id=buy_plan_id,
    )
    with closing(connect_db(paths.db_path)) as conn:
        row = conn.execute("SELECT executed_shares, status FROM trade_plans WHERE id = ?", (buy_plan_id,)).fetchone()
        assert row["executed_shares"] == 400
        assert row["status"] == "EXECUTED"

    # Voiding ex2 reverts plan to PARTIALLY_EXECUTED
    assert ex1.id > 0
    svc.void_execution(ex2.id, reason="重复录入")
    # Re-add 200 without plan so we have 400 shares, and create SELL_PARTIAL plan
    svc.record_execution(
        ticker="600519.SH",
        direction="BUY",
        shares=200,
        price="20.00",
        trade_date="2026-12-02",
        executed_at="2026-12-02T10:15:00",
        commission="5.00",
    )
    with closing(connect_db(paths.db_path)) as conn:
        row = conn.execute("SELECT executed_shares, status FROM trade_plans WHERE id = ?", (buy_plan_id,)).fetchone()
        assert row["executed_shares"] == 200
        assert row["status"] == "PARTIALLY_EXECUTED"

        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO signals (ticker, trade_date, engine_kind, action, event_risk_level, payload_json, created_at) "
            "VALUES ('600519.SH', '2026-12-03', 'POSITION', 'REDUCE', 'NONE', '{}', '2026-12-03T15:30:00Z')"
        )
        sig_sell_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO trade_plans (account_id, signal_id, ticker, trade_date, valid_for_date, direction, status, "
            "stop_loss, tp1, tp2, suggested_shares, created_at, updated_at) "
            "VALUES (1, ?, '600519.SH', '2026-12-03', '2026-12-04', 'SELL_PARTIAL', 'ACTIVE', "
            "'18.50', '22.00', '24.00', 200, '2026-12-03T15:30:00Z', '2026-12-03T15:30:00Z')",
            (sig_sell_id,),
        )
        sell_plan_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute("COMMIT")

    svc.record_execution(
        ticker="600519.SH",
        direction="SELL",
        shares=200,
        price="22.10",
        trade_date="2026-12-04",
        executed_at="2026-12-04T09:40:00",
        commission="5.00",
        stamp_duty="2.21",
        plan_id=sell_plan_id,
    )
    pos = svc.list_positions()[0]
    assert pos.tp1_hit is True
    assert pos.current_stop_loss == pos.avg_cost
    assert pos.current_stop_loss >= Decimal("20.00")


@pytest.mark.unit
def test_record_equity_snapshot_twr_unit_nav_unaffected_by_deposit(tmp_path):
    svc, _ = _setup_service(tmp_path)
    svc.init_account(initial_cash="100000.00", trade_date="2026-12-01")
    svc.record_execution(
        ticker="600519.SH",
        direction="BUY",
        shares=1000,
        price="10.00",
        trade_date="2026-12-01",
        executed_at="2026-12-01T10:00:00",
        commission="5.00",
        init_stop_loss="9.50",
    )

    snap1 = svc.record_equity_snapshot("2026-12-01", {"600519.SH": Decimal("10.00")})
    assert snap1.total_equity == Decimal("99995.00")
    assert snap1.net_inflow == Decimal("100000.00")
    assert snap1.unit_nav == Decimal("0.999950")

    # Day 2 gain +1000
    snap2 = svc.record_equity_snapshot("2026-12-02", {"600519.SH": Decimal("11.00")})
    assert snap2.total_equity == Decimal("100995.00")
    assert snap2.net_inflow == Decimal("0.00")
    assert snap2.unit_nav == Decimal("1.009950")

    # Day 3 external deposit +50000 with flat market price -> unit_nav must remain 1.009950
    svc.record_cash_flow(flow_type="DEPOSIT", amount="50000.00", trade_date="2026-12-03", note="追加资金")
    snap3 = svc.record_equity_snapshot("2026-12-03", {"600519.SH": Decimal("11.00")})
    assert snap3.net_inflow == Decimal("50000.00")
    assert snap3.total_equity == Decimal("150995.00")
    assert snap3.unit_nav == Decimal("1.009950")


@pytest.mark.unit
def test_cli_account_commands_e2e_and_fail_fast(tmp_path, monkeypatch):
    runner = CliRunner()
    monkeypatch.delenv("TRADER_DATA_DIR", raising=False)
    res_fail = runner.invoke(cli_main.app, ["account", "status"])
    assert res_fail.exit_code != 0
    assert "TRADER_DATA_DIR" in res_fail.output

    data_root = tmp_path / "cli_acct"
    monkeypatch.setenv("TRADER_DATA_DIR", str(data_root))

    r1 = runner.invoke(cli_main.app, ["account", "init", "--cash", "100000", "--date", "2026-12-01"])
    assert r1.exit_code == 0, r1.output

    r2 = runner.invoke(
        cli_main.app,
        ["account", "cashflow", "--type", "DEPOSIT", "--amount", "20000", "--date", "2026-12-02"],
    )
    assert r2.exit_code == 0, r2.output

    r3 = runner.invoke(
        cli_main.app,
        [
            "account", "exec",
            "--ticker", "600519.SH",
            "--direction", "BUY",
            "--shares", "200",
            "--price", "20.00",
            "--date", "2026-12-02",
            "--commission", "5.00",
            "--stop-loss", "18.50",
        ],
    )
    assert r3.exit_code == 0, r3.output

    r4 = runner.invoke(
        cli_main.app,
        [
            "account", "corp-action",
            "--ticker", "600519.SH",
            "--type", "CASH_DIVIDEND",
            "--date", "2026-12-03",
            "--cash-amount", "100.00",
        ],
    )
    assert r4.exit_code == 0, r4.output

    r5 = runner.invoke(cli_main.app, ["account", "status", "--as-of", "2026-12-03"])
    assert r5.exit_code == 0, r5.output
    assert "600519.SH" in r5.output
    assert "116,095.00" in r5.output or "116095.00" in r5.output

    r6 = runner.invoke(cli_main.app, ["account", "void", "--kind", "cashflow", "--id", "2", "--reason", "测试作废"])
    assert r6.exit_code == 0, r6.output
