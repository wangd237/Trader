"""Tests for Ticket 5: PlanService queries, cancellation, next_trading_day, and transactional swap."""
from __future__ import annotations

from contextlib import closing
from decimal import Decimal

import pytest

from tradingagents.platform.account_service import AccountService
from tradingagents.platform.db import connect_db, migrate_db
from tradingagents.platform.paths import resolve_platform_paths
from tradingagents.platform.plan_service import PlanService, PlanSwapError, next_trading_day
from tradingagents.platform.watchlist_service import WatchlistService
from tradingagents.quant.models import PortfolioRiskConfig


def _seed_plan(
    db_path,
    *,
    ticker: str,
    status: str,
    entry_ref: str,
    stop_loss: str,
    suggested_shares: int = 0,
    suggested_notional: str = "0.00",
    reserved_cash: str = "0.00",
    risk_amount: str = "0.00",
) -> int:
    with closing(connect_db(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO signals (ticker, trade_date, engine_kind, action, score, rr_ratio, "
            "entry_ref, stop_loss, tp1, tp2, event_risk_level, payload_json, created_at) "
            "VALUES (?, '2026-12-07', 'ENTRY', 'BUY', 85.0, 2.0, ?, ?, '25.00', '28.00', "
            "'NONE', '{\"regime_scale\": 1.0, \"event_scale\": 1.0}', '2026-12-07T15:30:00Z')",
            (ticker, entry_ref, stop_loss),
        )
        sig_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO trade_plans (account_id, signal_id, ticker, trade_date, valid_for_date, "
            "direction, status, entry_ref, stop_loss, tp1, tp2, suggested_shares, "
            "suggested_notional, reserved_cash, risk_amount, created_at, updated_at) "
            "VALUES (1, ?, ?, '2026-12-07', '2026-12-08', 'BUY', ?, ?, ?, '25.00', '28.00', ?, ?, ?, ?, "
            "'2026-12-07T15:30:00Z', '2026-12-07T15:30:00Z')",
            (
                sig_id,
                ticker,
                status,
                entry_ref,
                stop_loss,
                suggested_shares,
                suggested_notional,
                reserved_cash,
                risk_amount,
            ),
        )
        plan_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute("COMMIT")
        return plan_id


@pytest.mark.unit
def test_next_trading_day_skips_weekends():
    assert next_trading_day("2026-12-04") == "2026-12-07"  # Friday -> Monday
    assert next_trading_day("2026-12-05") == "2026-12-07"  # Saturday -> Monday
    assert next_trading_day("2026-12-07") == "2026-12-08"  # Monday -> Tuesday


@pytest.mark.unit
def test_plan_swap_success_and_atomic_rollback_on_budget_failure(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)

    acct_svc = AccountService(paths.db_path)
    acct_svc.init_account(
        initial_cash="25000.00",
        trade_date="2026-12-01",
        portfolio_risk_config=PortfolioRiskConfig(
            max_total_position_pct=0.80,
            max_single_position_pct=0.80,
            max_industry_pct=0.80,
            max_portfolio_risk_pct=0.20,
        ),
    )
    wl = WatchlistService(paths.db_path)
    wl.add_item("600519.SH", industry="白酒")
    wl.add_item("300750.SZ", industry="电池")
    wl.add_item("688981.SH", industry="半导体")

    plan_a = _seed_plan(
        paths.db_path,
        ticker="600519.SH",
        status="ACTIVE",
        entry_ref="20.00",
        stop_loss="19.50",
        suggested_shares=1000,
        suggested_notional="20000.00",
        reserved_cash="20005.20",
        risk_amount="500.00",
    )
    plan_b = _seed_plan(
        paths.db_path,
        ticker="300750.SZ",
        status="BUDGET_BLOCKED",
        entry_ref="15.00",
        stop_loss="14.50",
    )
    # Plan C requires 300.00 * 100 = 30000 > 25000 cash even after freeing plan B!
    plan_c = _seed_plan(
        paths.db_path,
        ticker="688981.SH",
        status="BUDGET_BLOCKED",
        entry_ref="300.00",
        stop_loss="290.00",
    )

    svc = PlanService(paths.db_path)
    activated_b, cancelled_a = svc.swap_plans(target_plan_id=plan_b, source_plan_id=plan_a)
    assert cancelled_a.status == "CANCELLED"
    assert activated_b.status == "ACTIVE"
    assert activated_b.suggested_shares >= 100
    assert activated_b.reserved_cash > Decimal("0.00")

    # Attempting to swap C for B must fail and roll back cleanly -> B stays ACTIVE, C stays BUDGET_BLOCKED
    with pytest.raises(PlanSwapError):
        svc.swap_plans(target_plan_id=plan_c, source_plan_id=plan_b)

    assert svc.get_plan(plan_b).status == "ACTIVE"
    assert svc.get_plan(plan_c).status == "BUDGET_BLOCKED"

    # Cancel plan B
    cancelled_b = svc.cancel_plan(plan_b, reason="放弃入场")
    assert cancelled_b.status == "CANCELLED"

    # Past-valid_for_date plans auto-expire on list_plans
    expired_list = svc.list_plans(as_of_date="2026-12-10")
    plan_c_after = next(p for p in expired_list if p.id == plan_c)
    assert plan_c_after.status == "EXPIRED"
