"""Integration tests for Ticket 5: EODScanner, tiered announcements, sequential budget allocation, and adj_factor."""
from __future__ import annotations

from contextlib import closing
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from tradingagents.platform.account_service import AccountService
from tradingagents.platform.db import connect_db, migrate_db
from tradingagents.platform.paths import resolve_platform_paths
from tradingagents.platform.plan_service import PlanService
from tradingagents.platform.scanner import (
    EODScanner,
    ScanAlreadyRunningError,
    cleanup_stale_scans,
)
from tradingagents.platform.watchlist_service import WatchlistService
from tradingagents.quant.models import MarketRegime, PortfolioRiskConfig, QuantSignalDraft


def _make_ohlcv_pair(
    n_days: int = 100,
    *,
    raw_close: float = 20.0,
    adj_factor: float = 1.0,
    end_date: str = "2026-12-07",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range(end=end_date, periods=n_days)
    idx_close = 3500.0 * (1.001 ** np.arange(n_days))
    index_df = pd.DataFrame(
        {
            "Date": dates,
            "Open": idx_close * 0.998,
            "High": idx_close * 1.005,
            "Low": idx_close * 0.995,
            "Close": idx_close,
            "Volume": np.full(n_days, 1e9),
            "Amount": np.full(n_days, 3e11),
        }
    )
    closes = np.full(n_days, raw_close)
    vol = np.full(n_days, 5_000_000.0)
    stock_df = pd.DataFrame(
        {
            "Date": dates,
            "Open": closes * 0.998,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": vol,
            "Amount": closes * vol,
            "HfqOpen": closes * 0.998 * adj_factor,
            "HfqHigh": closes * 1.01 * adj_factor,
            "HfqLow": closes * 0.99 * adj_factor,
            "HfqClose": closes * adj_factor,
            "AdjFactor": np.full(n_days, adj_factor),
        }
    )
    return stock_df, index_df


def _draft_for(
    ticker: str,
    trade_date: str,
    *,
    has_setup: bool,
    score: float = 80.0,
    rr_ratio: float = 2.0,
    raw_close: float = 20.0,
    stop_loss: float = 19.0,
    adj_factor: float = 1.0,
) -> QuantSignalDraft:
    return QuantSignalDraft(
        ticker=ticker,
        trade_date=trade_date,
        stock_regime=MarketRegime.BULL_TREND,
        market_regime=MarketRegime.BULL_TREND,
        index_symbol="000300.SH",
        setup_type="PULLBACK" if has_setup else "NONE",
        has_setup=has_setup,
        raw_open=raw_close,
        raw_high=raw_close * 1.01,
        raw_low=raw_close * 0.99,
        raw_close=raw_close,
        prev_raw_close=raw_close,
        adj_factor=adj_factor,
        entry_ref=raw_close,
        entry_upper=round(raw_close * 1.03, 2),
        stop_loss=stop_loss,
        stop_distance=round(raw_close - stop_loss, 2),
        stop_distance_valid=True,
        tp1=round(raw_close + 2 * (raw_close - stop_loss), 2),
        tp2=round(raw_close + 3.5 * (raw_close - stop_loss), 2),
        rr_ratio=rr_ratio,
        atr14_hfq=0.5 * adj_factor,
        atr14_raw=0.5,
        adx14=25.0,
        rsi14=55.0,
        bias_ma20=0.02,
        volume_ratio_20=1.2,
        avg_turnover_20d=120_000_000.0,
        rs20=0.05,
        rs60=0.08,
        available_bars=100,
        score=score,
    )


@pytest.mark.unit
def test_tiered_announcement_screening_only_checks_held_and_setup_candidates(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)

    acct_svc = AccountService(paths.db_path)
    acct_svc.init_account(initial_cash="200000.00", trade_date="2026-12-01")
    acct_svc.record_execution(
        ticker="600519.SH",
        direction="BUY",
        shares=200,
        price="20.00",
        trade_date="2026-12-01",
        commission="5.00",
        init_stop_loss="18.50",
        init_tp1="23.00",
        init_tp2="25.00",
    )

    wl_svc = WatchlistService(paths.db_path)
    wl_svc.add_item("600519.SH", name="茅台", industry="白酒")
    wl_svc.add_item("300750.SZ", name="宁德", industry="电池")
    other_tickers = [f"00000{i}.SZ" for i in range(1, 9)]
    for sym in other_tickers:
        wl_svc.add_item(sym, name=sym, industry="银行")

    stock_df, index_df = _make_ohlcv_pair(end_date="2026-12-07")
    ann_called: list[str] = []

    def fake_ann_fetcher(sym: str, start: str, end: str):
        ann_called.append(sym)
        return []

    def fake_quant_eval(ind_df, index_df=None, *, ticker, index_symbol, trade_date=None, row_idx=None, config=None, is_st=False):
        return _draft_for(
            ticker,
            "2026-12-07",
            has_setup=(ticker == "300750.SZ"),
            score=85.0 if ticker == "300750.SZ" else 40.0,
        )

    scanner = EODScanner(
        paths.db_path,
        cache_dir=paths.market_cache_dir,
        dual_ohlcv_loader=lambda sym, s, e, cache_dir=None: stock_df,
        index_ohlcv_loader=lambda idx, s, e, cache_dir=None: index_df,
        announcements_fetcher=fake_ann_fetcher,
        profile_loader=lambda sym: {"symbol": sym, "company_name": sym, "industry": "UNKNOWN", "is_st": False},
        quant_evaluator=fake_quant_eval,
    )

    run = scanner.run_scan(trade_date="2026-12-07", trigger_source="CLI", use_llm=False)
    assert run.status == "COMPLETED"
    assert run.total_symbols == 10
    assert run.succeeded_symbols == 10
    assert set(ann_called) == {"600519.SH", "300750.SZ"}

    with closing(connect_db(paths.db_path)) as conn:
        rows = conn.execute("SELECT ticker, event_risk_level FROM signals WHERE scan_run_id = ?", (run.id,)).fetchall()
        ev_map = {r["ticker"]: r["event_risk_level"] for r in rows}
        for sym in other_tickers:
            assert ev_map[sym] == "NOT_CHECKED_NO_SETUP"

    # Equity snapshot written automatically
    snaps = acct_svc.list_equity_snapshots()
    assert len(snaps) == 1
    assert snaps[0].trade_date == "2026-12-07"


@pytest.mark.unit
def test_sequential_budget_allocation_priority_and_superseding(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)

    acct_svc = AccountService(paths.db_path)
    # 25000 cash -> with max_single_position_pct=0.80, max_total_position_pct=0.80,
    # 1st stock uses ~20000 (1000 shares @ 20), leaving < 2000 cash -> 2nd & 3rd become BUDGET_BLOCKED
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

    wl_svc = WatchlistService(paths.db_path)
    wl_svc.add_item("600519.SH", industry="白酒")
    wl_svc.add_item("300750.SZ", industry="电池")
    wl_svc.add_item("000001.SZ", industry="银行")

    stock_df, index_df = _make_ohlcv_pair(raw_close=20.0, end_date="2026-12-07")
    scores = {"600519.SH": 70.0, "300750.SZ": 92.0, "000001.SZ": 82.0}

    def fake_quant_eval(ind_df, index_df=None, *, ticker, index_symbol, trade_date=None, row_idx=None, config=None, is_st=False):
        return _draft_for(
            ticker,
            trade_date or "2026-12-07",
            has_setup=True,
            score=scores[ticker],
            raw_close=20.0,
            stop_loss=19.8,  # tight stop so risk budget doesn't cap below 1000 shares
        )

    scanner = EODScanner(
        paths.db_path,
        cache_dir=paths.market_cache_dir,
        dual_ohlcv_loader=lambda sym, s, e, cache_dir=None: stock_df,
        index_ohlcv_loader=lambda idx, s, e, cache_dir=None: index_df,
        announcements_fetcher=lambda sym, s, e: [],
        profile_loader=lambda sym: {"symbol": sym, "company_name": sym, "industry": "UNKNOWN", "is_st": False},
        quant_evaluator=fake_quant_eval,
    )

    run1 = scanner.run_scan(trade_date="2026-12-07", trigger_source="CLI", use_llm=False)
    assert run1.status == "COMPLETED"

    plan_svc = PlanService(paths.db_path)
    plans1 = {p.ticker: p for p in plan_svc.list_plans()}
    assert plans1["300750.SZ"].status == "ACTIVE"
    assert plans1["300750.SZ"].priority_rank == 1
    assert plans1["300750.SZ"].suggested_shares >= 100
    assert plans1["300750.SZ"].valid_for_date == "2026-12-08"

    assert plans1["000001.SZ"].status == "BUDGET_BLOCKED"
    assert plans1["000001.SZ"].block_reason != ""
    assert plans1["600519.SH"].status == "BUDGET_BLOCKED"

    # Re-scan supersedes previous ACTIVE/BUDGET_BLOCKED plans with superseded_by_id links
    old_active_id = plans1["300750.SZ"].id
    run2 = scanner.run_scan(trade_date="2026-12-07", trigger_source="CLI", use_llm=False)
    assert run2.status == "COMPLETED"
    all_plans = plan_svc.list_plans()
    old_plan = next(p for p in all_plans if p.id == old_active_id)
    assert old_plan.status == "SUPERSEDED"
    assert old_plan.superseded_by_id is not None


@pytest.mark.unit
def test_ex_dividend_adj_factor_change_scales_anchors_before_exit_eval(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)

    acct_svc = AccountService(paths.db_path)
    acct_svc.init_account(initial_cash="100000.00", trade_date="2026-12-01")
    acct_svc.record_execution(
        ticker="600519.SH",
        direction="BUY",
        shares=200,
        price="20.00",
        trade_date="2026-12-01",
        commission="5.00",
        init_stop_loss="18.50",
        init_tp1="23.00",
        init_tp2="25.00",
    )
    acct_svc.update_position_risk_levels("600519.SH", last_adj_factor="1.0")

    # Ex-date 10-for-10 split: raw_close drops to 10.00 while adj_factor doubles to 2.0
    stock_df, index_df = _make_ohlcv_pair(raw_close=10.0, adj_factor=2.0, end_date="2026-12-07")

    scanner = EODScanner(
        paths.db_path,
        cache_dir=paths.market_cache_dir,
        dual_ohlcv_loader=lambda sym, s, e, cache_dir=None: stock_df,
        index_ohlcv_loader=lambda idx, s, e, cache_dir=None: index_df,
        announcements_fetcher=lambda sym, s, e: [],
        profile_loader=lambda sym: {"symbol": sym, "company_name": "茅台", "industry": "白酒", "is_st": False},
        quant_evaluator=lambda ind_df, index_df=None, **kw: _draft_for(
            "600519.SH", "2026-12-07", has_setup=False, raw_close=10.0, stop_loss=9.0, adj_factor=2.0
        ),
    )
    run = scanner.run_scan(trade_date="2026-12-07", trigger_source="CLI", use_llm=False)
    assert run.status == "COMPLETED"

    pos = acct_svc.list_positions()[0]
    # Scaled stop = 18.50 * (1.0 / 2.0) = 9.25 -> raw_close 10.00 > 9.25 -> NO false SELL plan!
    assert pos.current_stop_loss == Decimal("9.25")
    assert pos.tp1 == Decimal("11.50")
    assert pos.tp2 == Decimal("12.50")
    assert pos.last_adj_factor == "2.0"
    assert PlanService(paths.db_path).list_plans(status="ACTIVE") == []


@pytest.mark.unit
def test_single_flight_lock_stale_recovery_and_fail_closed_events(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)

    acct_svc = AccountService(paths.db_path)
    acct_svc.init_account(initial_cash="100000.00", trade_date="2026-12-01")
    WatchlistService(paths.db_path).add_item("600519.SH", industry="白酒")

    # Simulate an orphan RUNNING scan left behind by a crash
    with closing(connect_db(paths.db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO scan_runs (trade_date, trigger_source, use_llm, status, started_at) "
            "VALUES ('2026-12-07', 'WEB', 0, 'RUNNING', '2026-12-07T08:00:00Z')"
        )
        conn.execute("COMMIT")

    stock_df, index_df = _make_ohlcv_pair(end_date="2026-12-07")
    scanner = EODScanner(
        paths.db_path,
        cache_dir=paths.market_cache_dir,
        dual_ohlcv_loader=lambda sym, s, e, cache_dir=None: stock_df,
        index_ohlcv_loader=lambda idx, s, e, cache_dir=None: index_df,
        announcements_fetcher=lambda sym, s, e: (_ for _ in ()).throw(RuntimeError("CNINFO down")),
        profile_loader=lambda sym: {"symbol": sym, "company_name": "茅台", "industry": "白酒", "is_st": False},
        quant_evaluator=lambda ind_df, index_df=None, **kw: _draft_for("600519.SH", "2026-12-07", has_setup=True),
    )

    with pytest.raises(ScanAlreadyRunningError):
        scanner.run_scan(trade_date="2026-12-07", trigger_source="CLI")

    assert cleanup_stale_scans(paths.db_path) == 1

    # Now scan runs, but CNINFO failure must Fail-Closed -> UNAVAILABLE and ZERO ACTIVE BUY plans
    run = scanner.run_scan(trade_date="2026-12-07", trigger_source="CLI")
    assert run.status == "COMPLETED"
    assert PlanService(paths.db_path).list_plans(status="ACTIVE") == []
    with closing(connect_db(paths.db_path)) as conn:
        row = conn.execute("SELECT action, event_risk_level FROM signals WHERE scan_run_id = ?", (run.id,)).fetchone()
        assert row["event_risk_level"] == "UNAVAILABLE"
        assert row["action"] == "NO_TRADE"


@pytest.mark.unit
def test_failed_symbol_in_scan_preserves_existing_active_plan(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform_fail_keep")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)

    acct_svc = AccountService(paths.db_path)
    acct_svc.init_account(initial_cash="100000.00", trade_date="2026-12-01")
    WatchlistService(paths.db_path).add_item("600519.SH", industry="白酒")

    stock_df, index_df = _make_ohlcv_pair(end_date="2026-12-07")
    scanner_ok = EODScanner(
        paths.db_path,
        cache_dir=paths.market_cache_dir,
        dual_ohlcv_loader=lambda sym, s, e, cache_dir=None: stock_df,
        index_ohlcv_loader=lambda idx, s, e, cache_dir=None: index_df,
        announcements_fetcher=lambda sym, s, e: [],
        profile_loader=lambda sym: {"symbol": sym, "company_name": "茅台", "industry": "白酒", "is_st": False},
        quant_evaluator=lambda ind_df, index_df=None, **kw: _draft_for("600519.SH", "2026-12-07", has_setup=True),
    )
    scanner_ok.run_scan(trade_date="2026-12-07", trigger_source="CLI")
    active_before = PlanService(paths.db_path).list_plans(status="ACTIVE")
    assert len(active_before) == 1

    # Next scan fails to fetch OHLCV for 600519.SH -> existing ACTIVE plan MUST remain ACTIVE (not SUPERSEDED)
    scanner_fail = EODScanner(
        paths.db_path,
        cache_dir=paths.market_cache_dir,
        dual_ohlcv_loader=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("vendor timeout")),
        index_ohlcv_loader=lambda idx, s, e, cache_dir=None: index_df,
        announcements_fetcher=lambda sym, s, e: [],
    )
    run_fail = scanner_fail.run_scan(trade_date="2026-12-07", trigger_source="CLI")
    assert run_fail.status == "FAILED"
    active_after = PlanService(paths.db_path).list_plans(status="ACTIVE")
    assert len(active_after) == 1
    assert active_after[0].id == active_before[0].id
