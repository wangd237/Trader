"""Trade plan queries, cancellation, 5-constraint budget allocator, and atomic plan swap."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from tradingagents.platform.account_service import (
    _load_ledger_rows,
    _load_watchlist_industries,
    _require_account,
    parse_account_configs,
)
from tradingagents.platform.db import connect_db, transaction
from tradingagents.platform.ledger import ZERO, quantize_2dp, replay_ledger, validate_iso_date
from tradingagents.quant.ashare_rules import calc_buy_costs, normalize_ashare_ticker
from tradingagents.quant.models import PortfolioRiskConfig, StrategyConfig


class PlanSwapError(ValueError):
    """Raised when swapping a BUDGET_BLOCKED plan for an ACTIVE plan violates portfolio constraints."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def next_trading_day(trade_date: str) -> str:
    """Deterministically compute the next weekday (Mon-Fri) offline."""
    day = datetime.strptime(validate_iso_date(trade_date, "trade_date"), "%Y-%m-%d").date()
    nxt = day + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt.strftime("%Y-%m-%d")


@dataclass
class BudgetState:
    """Mutable running portfolio budget used during sequential candidate allocation."""

    total_equity: Decimal
    remaining_cash: Decimal
    current_exposure_notional: Decimal
    current_risk_amount: Decimal
    industry_exposure: dict[str, Decimal] = field(default_factory=dict)


@dataclass(frozen=True)
class AllocationResult:
    allocated: bool
    suggested_shares: int
    suggested_notional: Decimal
    reserved_cash: Decimal
    risk_amount: Decimal
    block_reason: str = ""
    warnings: list[str] = field(default_factory=list)


def _floor_lots(raw_shares: Decimal) -> int:
    if raw_shares < Decimal("100"):
        return 0
    return int(raw_shares // Decimal("100")) * 100


def allocate_buy_candidate(
    *,
    budget: BudgetState,
    ticker: str,
    industry: str,
    entry_ref: Decimal,
    stop_loss: Decimal,
    strategy_cfg: StrategyConfig,
    risk_cfg: PortfolioRiskConfig,
    regime_scale: float = 1.0,
    event_scale: float = 1.0,
    base_max_shares: int | None = None,
) -> AllocationResult:
    """Validate 5 account-level constraints and reserve budget in-place if >= 100 shares fit."""
    warnings: list[str] = []
    if budget.total_equity <= ZERO or entry_ref <= ZERO:
        return AllocationResult(False, 0, ZERO, ZERO, ZERO, "invalid_equity_or_entry_price")
    stop_dist = quantize_2dp(entry_ref - stop_loss)
    if stop_dist <= ZERO:
        return AllocationResult(False, 0, ZERO, ZERO, ZERO, "invalid_stop_distance")

    scale = Decimal(str(regime_scale)) * Decimal(str(event_scale))

    # 1. Single-stock cap (scaled by regime/event risk)
    single_cap_val = budget.total_equity * Decimal(str(risk_cfg.max_single_position_pct)) * scale
    single_lots = _floor_lots(single_cap_val / entry_ref)

    # 2. Per-trade risk cap from strategy_cfg
    per_trade_risk_budget = budget.total_equity * Decimal(str(strategy_cfg.max_risk_per_trade))
    per_trade_lots = _floor_lots(per_trade_risk_budget / stop_dist)

    # 3. Total portfolio position cap (default 80%)
    total_pos_room = max(
        ZERO,
        budget.total_equity * Decimal(str(risk_cfg.max_total_position_pct))
        - budget.current_exposure_notional,
    )
    total_pos_lots = _floor_lots(total_pos_room / entry_ref)

    # 4. Industry concentration cap (default 35%; skip + WARN if UNKNOWN)
    norm_ind = (industry or "").strip() or "UNKNOWN"
    if norm_ind == "UNKNOWN":
        warnings.append(f"{ticker}: industry is UNKNOWN; skipped max_industry_pct check")
        ind_lots = single_lots
    else:
        ind_used = budget.industry_exposure.get(norm_ind, ZERO)
        ind_room = max(
            ZERO,
            budget.total_equity * Decimal(str(risk_cfg.max_industry_pct)) - ind_used,
        )
        ind_lots = _floor_lots(ind_room / entry_ref)

    # 5. Portfolio total risk exposure cap (default 6%)
    risk_room = max(
        ZERO,
        budget.total_equity * Decimal(str(risk_cfg.max_portfolio_risk_pct))
        - budget.current_risk_amount,
    )
    risk_lots = _floor_lots(risk_room / stop_dist)

    limits = [single_lots, per_trade_lots, total_pos_lots, ind_lots, risk_lots]
    if base_max_shares is not None and base_max_shares > 0:
        limits.append((int(base_max_shares) // 100) * 100)
    shares = min(limits)

    # 6. Cash availability check (including buy commission + transfer fee reserve)
    reserved_cash = ZERO
    while shares >= 100:
        costs = calc_buy_costs(float(entry_ref), shares, strategy_cfg)
        needed = quantize_2dp(Decimal(shares) * entry_ref + quantize_2dp(costs.total_fee))
        if needed <= budget.remaining_cash:
            reserved_cash = needed
            break
        shares -= 100

    if shares < 100:
        reasons: list[str] = []
        if total_pos_lots < 100:
            reasons.append("max_total_position_pct")
        if ind_lots < 100 and norm_ind != "UNKNOWN":
            reasons.append(f"max_industry_pct({norm_ind})")
        if risk_lots < 100:
            reasons.append("max_portfolio_risk_pct")
        if single_lots < 100 or per_trade_lots < 100:
            reasons.append("max_single_position_or_trade_risk")
        min_lot_costs = calc_buy_costs(float(entry_ref), 100, strategy_cfg)
        min_lot_cash = quantize_2dp(Decimal(100) * entry_ref + quantize_2dp(min_lot_costs.total_fee))
        if budget.remaining_cash < min_lot_cash:
            reasons.append(f"insufficient_cash(avail={budget.remaining_cash}, need={min_lot_cash})")
        block_reason = "; ".join(reasons) or "insufficient_budget_for_one_lot"
        return AllocationResult(
            allocated=False,
            suggested_shares=0,
            suggested_notional=ZERO,
            reserved_cash=ZERO,
            risk_amount=ZERO,
            block_reason=block_reason,
            warnings=warnings,
        )

    notional = quantize_2dp(Decimal(shares) * entry_ref)
    risk_amt = quantize_2dp(Decimal(shares) * stop_dist)

    budget.remaining_cash = quantize_2dp(budget.remaining_cash - reserved_cash)
    budget.current_exposure_notional = quantize_2dp(budget.current_exposure_notional + notional)
    budget.current_risk_amount = quantize_2dp(budget.current_risk_amount + risk_amt)
    if norm_ind != "UNKNOWN":
        budget.industry_exposure[norm_ind] = quantize_2dp(
            budget.industry_exposure.get(norm_ind, ZERO) + notional
        )

    return AllocationResult(
        allocated=True,
        suggested_shares=shares,
        suggested_notional=notional,
        reserved_cash=reserved_cash,
        risk_amount=risk_amt,
        block_reason="",
        warnings=warnings,
    )


@dataclass(frozen=True)
class TradePlanView:
    id: int
    account_id: int
    scan_run_id: int | None
    signal_id: int
    ticker: str
    trade_date: str
    valid_for_date: str
    direction: str
    status: str
    priority_rank: int | None
    entry_ref: Decimal | None
    entry_upper: Decimal | None
    stop_loss: Decimal | None
    tp1: Decimal | None
    tp2: Decimal | None
    suggested_shares: int
    executed_shares: int
    suggested_notional: Decimal
    reserved_cash: Decimal
    risk_amount: Decimal
    block_reason: str
    superseded_by_id: int | None
    created_at: str
    updated_at: str


def _row_to_plan(r: sqlite3.Row) -> TradePlanView:
    return TradePlanView(
        id=int(r["id"]),
        account_id=int(r["account_id"]),
        scan_run_id=int(r["scan_run_id"]) if r["scan_run_id"] is not None else None,
        signal_id=int(r["signal_id"]),
        ticker=str(r["ticker"]),
        trade_date=str(r["trade_date"]),
        valid_for_date=str(r["valid_for_date"]),
        direction=str(r["direction"]),
        status=str(r["status"]),
        priority_rank=int(r["priority_rank"]) if r["priority_rank"] is not None else None,
        entry_ref=Decimal(str(r["entry_ref"])) if r["entry_ref"] is not None else None,
        entry_upper=Decimal(str(r["entry_upper"])) if r["entry_upper"] is not None else None,
        stop_loss=Decimal(str(r["stop_loss"])) if r["stop_loss"] is not None else None,
        tp1=Decimal(str(r["tp1"])) if r["tp1"] is not None else None,
        tp2=Decimal(str(r["tp2"])) if r["tp2"] is not None else None,
        suggested_shares=int(r["suggested_shares"]),
        executed_shares=int(r["executed_shares"]),
        suggested_notional=Decimal(str(r["suggested_notional"])),
        reserved_cash=Decimal(str(r["reserved_cash"])),
        risk_amount=Decimal(str(r["risk_amount"])),
        block_reason=str(r["block_reason"]),
        superseded_by_id=int(r["superseded_by_id"]) if r["superseded_by_id"] is not None else None,
        created_at=str(r["created_at"]),
        updated_at=str(r["updated_at"]),
    )


def build_live_budget_state(
    conn: sqlite3.Connection,
    *,
    price_map: Mapping[str, Decimal] | None = None,
    exclude_plan_ids: set[int] | None = None,
    as_of_date: str | None = None,
) -> tuple[BudgetState, StrategyConfig, PortfolioRiskConfig]:
    acct = _require_account(conn)
    strat_cfg, risk_cfg = parse_account_configs(acct["config_json"])
    cash_flows, executions, corp_actions = _load_ledger_rows(conn)
    replayed = replay_ledger(cash_flows, executions, corp_actions)
    industries = _load_watchlist_industries(conn)

    pos_rows = conn.execute("SELECT * FROM positions WHERE account_id = 1").fetchall()
    market_value = ZERO
    current_risk = ZERO
    ind_exp: dict[str, Decimal] = {}
    prices = price_map or {}

    for r in pos_rows:
        ticker = str(r["ticker"])
        shares = int(r["shares"])
        mark = prices.get(ticker)
        if mark is None:
            mark = Decimal(str(r["avg_cost"]))
        val = quantize_2dp(Decimal(shares) * mark)
        market_value = quantize_2dp(market_value + val)
        ind = str(r["industry"] or industries.get(ticker, "UNKNOWN"))
        if ind != "UNKNOWN":
            ind_exp[ind] = quantize_2dp(ind_exp.get(ind, ZERO) + val)
        if r["current_stop_loss"] is not None:
            stop = Decimal(str(r["current_stop_loss"]))
            if mark > stop:
                current_risk = quantize_2dp(current_risk + (mark - stop) * Decimal(shares))

    total_equity = quantize_2dp(replayed.cash + market_value)
    remaining_cash = replayed.cash
    exposure_notional = market_value

    excluded = exclude_plan_ids or set()
    ref_day = as_of_date or _today_str()
    active_buys = conn.execute(
        "SELECT * FROM trade_plans WHERE account_id = 1 AND status = 'ACTIVE' "
        "AND direction = 'BUY' AND valid_for_date >= ?",
        (ref_day,),
    ).fetchall()
    for p in active_buys:
        if int(p["id"]) in excluded:
            continue
        p_notional = Decimal(str(p["suggested_notional"]))
        p_reserved = Decimal(str(p["reserved_cash"]))
        p_risk = Decimal(str(p["risk_amount"]))
        remaining_cash = quantize_2dp(remaining_cash - p_reserved)
        exposure_notional = quantize_2dp(exposure_notional + p_notional)
        current_risk = quantize_2dp(current_risk + p_risk)
        p_ind = industries.get(str(p["ticker"]), "UNKNOWN")
        if p_ind != "UNKNOWN":
            ind_exp[p_ind] = quantize_2dp(ind_exp.get(p_ind, ZERO) + p_notional)

    budget = BudgetState(
        total_equity=total_equity,
        remaining_cash=max(ZERO, remaining_cash),
        current_exposure_notional=exposure_notional,
        current_risk_amount=current_risk,
        industry_exposure=ind_exp,
    )
    return budget, strat_cfg, risk_cfg


class PlanService:
    """Service for inspecting, cancelling, expiring, and atomically swapping trade plans."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def get_plan(self, plan_id: int) -> TradePlanView:
        with closing(connect_db(self.db_path)) as conn:
            row = conn.execute("SELECT * FROM trade_plans WHERE id = ?", (plan_id,)).fetchone()
            if row is None:
                raise KeyError(f"Trade plan #{plan_id} not found")
            return _row_to_plan(row)

    def list_plans(
        self,
        *,
        status: str | None = None,
        ticker: str | None = None,
        trade_date: str | None = None,
        as_of_date: str | None = None,
        limit: int = 200,
    ) -> list[TradePlanView]:
        self.expire_stale_plans(as_of_date or _today_str())
        sql = "SELECT * FROM trade_plans WHERE account_id = 1"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(status.strip().upper())
        if ticker:
            sql += " AND ticker = ?"
            params.append(normalize_ashare_ticker(ticker))
        if trade_date:
            sql += " AND trade_date = ?"
            params.append(validate_iso_date(trade_date, "trade_date"))
        sql += " ORDER BY trade_date DESC, COALESCE(priority_rank, 9999) ASC, id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with closing(connect_db(self.db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_plan(r) for r in rows]

    def expire_stale_plans(self, as_of_date: str) -> int:
        day = validate_iso_date(as_of_date, "as_of_date")
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            cur = conn.execute(
                """
                UPDATE trade_plans
                SET status = 'EXPIRED', updated_at = ?
                WHERE account_id = 1
                  AND status IN ('ACTIVE', 'BUDGET_BLOCKED')
                  AND valid_for_date < ?
                """,
                (now_iso, day),
            )
            return cur.rowcount

    def cancel_plan(self, plan_id: int, *, reason: str = "") -> TradePlanView:
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            row = conn.execute("SELECT * FROM trade_plans WHERE id = ?", (plan_id,)).fetchone()
            if row is None:
                raise KeyError(f"Trade plan #{plan_id} not found")
            if str(row["status"]) not in ("ACTIVE", "BUDGET_BLOCKED", "PARTIALLY_EXECUTED"):
                raise ValueError(f"Plan #{plan_id} with status {row['status']} cannot be cancelled")
            conn.execute(
                "UPDATE trade_plans SET status = 'CANCELLED', block_reason = ?, updated_at = ? WHERE id = ?",
                (reason.strip() or str(row["block_reason"]), now_iso, plan_id),
            )
        return self.get_plan(plan_id)

    def swap_plans(
        self,
        *,
        target_plan_id: int,
        source_plan_id: int,
        price_map: Mapping[str, Decimal | str | int | float] | None = None,
    ) -> tuple[TradePlanView, TradePlanView]:
        """Atomically cancel an ACTIVE BUY plan and promote a BUDGET_BLOCKED BUY plan after 5-gate recheck."""
        if target_plan_id == source_plan_id:
            raise PlanSwapError("target_plan_id and source_plan_id must differ")
        prices = {
            k.strip().upper(): quantize_2dp(v, f"price_map[{k}]")
            for k, v in (price_map or {}).items()
        }
        now_iso = _utc_now_iso()

        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            conn.execute(
                """
                UPDATE trade_plans
                SET status = 'EXPIRED', updated_at = ?
                WHERE account_id = 1
                  AND status IN ('ACTIVE', 'BUDGET_BLOCKED')
                  AND valid_for_date < ?
                """,
                (now_iso, _today_str()),
            )
            src = conn.execute("SELECT * FROM trade_plans WHERE id = ?", (source_plan_id,)).fetchone()
            tgt = conn.execute("SELECT * FROM trade_plans WHERE id = ?", (target_plan_id,)).fetchone()
            if src is None:
                raise KeyError(f"Source plan #{source_plan_id} not found")
            if tgt is None:
                raise KeyError(f"Target plan #{target_plan_id} not found")
            if str(src["status"]) != "ACTIVE" or str(src["direction"]) != "BUY":
                raise PlanSwapError(
                    f"Source plan #{source_plan_id} must be an ACTIVE BUY plan (got {src['status']}/{src['direction']})"
                )
            if str(tgt["status"]) != "BUDGET_BLOCKED" or str(tgt["direction"]) != "BUY":
                raise PlanSwapError(
                    f"Target plan #{target_plan_id} must be a BUDGET_BLOCKED BUY plan (got {tgt['status']}/{tgt['direction']})"
                )

            # Cancel source plan inside transaction to release its reserved budget
            conn.execute(
                "UPDATE trade_plans SET status = 'CANCELLED', block_reason = ?, updated_at = ? WHERE id = ?",
                (f"Swapped for plan #{target_plan_id}", now_iso, source_plan_id),
            )

            budget, strat_cfg, risk_cfg = build_live_budget_state(
                conn,
                price_map=prices,
                exclude_plan_ids={source_plan_id, target_plan_id},
            )
            industries = _load_watchlist_industries(conn)
            tgt_ticker = str(tgt["ticker"])
            tgt_ind = industries.get(tgt_ticker, "UNKNOWN")

            sig_row = conn.execute(
                "SELECT payload_json FROM signals WHERE id = ?", (tgt["signal_id"],)
            ).fetchone()
            payload = json.loads(sig_row["payload_json"]) if sig_row and sig_row["payload_json"] else {}
            regime_scale = float(payload.get("regime_scale", 1.0))
            event_scale = float(payload.get("event_scale", 1.0))

            if tgt["entry_ref"] is None or tgt["stop_loss"] is None:
                raise PlanSwapError(f"Target plan #{target_plan_id} missing entry_ref or stop_loss")

            alloc = allocate_buy_candidate(
                budget=budget,
                ticker=tgt_ticker,
                industry=tgt_ind,
                entry_ref=Decimal(str(tgt["entry_ref"])),
                stop_loss=Decimal(str(tgt["stop_loss"])),
                strategy_cfg=strat_cfg,
                risk_cfg=risk_cfg,
                regime_scale=regime_scale,
                event_scale=event_scale,
            )
            if not alloc.allocated:
                raise PlanSwapError(
                    f"Swap rejected for {tgt_ticker} (#{target_plan_id}): {alloc.block_reason}"
                )

            conn.execute(
                """
                UPDATE trade_plans
                SET status = 'ACTIVE',
                    suggested_shares = ?,
                    suggested_notional = ?,
                    reserved_cash = ?,
                    risk_amount = ?,
                    block_reason = '',
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    alloc.suggested_shares,
                    str(alloc.suggested_notional),
                    str(alloc.reserved_cash),
                    str(alloc.risk_amount),
                    now_iso,
                    target_plan_id,
                ),
            )

        return self.get_plan(target_plan_id), self.get_plan(source_plan_id)
