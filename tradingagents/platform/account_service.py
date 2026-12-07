"""Account, cash flow, execution, corporate action, position, and TWR snapshot persistence."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from tradingagents.platform.db import connect_db, transaction
from tradingagents.platform.ledger import (
    ZERO,
    CashFlowRecord,
    CorporateActionRecord,
    ExecutionRecord,
    LedgerReplayResult,
    LedgerValidationError,
    compute_available_shares,
    quantize_2dp,
    quantize_nav,
    replay_ledger,
    to_decimal,
    validate_iso_date,
)
from tradingagents.quant.ashare_rules import classify_board
from tradingagents.quant.models import PortfolioRiskConfig, StrategyConfig


class AccountNotInitializedError(ValueError):
    """Raised when an operation requires an initialized account (id=1) that does not exist yet."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _opt_decimal(raw: Any, name: str) -> Decimal | None:
    if raw is None or str(raw).strip() == "":
        return None
    dec = quantize_2dp(raw, name)
    if dec <= ZERO:
        raise LedgerValidationError(f"{name} must be > 0, got {dec}")
    return dec


def _opt_str(val: Decimal | None) -> str | None:
    return str(val) if val is not None else None


@dataclass(frozen=True)
class PositionView:
    ticker: str
    shares: int
    available_shares: int
    avg_cost: Decimal
    total_cost: Decimal
    entry_date: str
    last_trade_date: str
    current_stop_loss: Decimal | None
    tp1: Decimal | None
    tp2: Decimal | None
    highest_since_entry: Decimal | None
    last_adj_factor: str | None
    holding_days: int
    tp1_hit: bool
    pending_forced_exit: bool
    stagnation_warning: bool
    industry: str
    updated_at: str


@dataclass(frozen=True)
class AccountSummary:
    id: int
    name: str
    currency: str
    cash: Decimal
    total_cost: Decimal
    realized_pnl_cum: Decimal
    net_cash_inflow_cum: Decimal
    positions_count: int
    strategy_config: StrategyConfig
    portfolio_risk_config: PortfolioRiskConfig
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class EquitySnapshot:
    trade_date: str
    cash: Decimal
    market_value: Decimal
    total_equity: Decimal
    net_inflow: Decimal
    unit_nav: Decimal
    realized_pnl_cum: Decimal
    unrealized_pnl: Decimal
    position_pct: float
    portfolio_risk_pct: float
    created_at: str


def parse_account_configs(config_json: str | None) -> tuple[StrategyConfig, PortfolioRiskConfig]:
    data = json.loads(config_json) if config_json else {}
    strat = StrategyConfig.model_validate(data.get("strategy") or {})
    port = PortfolioRiskConfig.model_validate(data.get("portfolio_risk") or {})
    return strat, port


def dump_account_configs(strategy: StrategyConfig, portfolio_risk: PortfolioRiskConfig) -> str:
    return json.dumps(
        {
            "strategy": strategy.model_dump(),
            "portfolio_risk": portfolio_risk.model_dump(),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _load_ledger_rows(
    conn: sqlite3.Connection,
) -> tuple[list[CashFlowRecord], list[ExecutionRecord], list[CorporateActionRecord]]:
    cf_rows = conn.execute(
        "SELECT * FROM cash_flows WHERE account_id = 1 ORDER BY trade_date, id"
    ).fetchall()
    ex_rows = conn.execute(
        "SELECT * FROM executions WHERE account_id = 1 ORDER BY trade_date, executed_at, id"
    ).fetchall()
    ca_rows = conn.execute(
        "SELECT * FROM corporate_actions WHERE account_id = 1 ORDER BY ex_date, id"
    ).fetchall()

    cash_flows = [
        CashFlowRecord(
            id=int(r["id"]),
            flow_type=str(r["flow_type"]),
            amount=Decimal(str(r["amount"])),
            trade_date=str(r["trade_date"]),
            note=str(r["note"]),
            is_voided=bool(r["is_voided"]),
            voided_at=r["voided_at"],
            void_reason=r["void_reason"],
            created_at=str(r["created_at"]),
        )
        for r in cf_rows
    ]
    executions = [
        ExecutionRecord(
            id=int(r["id"]),
            ticker=str(r["ticker"]),
            direction=str(r["direction"]),
            trade_date=str(r["trade_date"]),
            executed_at=str(r["executed_at"]),
            shares=int(r["shares"]),
            price=Decimal(str(r["price"])),
            total_fee=Decimal(str(r["total_fee"])),
            commission=Decimal(str(r["commission"])),
            stamp_duty=Decimal(str(r["stamp_duty"])),
            transfer_fee=Decimal(str(r["transfer_fee"])),
            other_fee=Decimal(str(r["other_fee"])),
            plan_id=int(r["plan_id"]) if r["plan_id"] is not None else None,
            init_stop_loss=Decimal(str(r["init_stop_loss"])) if r["init_stop_loss"] is not None else None,
            init_tp1=Decimal(str(r["init_tp1"])) if r["init_tp1"] is not None else None,
            init_tp2=Decimal(str(r["init_tp2"])) if r["init_tp2"] is not None else None,
            note=str(r["note"]),
            is_voided=bool(r["is_voided"]),
            voided_at=r["voided_at"],
            void_reason=r["void_reason"],
            created_at=str(r["created_at"]),
        )
        for r in ex_rows
    ]
    corp_actions = [
        CorporateActionRecord(
            id=int(r["id"]),
            ticker=str(r["ticker"]),
            ex_date=str(r["ex_date"]),
            action_type=str(r["action_type"]),
            cash_amount=Decimal(str(r["cash_amount"])),
            share_delta=int(r["share_delta"]),
            note=str(r["note"]),
            is_voided=bool(r["is_voided"]),
            voided_at=r["voided_at"],
            void_reason=r["void_reason"],
            created_at=str(r["created_at"]),
        )
        for r in ca_rows
    ]
    return cash_flows, executions, corp_actions


def _load_watchlist_industries(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT ticker, industry FROM watchlist_items").fetchall()
    return {str(r["ticker"]): str(r["industry"] or "UNKNOWN") for r in rows}


def _sync_plan_status(conn: sqlite3.Connection, plan_id: int, *, now_iso: str) -> None:
    plan = conn.execute(
        "SELECT id, account_id, ticker, suggested_shares, status FROM trade_plans WHERE id = ?",
        (plan_id,),
    ).fetchone()
    if plan is None:
        return
    executed_shares = int(
        conn.execute(
            "SELECT COALESCE(SUM(shares), 0) FROM executions WHERE plan_id = ? AND is_voided = 0",
            (plan_id,),
        ).fetchone()[0]
    )
    suggested = int(plan["suggested_shares"])
    if executed_shares <= 0:
        if str(plan["valid_for_date"]) < _today_str():
            new_status = "EXPIRED"
        else:
            conflict = conn.execute(
                "SELECT id FROM trade_plans WHERE account_id = ? AND ticker = ? "
                "AND status IN ('ACTIVE', 'BUDGET_BLOCKED') AND id != ?",
                (plan["account_id"], plan["ticker"], plan_id),
            ).fetchone()
            new_status = "SUPERSEDED" if conflict is not None else "ACTIVE"
    elif suggested > 0 and executed_shares >= suggested:
        new_status = "EXECUTED"
    else:
        new_status = "PARTIALLY_EXECUTED"

    conn.execute(
        "UPDATE trade_plans SET executed_shares = ?, status = ?, updated_at = ? WHERE id = ?",
        (executed_shares, new_status, now_iso, plan_id),
    )


def _replay_and_sync_positions(
    conn: sqlite3.Connection,
    *,
    now_iso: str,
    just_recorded_exec: ExecutionRecord | None = None,
    bound_plan_direction: str | None = None,
    voided_tp1_sell_ticker: str | None = None,
) -> LedgerReplayResult:
    prev_rows = {
        str(r["ticker"]): dict(r)
        for r in conn.execute("SELECT * FROM positions WHERE account_id = 1").fetchall()
    }
    industries = _load_watchlist_industries(conn)
    cash_flows, executions, corp_actions = _load_ledger_rows(conn)
    replayed = replay_ledger(cash_flows, executions, corp_actions)

    conn.execute("DELETE FROM positions WHERE account_id = 1")

    for ticker, pos in sorted(replayed.positions.items()):
        prev = prev_rows.get(ticker)
        same_cycle = prev is not None and str(prev["entry_date"]) == pos.entry_date

        if same_cycle:
            assert prev is not None
            cur_stop = prev["current_stop_loss"]
            cur_tp1 = prev["tp1"]
            cur_tp2 = prev["tp2"]
            highest = prev["highest_since_entry"]
            last_adj = prev["last_adj_factor"]
            holding_days = int(prev["holding_days"])
            tp1_hit = int(prev["tp1_hit"])
            pending_forced = int(prev["pending_forced_exit"])
            stagnation = int(prev["stagnation_warning"])
            industry = str(prev["industry"] or industries.get(ticker, "UNKNOWN"))

            if just_recorded_exec is not None and just_recorded_exec.ticker == ticker:
                if just_recorded_exec.direction == "BUY":
                    if just_recorded_exec.init_stop_loss is not None:
                        if cur_stop is None:
                            cur_stop = str(just_recorded_exec.init_stop_loss)
                        else:
                            cur_stop = str(max(Decimal(cur_stop), just_recorded_exec.init_stop_loss))
                    if cur_tp1 is None and just_recorded_exec.init_tp1 is not None:
                        cur_tp1 = str(just_recorded_exec.init_tp1)
                    if cur_tp2 is None and just_recorded_exec.init_tp2 is not None:
                        cur_tp2 = str(just_recorded_exec.init_tp2)
                    if highest is None:
                        highest = str(just_recorded_exec.price)
                    else:
                        highest = str(max(Decimal(highest), just_recorded_exec.price))
                elif just_recorded_exec.direction == "SELL":
                    tp1_reached = cur_tp1 is not None and just_recorded_exec.price >= Decimal(cur_tp1)
                    if bound_plan_direction == "SELL_PARTIAL" or (tp1_hit == 0 and tp1_reached):
                        tp1_hit = 1
                        prev_stop_dec = Decimal(cur_stop) if cur_stop is not None else ZERO
                        cur_stop = str(max(prev_stop_dec, pos.avg_cost))
            elif voided_tp1_sell_ticker == ticker and tp1_hit == 1:
                has_other_partial = conn.execute(
                    """
                    SELECT 1 FROM executions e
                    JOIN trade_plans p ON p.id = e.plan_id
                    WHERE e.ticker = ? AND e.is_voided = 0 AND e.trade_date >= ?
                      AND e.direction = 'SELL' AND p.direction = 'SELL_PARTIAL'
                    LIMIT 1
                    """,
                    (ticker, pos.entry_date),
                ).fetchone()
                if has_other_partial is None:
                    tp1_hit = 0
        else:
            cycle_buys = [
                ex
                for ex in executions
                if not ex.is_voided
                and ex.ticker == ticker
                and ex.direction == "BUY"
                and ex.trade_date >= pos.entry_date
            ]
            first_buy = cycle_buys[0] if cycle_buys else None
            cur_stop = _opt_str(first_buy.init_stop_loss) if first_buy else None
            cur_tp1 = _opt_str(first_buy.init_tp1) if first_buy else None
            cur_tp2 = _opt_str(first_buy.init_tp2) if first_buy else None
            if cycle_buys:
                highest_dec = max(ex.price for ex in cycle_buys)
                highest = str(quantize_2dp(highest_dec))
            else:
                highest = str(pos.avg_cost) if pos.avg_cost > ZERO else None
            last_adj = None
            holding_days = 0
            tp1_hit = 0
            pending_forced = 0
            stagnation = 0
            industry = industries.get(ticker, "UNKNOWN")

        conn.execute(
            """
            INSERT INTO positions (
                ticker, account_id, shares, avg_cost, total_cost,
                entry_date, last_trade_date, current_stop_loss, tp1, tp2,
                highest_since_entry, last_adj_factor, holding_days,
                tp1_hit, pending_forced_exit, stagnation_warning, industry, updated_at
            ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker,
                pos.shares,
                str(pos.avg_cost),
                str(pos.total_cost),
                pos.entry_date,
                pos.last_trade_date,
                cur_stop,
                cur_tp1,
                cur_tp2,
                highest,
                last_adj,
                holding_days,
                tp1_hit,
                pending_forced,
                stagnation,
                industry,
                now_iso,
            ),
        )

    return replayed


def _require_account(conn: sqlite3.Connection) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM accounts WHERE id = 1").fetchone()
    if row is None:
        raise AccountNotInitializedError("Account has not been initialized yet. Run account init first.")
    return row


class AccountService:
    """SQLite-backed service for the single real trading account and ledger."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def init_account(
        self,
        *,
        initial_cash: Decimal | str | int | float,
        name: str = "默认实盘账户",
        trade_date: str | None = None,
        strategy_config: StrategyConfig | None = None,
        portfolio_risk_config: PortfolioRiskConfig | None = None,
    ) -> AccountSummary:
        cash_dec = quantize_2dp(initial_cash, "initial_cash")
        if cash_dec <= ZERO:
            raise LedgerValidationError(f"initial_cash must be > 0, got {cash_dec}")
        clean_name = name.strip() or "默认实盘账户"
        day = validate_iso_date(trade_date or _today_str(), "trade_date")
        strat = strategy_config or StrategyConfig()
        port_risk = portfolio_risk_config or PortfolioRiskConfig()
        cfg_json = dump_account_configs(strat, port_risk)
        now_iso = _utc_now_iso()

        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            existing = conn.execute("SELECT id FROM accounts WHERE id = 1").fetchone()
            if existing is not None:
                raise ValueError("Account already initialized (id=1).")
            conn.execute(
                """
                INSERT INTO accounts (id, name, currency, config_json, created_at, updated_at)
                VALUES (1, ?, 'CNY', ?, ?, ?)
                """,
                (clean_name, cfg_json, now_iso, now_iso),
            )
            conn.execute(
                """
                INSERT INTO cash_flows (
                    account_id, flow_type, amount, trade_date, note, is_voided, created_at
                ) VALUES (1, 'INITIAL_DEPOSIT', ?, ?, '账户初始入金', 0, ?)
                """,
                (str(cash_dec), day, now_iso),
            )
            _replay_and_sync_positions(conn, now_iso=now_iso)

        return self.get_account_summary()

    def get_account_summary(self) -> AccountSummary:
        with closing(connect_db(self.db_path)) as conn:
            acct = _require_account(conn)
            cash_flows, executions, corp_actions = _load_ledger_rows(conn)
            replayed = replay_ledger(cash_flows, executions, corp_actions)
            strat, port_risk = parse_account_configs(acct["config_json"])
            total_cost = sum((p.total_cost for p in replayed.positions.values()), ZERO)
            return AccountSummary(
                id=1,
                name=str(acct["name"]),
                currency=str(acct["currency"]),
                cash=replayed.cash,
                total_cost=quantize_2dp(total_cost),
                realized_pnl_cum=replayed.realized_pnl_cum,
                net_cash_inflow_cum=replayed.net_cash_inflow_cum,
                positions_count=len(replayed.positions),
                strategy_config=strat,
                portfolio_risk_config=port_risk,
                created_at=str(acct["created_at"]),
                updated_at=str(acct["updated_at"]),
            )

    def update_account_config(
        self,
        *,
        name: str | None = None,
        strategy_config: StrategyConfig | None = None,
        portfolio_risk_config: PortfolioRiskConfig | None = None,
    ) -> AccountSummary:
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            acct = _require_account(conn)
            cur_strat, cur_risk = parse_account_configs(acct["config_json"])
            new_name = name.strip() if (name is not None and name.strip()) else str(acct["name"])
            new_strat = strategy_config or cur_strat
            new_risk = portfolio_risk_config or cur_risk
            conn.execute(
                "UPDATE accounts SET name = ?, config_json = ?, updated_at = ? WHERE id = 1",
                (new_name, dump_account_configs(new_strat, new_risk), now_iso),
            )
        return self.get_account_summary()

    def record_cash_flow(
        self,
        *,
        flow_type: str,
        amount: Decimal | str | int | float,
        trade_date: str,
        note: str = "",
    ) -> CashFlowRecord:
        kind = flow_type.strip().upper()
        if kind not in ("DEPOSIT", "WITHDRAW", "ADJUSTMENT"):
            raise LedgerValidationError(
                f"flow_type must be DEPOSIT, WITHDRAW, or ADJUSTMENT, got {flow_type!r}"
            )
        amt = quantize_2dp(amount, "amount")
        day = validate_iso_date(trade_date, "trade_date")
        # Validate sign rules before insert
        CashFlowRecord(id=0, flow_type=kind, amount=amt, trade_date=day).signed_amount()
        now_iso = _utc_now_iso()

        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            _require_account(conn)
            cur = conn.execute(
                """
                INSERT INTO cash_flows (
                    account_id, flow_type, amount, trade_date, note, is_voided, created_at
                ) VALUES (1, ?, ?, ?, ?, 0, ?)
                """,
                (kind, str(amt), day, note.strip(), now_iso),
            )
            flow_id = int(cur.lastrowid)
            _replay_and_sync_positions(conn, now_iso=now_iso)

        return self.get_cash_flow(flow_id)

    def get_cash_flow(self, flow_id: int) -> CashFlowRecord:
        with closing(connect_db(self.db_path)) as conn:
            row = conn.execute("SELECT * FROM cash_flows WHERE id = ?", (flow_id,)).fetchone()
            if row is None:
                raise KeyError(f"Cash flow #{flow_id} not found")
            return CashFlowRecord(
                id=int(row["id"]),
                flow_type=str(row["flow_type"]),
                amount=Decimal(str(row["amount"])),
                trade_date=str(row["trade_date"]),
                note=str(row["note"]),
                is_voided=bool(row["is_voided"]),
                voided_at=row["voided_at"],
                void_reason=row["void_reason"],
                created_at=str(row["created_at"]),
            )

    def list_cash_flows(self, *, include_voided: bool = True) -> list[CashFlowRecord]:
        sql = "SELECT * FROM cash_flows WHERE account_id = 1"
        if not include_voided:
            sql += " AND is_voided = 0"
        sql += " ORDER BY trade_date DESC, id DESC"
        with closing(connect_db(self.db_path)) as conn:
            rows = conn.execute(sql).fetchall()
            return [
                CashFlowRecord(
                    id=int(r["id"]),
                    flow_type=str(r["flow_type"]),
                    amount=Decimal(str(r["amount"])),
                    trade_date=str(r["trade_date"]),
                    note=str(r["note"]),
                    is_voided=bool(r["is_voided"]),
                    voided_at=r["voided_at"],
                    void_reason=r["void_reason"],
                    created_at=str(r["created_at"]),
                )
                for r in rows
            ]

    def void_cash_flow(self, flow_id: int, *, reason: str = "") -> CashFlowRecord:
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            _require_account(conn)
            row = conn.execute("SELECT * FROM cash_flows WHERE id = ?", (flow_id,)).fetchone()
            if row is None:
                raise KeyError(f"Cash flow #{flow_id} not found")
            if row["is_voided"]:
                raise ValueError(f"Cash flow #{flow_id} is already voided")
            if row["flow_type"] == "INITIAL_DEPOSIT":
                raise LedgerValidationError("Cannot void INITIAL_DEPOSIT cash flow")
            conn.execute(
                "UPDATE cash_flows SET is_voided = 1, voided_at = ?, void_reason = ? WHERE id = ?",
                (now_iso, reason.strip(), flow_id),
            )
            _replay_and_sync_positions(conn, now_iso=now_iso)
        return self.get_cash_flow(flow_id)

    def record_execution(
        self,
        *,
        ticker: str,
        direction: str,
        shares: int,
        price: Decimal | str | int | float,
        trade_date: str,
        executed_at: str | None = None,
        commission: Decimal | str | int | float | None = None,
        stamp_duty: Decimal | str | int | float | None = None,
        transfer_fee: Decimal | str | int | float | None = None,
        other_fee: Decimal | str | int | float | None = None,
        total_fee: Decimal | str | int | float | None = None,
        plan_id: int | None = None,
        init_stop_loss: Decimal | str | int | float | None = None,
        init_tp1: Decimal | str | int | float | None = None,
        init_tp2: Decimal | str | int | float | None = None,
        note: str = "",
    ) -> ExecutionRecord:
        norm_ticker = ticker.strip().upper()
        classify_board(norm_ticker)
        side = direction.strip().upper()
        if side not in ("BUY", "SELL"):
            raise LedgerValidationError(f"direction must be BUY or SELL, got {direction!r}")
        if int(shares) <= 0:
            raise LedgerValidationError(f"shares must be > 0, got {shares}")
        price_dec = quantize_2dp(price, "price")
        if price_dec <= ZERO:
            raise LedgerValidationError(f"price must be > 0, got {price_dec}")
        day = validate_iso_date(trade_date, "trade_date")
        exec_ts = (executed_at or f"{day}T15:00:00").strip()

        comm_dec = quantize_2dp(commission if commission is not None else ZERO, "commission")
        duty_dec = quantize_2dp(stamp_duty if stamp_duty is not None else ZERO, "stamp_duty")
        xfer_dec = quantize_2dp(transfer_fee if transfer_fee is not None else ZERO, "transfer_fee")
        other_dec = quantize_2dp(other_fee if other_fee is not None else ZERO, "other_fee")
        for fname, fval in (
            ("commission", comm_dec),
            ("stamp_duty", duty_dec),
            ("transfer_fee", xfer_dec),
            ("other_fee", other_dec),
        ):
            if fval < ZERO:
                raise LedgerValidationError(f"{fname} must be >= 0, got {fval}")
        sum_fees = quantize_2dp(comm_dec + duty_dec + xfer_dec + other_dec)
        if total_fee is None:
            total_fee_dec = sum_fees
        else:
            total_fee_dec = quantize_2dp(total_fee, "total_fee")
            if total_fee_dec < ZERO:
                raise LedgerValidationError(f"total_fee must be >= 0, got {total_fee_dec}")
            if sum_fees > ZERO and total_fee_dec != sum_fees:
                raise LedgerValidationError(
                    f"total_fee ({total_fee_dec}) does not match fee components sum ({sum_fees})"
                )

        stop_dec = _opt_decimal(init_stop_loss, "init_stop_loss")
        tp1_dec = _opt_decimal(init_tp1, "init_tp1")
        tp2_dec = _opt_decimal(init_tp2, "init_tp2")
        now_iso = _utc_now_iso()

        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            _require_account(conn)
            plan_direction: str | None = None
            if plan_id is not None:
                plan = conn.execute("SELECT * FROM trade_plans WHERE id = ?", (plan_id,)).fetchone()
                if plan is None:
                    raise KeyError(f"Trade plan #{plan_id} not found")
                if str(plan["ticker"]) != norm_ticker:
                    raise ValueError(
                        f"Plan #{plan_id} belongs to {plan['ticker']}, cannot bind {norm_ticker}"
                    )
                if str(plan["status"]) not in ("ACTIVE", "PARTIALLY_EXECUTED"):
                    raise ValueError(
                        f"Plan #{plan_id} status is {plan['status']}; only ACTIVE or PARTIALLY_EXECUTED plans can be executed"
                    )
                plan_direction = str(plan["direction"])
                if side == "BUY" and plan_direction != "BUY":
                    raise ValueError(f"BUY execution cannot bind {plan_direction} plan #{plan_id}")
                if side == "SELL" and plan_direction not in ("SELL_PARTIAL", "SELL_ALL"):
                    raise ValueError(f"SELL execution cannot bind {plan_direction} plan #{plan_id}")
                if stop_dec is None and plan["stop_loss"] is not None:
                    stop_dec = _opt_decimal(plan["stop_loss"], "plan.stop_loss")
                if tp1_dec is None and plan["tp1"] is not None:
                    tp1_dec = _opt_decimal(plan["tp1"], "plan.tp1")
                if tp2_dec is None and plan["tp2"] is not None:
                    tp2_dec = _opt_decimal(plan["tp2"], "plan.tp2")

            cur = conn.execute(
                """
                INSERT INTO executions (
                    account_id, ticker, direction, trade_date, executed_at, shares, price,
                    commission, stamp_duty, transfer_fee, other_fee, total_fee,
                    plan_id, init_stop_loss, init_tp1, init_tp2, note, is_voided, created_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    norm_ticker,
                    side,
                    day,
                    exec_ts,
                    int(shares),
                    str(price_dec),
                    str(comm_dec),
                    str(duty_dec),
                    str(xfer_dec),
                    str(other_dec),
                    str(total_fee_dec),
                    plan_id,
                    _opt_str(stop_dec),
                    _opt_str(tp1_dec),
                    _opt_str(tp2_dec),
                    note.strip(),
                    now_iso,
                ),
            )
            exec_id = int(cur.lastrowid)
            new_rec = ExecutionRecord(
                id=exec_id,
                ticker=norm_ticker,
                direction=side,
                trade_date=day,
                executed_at=exec_ts,
                shares=int(shares),
                price=price_dec,
                total_fee=total_fee_dec,
                commission=comm_dec,
                stamp_duty=duty_dec,
                transfer_fee=xfer_dec,
                other_fee=other_dec,
                plan_id=plan_id,
                init_stop_loss=stop_dec,
                init_tp1=tp1_dec,
                init_tp2=tp2_dec,
                note=note.strip(),
                created_at=now_iso,
            )
            _replay_and_sync_positions(
                conn,
                now_iso=now_iso,
                just_recorded_exec=new_rec,
                bound_plan_direction=plan_direction,
            )
            if plan_id is not None:
                _sync_plan_status(conn, plan_id, now_iso=now_iso)

        return self.get_execution(exec_id)

    def get_execution(self, exec_id: int) -> ExecutionRecord:
        with closing(connect_db(self.db_path)) as conn:
            r = conn.execute("SELECT * FROM executions WHERE id = ?", (exec_id,)).fetchone()
            if r is None:
                raise KeyError(f"Execution #{exec_id} not found")
            return self._row_to_execution(r)

    def list_executions(
        self, *, ticker: str | None = None, include_voided: bool = True
    ) -> list[ExecutionRecord]:
        sql = "SELECT * FROM executions WHERE account_id = 1"
        params: list[Any] = []
        if ticker:
            sql += " AND ticker = ?"
            params.append(ticker.strip().upper())
        if not include_voided:
            sql += " AND is_voided = 0"
        sql += " ORDER BY trade_date DESC, executed_at DESC, id DESC"
        with closing(connect_db(self.db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_execution(r) for r in rows]

    @staticmethod
    def _row_to_execution(r: sqlite3.Row) -> ExecutionRecord:
        return ExecutionRecord(
            id=int(r["id"]),
            ticker=str(r["ticker"]),
            direction=str(r["direction"]),
            trade_date=str(r["trade_date"]),
            executed_at=str(r["executed_at"]),
            shares=int(r["shares"]),
            price=Decimal(str(r["price"])),
            total_fee=Decimal(str(r["total_fee"])),
            commission=Decimal(str(r["commission"])),
            stamp_duty=Decimal(str(r["stamp_duty"])),
            transfer_fee=Decimal(str(r["transfer_fee"])),
            other_fee=Decimal(str(r["other_fee"])),
            plan_id=int(r["plan_id"]) if r["plan_id"] is not None else None,
            init_stop_loss=Decimal(str(r["init_stop_loss"])) if r["init_stop_loss"] is not None else None,
            init_tp1=Decimal(str(r["init_tp1"])) if r["init_tp1"] is not None else None,
            init_tp2=Decimal(str(r["init_tp2"])) if r["init_tp2"] is not None else None,
            note=str(r["note"]),
            is_voided=bool(r["is_voided"]),
            voided_at=r["voided_at"],
            void_reason=r["void_reason"],
            created_at=str(r["created_at"]),
        )

    def void_execution(self, exec_id: int, *, reason: str = "") -> ExecutionRecord:
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            _require_account(conn)
            row = conn.execute("SELECT * FROM executions WHERE id = ?", (exec_id,)).fetchone()
            if row is None:
                raise KeyError(f"Execution #{exec_id} not found")
            if row["is_voided"]:
                raise ValueError(f"Execution #{exec_id} is already voided")

            plan_id = int(row["plan_id"]) if row["plan_id"] is not None else None
            voided_tp1_ticker: str | None = None
            if plan_id is not None and row["direction"] == "SELL":
                plan_row = conn.execute(
                    "SELECT direction FROM trade_plans WHERE id = ?", (plan_id,)
                ).fetchone()
                if plan_row is not None and plan_row["direction"] == "SELL_PARTIAL":
                    voided_tp1_ticker = str(row["ticker"])

            conn.execute(
                "UPDATE executions SET is_voided = 1, voided_at = ?, void_reason = ? WHERE id = ?",
                (now_iso, reason.strip(), exec_id),
            )
            _replay_and_sync_positions(
                conn,
                now_iso=now_iso,
                voided_tp1_sell_ticker=voided_tp1_ticker,
            )
            if plan_id is not None:
                _sync_plan_status(conn, plan_id, now_iso=now_iso)
        return self.get_execution(exec_id)

    def record_corporate_action(
        self,
        *,
        ticker: str,
        ex_date: str,
        action_type: str,
        cash_amount: Decimal | str | int | float = "0.00",
        share_delta: int = 0,
        note: str = "",
    ) -> CorporateActionRecord:
        norm_ticker = ticker.strip().upper()
        classify_board(norm_ticker)
        kind = action_type.strip().upper()
        if kind not in ("CASH_DIVIDEND", "BONUS_SHARES", "SHARE_SPLIT", "MANUAL_ADJUST"):
            raise LedgerValidationError(f"Unsupported corporate action_type: {action_type!r}")
        day = validate_iso_date(ex_date, "ex_date")
        cash_dec = quantize_2dp(cash_amount, "cash_amount")
        delta = int(share_delta)
        if kind == "CASH_DIVIDEND" and (cash_dec <= ZERO or delta != 0):
            raise LedgerValidationError("CASH_DIVIDEND requires cash_amount > 0 and share_delta == 0")
        if kind in ("BONUS_SHARES", "SHARE_SPLIT") and delta <= 0:
            raise LedgerValidationError(f"{kind} requires share_delta > 0")
        if kind == "MANUAL_ADJUST" and cash_dec == ZERO and delta == 0:
            raise LedgerValidationError("MANUAL_ADJUST requires non-zero cash_amount or share_delta")

        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            _require_account(conn)
            cur = conn.execute(
                """
                INSERT INTO corporate_actions (
                    account_id, ticker, ex_date, action_type, cash_amount,
                    share_delta, note, is_voided, created_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (norm_ticker, day, kind, str(cash_dec), delta, note.strip(), now_iso),
            )
            ca_id = int(cur.lastrowid)
            _replay_and_sync_positions(conn, now_iso=now_iso)
        return self.get_corporate_action(ca_id)

    def get_corporate_action(self, action_id: int) -> CorporateActionRecord:
        with closing(connect_db(self.db_path)) as conn:
            r = conn.execute("SELECT * FROM corporate_actions WHERE id = ?", (action_id,)).fetchone()
            if r is None:
                raise KeyError(f"Corporate action #{action_id} not found")
            return CorporateActionRecord(
                id=int(r["id"]),
                ticker=str(r["ticker"]),
                ex_date=str(r["ex_date"]),
                action_type=str(r["action_type"]),
                cash_amount=Decimal(str(r["cash_amount"])),
                share_delta=int(r["share_delta"]),
                note=str(r["note"]),
                is_voided=bool(r["is_voided"]),
                voided_at=r["voided_at"],
                void_reason=r["void_reason"],
                created_at=str(r["created_at"]),
            )

    def list_corporate_actions(self, *, include_voided: bool = True) -> list[CorporateActionRecord]:
        sql = "SELECT * FROM corporate_actions WHERE account_id = 1"
        if not include_voided:
            sql += " AND is_voided = 0"
        sql += " ORDER BY ex_date DESC, id DESC"
        with closing(connect_db(self.db_path)) as conn:
            rows = conn.execute(sql).fetchall()
            return [
                CorporateActionRecord(
                    id=int(r["id"]),
                    ticker=str(r["ticker"]),
                    ex_date=str(r["ex_date"]),
                    action_type=str(r["action_type"]),
                    cash_amount=Decimal(str(r["cash_amount"])),
                    share_delta=int(r["share_delta"]),
                    note=str(r["note"]),
                    is_voided=bool(r["is_voided"]),
                    voided_at=r["voided_at"],
                    void_reason=r["void_reason"],
                    created_at=str(r["created_at"]),
                )
                for r in rows
            ]

    def void_corporate_action(self, action_id: int, *, reason: str = "") -> CorporateActionRecord:
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            _require_account(conn)
            row = conn.execute("SELECT * FROM corporate_actions WHERE id = ?", (action_id,)).fetchone()
            if row is None:
                raise KeyError(f"Corporate action #{action_id} not found")
            if row["is_voided"]:
                raise ValueError(f"Corporate action #{action_id} is already voided")
            conn.execute(
                "UPDATE corporate_actions SET is_voided = 1, voided_at = ?, void_reason = ? WHERE id = ?",
                (now_iso, reason.strip(), action_id),
            )
            _replay_and_sync_positions(conn, now_iso=now_iso)
        return self.get_corporate_action(action_id)

    def list_positions(self, *, as_of_date: str | None = None) -> list[PositionView]:
        day = validate_iso_date(as_of_date or _today_str(), "as_of_date")
        with closing(connect_db(self.db_path)) as conn:
            _require_account(conn)
            pos_rows = conn.execute(
                "SELECT * FROM positions WHERE account_id = 1 ORDER BY ticker ASC"
            ).fetchall()
            _, executions, _ = _load_ledger_rows(conn)
            return [
                PositionView(
                    ticker=str(r["ticker"]),
                    shares=int(r["shares"]),
                    available_shares=compute_available_shares(
                        int(r["shares"]), str(r["ticker"]), day, executions
                    ),
                    avg_cost=Decimal(str(r["avg_cost"])),
                    total_cost=Decimal(str(r["total_cost"])),
                    entry_date=str(r["entry_date"]),
                    last_trade_date=str(r["last_trade_date"]),
                    current_stop_loss=(
                        Decimal(str(r["current_stop_loss"]))
                        if r["current_stop_loss"] is not None
                        else None
                    ),
                    tp1=Decimal(str(r["tp1"])) if r["tp1"] is not None else None,
                    tp2=Decimal(str(r["tp2"])) if r["tp2"] is not None else None,
                    highest_since_entry=(
                        Decimal(str(r["highest_since_entry"]))
                        if r["highest_since_entry"] is not None
                        else None
                    ),
                    last_adj_factor=r["last_adj_factor"],
                    holding_days=int(r["holding_days"]),
                    tp1_hit=bool(r["tp1_hit"]),
                    pending_forced_exit=bool(r["pending_forced_exit"]),
                    stagnation_warning=bool(r["stagnation_warning"]),
                    industry=str(r["industry"]),
                    updated_at=str(r["updated_at"]),
                )
                for r in pos_rows
            ]

    def update_position_risk_levels(
        self,
        ticker: str,
        *,
        current_stop_loss: Decimal | str | int | float | None = None,
        tp1: Decimal | str | int | float | None = None,
        tp2: Decimal | str | int | float | None = None,
        highest_since_entry: Decimal | str | int | float | None = None,
        tp1_hit: bool | None = None,
        last_adj_factor: str | float | Decimal | None = None,
        holding_days: int | None = None,
        stagnation_warning: bool | None = None,
        pending_forced_exit: bool | None = None,
    ) -> PositionView:
        norm_ticker = ticker.strip().upper()
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            _require_account(conn)
            row = conn.execute("SELECT * FROM positions WHERE ticker = ?", (norm_ticker,)).fetchone()
            if row is None:
                raise KeyError(f"Active position for {norm_ticker} not found")

            updates: dict[str, Any] = {"updated_at": now_iso}
            if current_stop_loss is not None:
                updates["current_stop_loss"] = str(_opt_decimal(current_stop_loss, "current_stop_loss"))
            if tp1 is not None:
                updates["tp1"] = str(_opt_decimal(tp1, "tp1"))
            if tp2 is not None:
                updates["tp2"] = str(_opt_decimal(tp2, "tp2"))
            if highest_since_entry is not None:
                updates["highest_since_entry"] = str(
                    _opt_decimal(highest_since_entry, "highest_since_entry")
                )
            if tp1_hit is not None:
                updates["tp1_hit"] = 1 if tp1_hit else 0
            if last_adj_factor is not None:
                adj_dec = to_decimal(last_adj_factor, "last_adj_factor")
                if adj_dec <= ZERO:
                    raise LedgerValidationError(f"last_adj_factor must be > 0, got {adj_dec}")
                updates["last_adj_factor"] = str(adj_dec)
            if holding_days is not None:
                if holding_days < 0:
                    raise LedgerValidationError(f"holding_days must be >= 0, got {holding_days}")
                updates["holding_days"] = int(holding_days)
            if stagnation_warning is not None:
                updates["stagnation_warning"] = 1 if stagnation_warning else 0
            if pending_forced_exit is not None:
                updates["pending_forced_exit"] = 1 if pending_forced_exit else 0

            assignments = ", ".join(f"{k} = ?" for k in updates)
            conn.execute(
                f"UPDATE positions SET {assignments} WHERE ticker = ?",
                [*updates.values(), norm_ticker],
            )
        positions = {p.ticker: p for p in self.list_positions()}
        return positions[norm_ticker]

    def record_equity_snapshot(
        self,
        trade_date: str,
        price_map: Mapping[str, Decimal | str | int | float] | None = None,
    ) -> EquitySnapshot:
        day = validate_iso_date(trade_date, "trade_date")
        prices: dict[str, Decimal] = {}
        if price_map:
            for k, v in price_map.items():
                p = quantize_2dp(v, f"price_map[{k}]")
                if p <= ZERO:
                    raise ValueError(f"Mark price for {k} must be > 0, got {p}")
                prices[k.strip().upper()] = p

        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            _require_account(conn)
            cash_flows, executions, corp_actions = _load_ledger_rows(conn)
            replayed = replay_ledger(cash_flows, executions, corp_actions, as_of_date=day)

            pos_rows = {
                str(r["ticker"]): dict(r)
                for r in conn.execute("SELECT * FROM positions WHERE account_id = 1").fetchall()
            }

            market_value = ZERO
            total_cost = ZERO
            risk_total = ZERO
            for ticker, pos in replayed.positions.items():
                if ticker not in prices:
                    raise ValueError(f"Missing mark price for held ticker {ticker} on {day}")
                mark = prices[ticker]
                market_value = quantize_2dp(market_value + Decimal(pos.shares) * mark)
                total_cost = quantize_2dp(total_cost + pos.total_cost)
                pos_meta = pos_rows.get(ticker)
                if pos_meta and pos_meta["current_stop_loss"] is not None:
                    stop = Decimal(str(pos_meta["current_stop_loss"]))
                    if mark > stop:
                        risk_total = quantize_2dp(risk_total + (mark - stop) * Decimal(pos.shares))

            total_equity = quantize_2dp(replayed.cash + market_value)
            unrealized_pnl = quantize_2dp(market_value - total_cost)

            prev = conn.execute(
                "SELECT * FROM equity_snapshots WHERE trade_date < ? ORDER BY trade_date DESC LIMIT 1",
                (day,),
            ).fetchone()
            if prev is None:
                net_inflow = sum(
                    (
                        cf.signed_amount()
                        for cf in cash_flows
                        if not cf.is_voided and cf.trade_date <= day
                    ),
                    ZERO,
                )
                net_inflow = quantize_2dp(net_inflow)
                unit_nav = (
                    quantize_nav(total_equity / net_inflow)
                    if net_inflow > ZERO
                    else Decimal("1.000000")
                )
            else:
                prev_date = str(prev["trade_date"])
                prev_equity = Decimal(str(prev["total_equity"]))
                prev_nav = Decimal(str(prev["unit_nav"]))
                net_inflow = sum(
                    (
                        cf.signed_amount()
                        for cf in cash_flows
                        if not cf.is_voided and prev_date < cf.trade_date <= day
                    ),
                    ZERO,
                )
                net_inflow = quantize_2dp(net_inflow)
                denom = prev_equity + net_inflow
                if denom > ZERO:
                    unit_nav = quantize_nav(prev_nav * (total_equity / denom))
                else:
                    unit_nav = prev_nav

            if total_equity > ZERO:
                pos_pct = float(
                    (market_value / total_equity).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
                )
                risk_pct = float(
                    (risk_total / total_equity).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
                )
            else:
                pos_pct = 0.0
                risk_pct = 0.0

            conn.execute(
                """
                INSERT INTO equity_snapshots (
                    trade_date, account_id, cash, market_value, total_equity,
                    net_inflow, unit_nav, realized_pnl_cum, unrealized_pnl,
                    position_pct, portfolio_risk_pct, created_at
                ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trade_date) DO UPDATE SET
                    cash = excluded.cash,
                    market_value = excluded.market_value,
                    total_equity = excluded.total_equity,
                    net_inflow = excluded.net_inflow,
                    unit_nav = excluded.unit_nav,
                    realized_pnl_cum = excluded.realized_pnl_cum,
                    unrealized_pnl = excluded.unrealized_pnl,
                    position_pct = excluded.position_pct,
                    portfolio_risk_pct = excluded.portfolio_risk_pct,
                    created_at = excluded.created_at
                """,
                (
                    day,
                    str(replayed.cash),
                    str(market_value),
                    str(total_equity),
                    str(net_inflow),
                    str(unit_nav),
                    str(replayed.realized_pnl_cum),
                    str(unrealized_pnl),
                    pos_pct,
                    risk_pct,
                    now_iso,
                ),
            )
            row = conn.execute(
                "SELECT * FROM equity_snapshots WHERE trade_date = ?", (day,)
            ).fetchone()
            assert row is not None
            return self._row_to_snapshot(row)

    def list_equity_snapshots(self) -> list[EquitySnapshot]:
        with closing(connect_db(self.db_path)) as conn:
            _require_account(conn)
            rows = conn.execute(
                "SELECT * FROM equity_snapshots WHERE account_id = 1 ORDER BY trade_date ASC"
            ).fetchall()
            return [self._row_to_snapshot(r) for r in rows]

    @staticmethod
    def _row_to_snapshot(r: sqlite3.Row) -> EquitySnapshot:
        return EquitySnapshot(
            trade_date=str(r["trade_date"]),
            cash=Decimal(str(r["cash"])),
            market_value=Decimal(str(r["market_value"])),
            total_equity=Decimal(str(r["total_equity"])),
            net_inflow=Decimal(str(r["net_inflow"])),
            unit_nav=Decimal(str(r["unit_nav"])),
            realized_pnl_cum=Decimal(str(r["realized_pnl_cum"])),
            unrealized_pnl=Decimal(str(r["unrealized_pnl"])),
            position_pct=float(r["position_pct"]),
            portfolio_risk_pct=float(r["portfolio_risk_pct"]),
            created_at=str(r["created_at"]),
        )
