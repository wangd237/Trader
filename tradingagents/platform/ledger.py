"""Pure Decimal accounting ledger replay engine and dynamic T+1 sellable share calculator."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

PRICE_TICK = Decimal("0.01")
NAV_TICK = Decimal("0.000001")
ZERO = Decimal("0.00")


class LedgerValidationError(ValueError):
    """Raised when ledger events or voiding would produce negative cash, negative shares, or invalid values."""


def to_decimal(value: Decimal | str | int | float, name: str = "amount") -> Decimal:
    if isinstance(value, bool):
        raise LedgerValidationError(f"{name} cannot be boolean")
    if isinstance(value, float) and not math.isfinite(value):
        raise LedgerValidationError(f"{name} must be finite, got {value!r}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise LedgerValidationError(f"Invalid decimal {name}: {value!r}") from exc
    if not dec.is_finite():
        raise LedgerValidationError(f"{name} must be finite, got {value!r}")
    return dec


def quantize_2dp(value: Decimal | str | int | float, name: str = "amount") -> Decimal:
    return to_decimal(value, name).quantize(PRICE_TICK, rounding=ROUND_HALF_UP)


def quantize_nav(value: Decimal | str | int | float, name: str = "unit_nav") -> Decimal:
    return to_decimal(value, name).quantize(NAV_TICK, rounding=ROUND_HALF_UP)


def validate_iso_date(value: str, name: str = "trade_date") -> str:
    text = str(value).strip()
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError as exc:
        raise LedgerValidationError(f"{name} must be YYYY-MM-DD, got {value!r}") from exc
    if parsed != text:
        raise LedgerValidationError(f"{name} must be canonical YYYY-MM-DD, got {value!r}")
    return parsed


@dataclass(frozen=True)
class CashFlowRecord:
    id: int
    flow_type: str  # INITIAL_DEPOSIT | DEPOSIT | WITHDRAW | ADJUSTMENT
    amount: Decimal
    trade_date: str
    note: str = ""
    is_voided: bool = False
    voided_at: str | None = None
    void_reason: str | None = None
    created_at: str = ""

    def signed_amount(self) -> Decimal:
        amt = quantize_2dp(self.amount, "cash_flow.amount")
        if self.flow_type in ("INITIAL_DEPOSIT", "DEPOSIT"):
            if amt <= ZERO:
                raise LedgerValidationError(f"{self.flow_type} amount must be > 0, got {amt}")
            return amt
        if self.flow_type == "WITHDRAW":
            if amt <= ZERO:
                raise LedgerValidationError(f"WITHDRAW amount must be > 0, got {amt}")
            return -amt
        if self.flow_type == "ADJUSTMENT":
            if amt == ZERO:
                raise LedgerValidationError("ADJUSTMENT amount must be non-zero")
            return amt
        raise LedgerValidationError(f"Unsupported flow_type: {self.flow_type!r}")


@dataclass(frozen=True)
class ExecutionRecord:
    id: int
    ticker: str
    direction: str  # BUY | SELL
    trade_date: str
    executed_at: str
    shares: int
    price: Decimal
    total_fee: Decimal
    commission: Decimal = ZERO
    stamp_duty: Decimal = ZERO
    transfer_fee: Decimal = ZERO
    other_fee: Decimal = ZERO
    plan_id: int | None = None
    init_stop_loss: Decimal | None = None
    init_tp1: Decimal | None = None
    init_tp2: Decimal | None = None
    note: str = ""
    is_voided: bool = False
    voided_at: str | None = None
    void_reason: str | None = None
    created_at: str = ""


@dataclass(frozen=True)
class CorporateActionRecord:
    id: int
    ticker: str
    ex_date: str
    action_type: str  # CASH_DIVIDEND | BONUS_SHARES | SHARE_SPLIT | MANUAL_ADJUST
    cash_amount: Decimal = ZERO
    share_delta: int = 0
    note: str = ""
    is_voided: bool = False
    voided_at: str | None = None
    void_reason: str | None = None
    created_at: str = ""


@dataclass
class ReplayedPosition:
    ticker: str
    shares: int
    avg_cost: Decimal
    total_cost: Decimal
    entry_date: str
    last_trade_date: str


@dataclass
class LedgerReplayResult:
    cash: Decimal
    realized_pnl_cum: Decimal
    net_cash_inflow_cum: Decimal
    positions: dict[str, ReplayedPosition] = field(default_factory=dict)


def _replay_sort_items(
    cash_flows: Sequence[CashFlowRecord],
    executions: Sequence[ExecutionRecord],
    corporate_actions: Sequence[CorporateActionRecord],
    *,
    as_of_date: str | None = None,
) -> list[tuple[tuple[str, int, str, int], str, object]]:
    items: list[tuple[tuple[str, int, str, int], str, object]] = []

    for ca in corporate_actions:
        if ca.is_voided:
            continue
        if as_of_date is not None and ca.ex_date > as_of_date:
            continue
        items.append(((ca.ex_date, 1, "00:00:00", ca.id), "CA", ca))

    for cf in cash_flows:
        if cf.is_voided:
            continue
        if as_of_date is not None and cf.trade_date > as_of_date:
            continue
        signed = cf.signed_amount()
        if signed > ZERO:
            items.append(((cf.trade_date, 2, "00:00:00", cf.id), "CF", cf))
        else:
            items.append(((cf.trade_date, 4, "23:59:59", cf.id), "CF", cf))

    for ex in executions:
        if ex.is_voided:
            continue
        if as_of_date is not None and ex.trade_date > as_of_date:
            continue
        items.append(((ex.trade_date, 3, ex.executed_at or f"{ex.trade_date}T15:00:00", ex.id), "EX", ex))

    items.sort(key=lambda row: row[0])
    return items


def replay_ledger(
    cash_flows: Sequence[CashFlowRecord],
    executions: Sequence[ExecutionRecord],
    corporate_actions: Sequence[CorporateActionRecord],
    *,
    as_of_date: str | None = None,
) -> LedgerReplayResult:
    """Deterministically replay non-voided ledger events from cash=0.00 with strict fail-fast guards."""
    cash = ZERO
    realized_pnl_cum = ZERO
    net_cash_inflow_cum = ZERO
    positions: dict[str, ReplayedPosition] = {}

    for _, kind, obj in _replay_sort_items(
        cash_flows,
        executions,
        corporate_actions,
        as_of_date=as_of_date,
    ):
        if kind == "CF":
            cf = obj
            assert isinstance(cf, CashFlowRecord)
            signed = cf.signed_amount()
            cash = quantize_2dp(cash + signed)
            net_cash_inflow_cum = quantize_2dp(net_cash_inflow_cum + signed)
            if cash < ZERO:
                raise LedgerValidationError(
                    f"Cash became negative ({cash}) on {cf.trade_date} after {cf.flow_type} {signed}"
                )
            continue

        if kind == "CA":
            ca = obj
            assert isinstance(ca, CorporateActionRecord)
            cash_amt = quantize_2dp(ca.cash_amount, "corporate_action.cash_amount")
            cash = quantize_2dp(cash + cash_amt)
            if cash < ZERO:
                raise LedgerValidationError(
                    f"Cash became negative ({cash}) on {ca.ex_date} after {ca.action_type}"
                )

            pos = positions.get(ca.ticker)
            if ca.share_delta != 0:
                if pos is None:
                    if ca.share_delta < 0:
                        raise LedgerValidationError(
                            f"Cannot apply negative share_delta={ca.share_delta} on empty position {ca.ticker}"
                        )
                    pos = ReplayedPosition(
                        ticker=ca.ticker,
                        shares=ca.share_delta,
                        avg_cost=ZERO,
                        total_cost=ZERO,
                        entry_date=ca.ex_date,
                        last_trade_date=ca.ex_date,
                    )
                    positions[ca.ticker] = pos
                else:
                    new_shares = pos.shares + ca.share_delta
                    if new_shares < 0:
                        raise LedgerValidationError(
                            f"Corporate action leaves negative shares ({new_shares}) for {ca.ticker}"
                        )
                    if new_shares == 0:
                        realized_pnl_cum = quantize_2dp(realized_pnl_cum - pos.total_cost)
                        del positions[ca.ticker]
                        pos = None
                    else:
                        pos.shares = new_shares
                        pos.avg_cost = quantize_2dp(pos.total_cost / Decimal(new_shares))
                        pos.last_trade_date = ca.ex_date

            if cash_amt > ZERO:
                if pos is not None and pos.shares > 0:
                    cost_reduction = min(pos.total_cost, cash_amt)
                    pos.total_cost = quantize_2dp(pos.total_cost - cost_reduction)
                    pos.avg_cost = quantize_2dp(pos.total_cost / Decimal(pos.shares))
                    excess = quantize_2dp(cash_amt - cost_reduction)
                    realized_pnl_cum = quantize_2dp(realized_pnl_cum + excess)
                else:
                    realized_pnl_cum = quantize_2dp(realized_pnl_cum + cash_amt)
            elif cash_amt < ZERO:
                realized_pnl_cum = quantize_2dp(realized_pnl_cum + cash_amt)
            continue

        ex = obj
        assert isinstance(ex, ExecutionRecord)
        if ex.shares <= 0:
            raise LedgerValidationError(f"Execution shares must be > 0, got {ex.shares}")
        price = to_decimal(ex.price, "execution.price")
        if price <= ZERO:
            raise LedgerValidationError(f"Execution price must be > 0, got {price}")
        total_fee = quantize_2dp(ex.total_fee, "execution.total_fee")
        if total_fee < ZERO:
            raise LedgerValidationError(f"Execution total_fee must be >= 0, got {total_fee}")

        if ex.direction == "BUY":
            buy_outlay = quantize_2dp(Decimal(ex.shares) * price + total_fee)
            if cash < buy_outlay:
                raise LedgerValidationError(
                    f"Insufficient cash ({cash}) on {ex.trade_date} for BUY {ex.ticker} outlay {buy_outlay}"
                )
            cash = quantize_2dp(cash - buy_outlay)
            existing = positions.get(ex.ticker)
            if existing is None:
                positions[ex.ticker] = ReplayedPosition(
                    ticker=ex.ticker,
                    shares=ex.shares,
                    avg_cost=quantize_2dp(buy_outlay / Decimal(ex.shares)),
                    total_cost=buy_outlay,
                    entry_date=ex.trade_date,
                    last_trade_date=ex.trade_date,
                )
            else:
                existing.shares += ex.shares
                existing.total_cost = quantize_2dp(existing.total_cost + buy_outlay)
                existing.avg_cost = quantize_2dp(existing.total_cost / Decimal(existing.shares))
                existing.last_trade_date = ex.trade_date
        elif ex.direction == "SELL":
            existing = positions.get(ex.ticker)
            held_shares = existing.shares if existing is not None else 0
            if existing is None or ex.shares > held_shares:
                raise LedgerValidationError(
                    f"Insufficient shares for SELL {ex.ticker} on {ex.trade_date}: "
                    f"held={held_shares}, sell={ex.shares}"
                )
            if ex.shares == existing.shares:
                cost_removed = existing.total_cost
            else:
                cost_removed = min(
                    existing.total_cost,
                    quantize_2dp(existing.avg_cost * Decimal(ex.shares)),
                )
            proceeds = quantize_2dp(Decimal(ex.shares) * price - total_fee)
            realized_pnl_cum = quantize_2dp(realized_pnl_cum + proceeds - cost_removed)
            cash = quantize_2dp(cash + proceeds)
            if cash < ZERO:
                raise LedgerValidationError(
                    f"Cash became negative ({cash}) on {ex.trade_date} after SELL {ex.ticker}"
                )
            remaining = existing.shares - ex.shares
            if remaining == 0:
                del positions[ex.ticker]
            else:
                existing.shares = remaining
                existing.total_cost = quantize_2dp(existing.total_cost - cost_removed)
                existing.last_trade_date = ex.trade_date
        else:
            raise LedgerValidationError(f"Unsupported execution direction: {ex.direction!r}")

    return LedgerReplayResult(
        cash=cash,
        realized_pnl_cum=realized_pnl_cum,
        net_cash_inflow_cum=net_cash_inflow_cum,
        positions=positions,
    )


def compute_available_shares(
    shares: int,
    ticker: str,
    as_of_date: str,
    executions: Sequence[ExecutionRecord],
) -> int:
    """Compute dynamic T+1 sellable shares: max(0, shares - sum(valid same-day BUY shares))."""
    norm_ticker = ticker.strip().upper()
    day = validate_iso_date(as_of_date, "as_of_date")
    bought_today = sum(
        ex.shares
        for ex in executions
        if not ex.is_voided
        and ex.ticker.strip().upper() == norm_ticker
        and ex.direction == "BUY"
        and ex.trade_date == day
    )
    return max(0, shares - bought_today)
