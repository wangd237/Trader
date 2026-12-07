"""Deterministic A-share exchange rules: boards, price limits, lot sizing, and fees."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal

from tradingagents.quant.models import BoardType, StrategyConfig

_ASHARE_SYMBOL_RE = re.compile(r"^(\d{6})\.(SH|SS|SZ|BJ)$", re.IGNORECASE)
_CHINEXT_REG_DATE = date(2020, 8, 24)
_PRICE_TICK = Decimal("0.01")
_PRICE_EQ_TOL = Decimal("1e-6")


@dataclass(frozen=True)
class TradeCosts:
    """Breakdown of cash notional and transaction fees for an order."""

    notional: float
    commission: float
    stamp_duty: float
    transfer_fee: float
    total_fee: float


def parse_ashare_symbol(symbol: str) -> tuple[str, str]:
    """Parse ``NNNNNN.(SH|SS|SZ|BJ)`` into ``(code, exchange)`` where SS normalizes to SH."""
    if not isinstance(symbol, str):
        raise ValueError(f"Invalid A-share symbol: {symbol!r}")
    match = _ASHARE_SYMBOL_RE.fullmatch(symbol.strip())
    if not match:
        raise ValueError(f"Not an A-share symbol: {symbol!r}")
    code, suffix = match.groups()
    exchange = "SH" if suffix.upper() in {"SH", "SS"} else suffix.upper()
    return code, exchange


def classify_board(symbol: str) -> BoardType:
    """Classify an A-share symbol into MAIN, CHINEXT, STAR, or BSE."""
    code, exchange = parse_ashare_symbol(symbol)
    if exchange == "SH":
        if code.startswith("60"):
            return BoardType.MAIN
        if code.startswith(("688", "689")):
            return BoardType.STAR
    elif exchange == "SZ":
        if code.startswith("00"):
            return BoardType.MAIN
        if code.startswith(("300", "301")):
            return BoardType.CHINEXT
    elif exchange == "BJ" and code.startswith(("43", "83", "87", "92")):
        return BoardType.BSE
    raise ValueError(f"Unsupported or mismatched A-share symbol/board: {symbol!r}")


def normalize_ashare_ticker(ticker: str) -> str:
    """Normalize a user-entered stock code to its canonical exchange-qualified ticker."""
    if not isinstance(ticker, str):
        raise ValueError(f"Invalid A-share symbol: {ticker!r}")
    symbol = ticker.strip().upper()
    if len(symbol) == 6 and symbol.isascii() and symbol.isdecimal():
        if symbol.startswith(("60", "688", "689")):
            symbol += ".SH"
        elif symbol.startswith(("00", "300", "301")):
            symbol += ".SZ"
        elif symbol.startswith(("43", "83", "87", "92")):
            symbol += ".BJ"
    code, exchange = parse_ashare_symbol(symbol)
    canonical = f"{code}.{exchange}"
    classify_board(canonical)
    return canonical


def is_st_name(name: str | None) -> bool:
    """Return True if the security name indicates ST, *ST, or delisting status."""
    if not isinstance(name, str) or not name.strip():
        return False
    upper = name.upper()
    return "ST" in upper or "退" in name


def _to_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return datetime.strptime(value.strip(), "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(f"Invalid trade_date: {value!r}") from exc
    raise ValueError(f"Invalid trade_date type: {value!r}")


def _to_finite_decimal(value: float | int | Decimal | str, name: str = "value") -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} cannot be boolean")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception as exc:
        raise ValueError(f"Invalid numeric {name}: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    return dec


def _to_positive_decimal(value: float | int | Decimal | str, name: str) -> Decimal:
    dec = _to_finite_decimal(value, name)
    if dec <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return dec


def round_price_decimal(value: float | int | Decimal | str) -> Decimal:
    """Round a price to 0.01 RMB using standard A-share ROUND_HALF_UP."""
    dec = _to_finite_decimal(value, "price")
    return dec.quantize(_PRICE_TICK, rounding=ROUND_HALF_UP)


def round_price(value: float | int | Decimal | str) -> float:
    """Round a price to 0.01 RMB using ROUND_HALF_UP and return float."""
    return float(round_price_decimal(value))


def limit_pct(symbol: str, trade_date: str | date | datetime, *, is_st: bool = False) -> Decimal:
    """Return exact daily price-limit ratio for the given symbol, date, and ST flag."""
    board = classify_board(symbol)
    day = _to_date(trade_date)
    if board == BoardType.STAR:
        return Decimal("0.20")
    if board == BoardType.BSE:
        return Decimal("0.30")
    if board == BoardType.CHINEXT:
        if day >= _CHINEXT_REG_DATE:
            return Decimal("0.20")
        return Decimal("0.05") if is_st else Decimal("0.10")
    return Decimal("0.05") if is_st else Decimal("0.10")


def calc_limit_prices_decimal(
    symbol: str,
    prev_close: float | int | Decimal | str,
    trade_date: str | date | datetime,
    *,
    is_st: bool = False,
) -> tuple[Decimal, Decimal]:
    """Compute exact (limit_up, limit_down) Decimals rounded HALF_UP to 0.01 RMB."""
    prev = _to_positive_decimal(prev_close, "prev_close")
    pct = limit_pct(symbol, trade_date, is_st=is_st)
    up = (prev * (Decimal("1") + pct)).quantize(_PRICE_TICK, rounding=ROUND_HALF_UP)
    down = (prev * (Decimal("1") - pct)).quantize(_PRICE_TICK, rounding=ROUND_HALF_UP)
    return up, down


def calc_limit_prices(
    symbol: str,
    prev_close: float | int | Decimal | str,
    trade_date: str | date | datetime,
    *,
    is_st: bool = False,
) -> tuple[float, float]:
    """Compute (limit_up, limit_down) floats rounded HALF_UP to 0.01 RMB."""
    up, down = calc_limit_prices_decimal(symbol, prev_close, trade_date, is_st=is_st)
    return float(up), float(down)


def is_limit_up(close: float, limit_up: float) -> bool:
    """Return True if close reached or exceeded the daily limit-up price."""
    c = _to_finite_decimal(round(float(close), 4), "close")
    up = round_price_decimal(limit_up)
    return c >= up


def is_limit_down(close: float, limit_down: float) -> bool:
    """Return True if close reached or fell below the daily limit-down price."""
    c = _to_finite_decimal(round(float(close), 4), "close")
    down = round_price_decimal(limit_down)
    return c <= down


def _is_one_word(open_p: float, high_p: float, low_p: float, close_p: float) -> bool:
    vals = [_to_finite_decimal(v, "ohlc") for v in (open_p, high_p, low_p, close_p)]
    return max(vals) - min(vals) <= _PRICE_EQ_TOL


def is_one_word_limit_up(
    open_p: float, high_p: float, low_p: float, close_p: float, limit_up: float
) -> bool:
    """Return True for a locked one-word limit-up bar (O==H==L==C >= limit_up)."""
    return _is_one_word(open_p, high_p, low_p, close_p) and is_limit_up(close_p, limit_up)


def is_one_word_limit_down(
    open_p: float, high_p: float, low_p: float, close_p: float, limit_down: float
) -> bool:
    """Return True for a locked one-word limit-down bar (O==H==L==C <= limit_down)."""
    return _is_one_word(open_p, high_p, low_p, close_p) and is_limit_down(close_p, limit_down)


def calc_adj_factor(hfq_close: float, raw_close: float) -> float:
    """Compute positive adjustment factor ``hfq_close / raw_close``; fail fast if invalid."""
    hfq = _to_positive_decimal(hfq_close, "hfq_close")
    raw = _to_positive_decimal(raw_close, "raw_close")
    return float(hfq) / float(raw)


def hfq_to_raw(hfq_price: float, adj_factor: float) -> float:
    """Map an hfq-space price level to raw RMB rounded to 0.01."""
    hfq = _to_finite_decimal(hfq_price, "hfq_price")
    factor = _to_positive_decimal(adj_factor, "adj_factor")
    return float((hfq / factor).quantize(_PRICE_TICK, rounding=ROUND_HALF_UP))


def raw_to_hfq(raw_price: float, adj_factor: float) -> float:
    """Map a raw RMB price level into hfq space."""
    raw = _to_finite_decimal(raw_price, "raw_price")
    factor = _to_positive_decimal(adj_factor, "adj_factor")
    return float(raw) * float(factor)


def round_lot_shares(raw_shares: float) -> int:
    """Floor share quantity to A-share 100-share board lots."""
    if not isinstance(raw_shares, (int, float)) or isinstance(raw_shares, bool):
        raise ValueError(f"Invalid raw_shares: {raw_shares!r}")
    if not math.isfinite(raw_shares) or raw_shares <= 0:
        return 0
    return int(math.floor(raw_shares / 100.0)) * 100


def calc_buy_costs(price: float, shares: int, config: StrategyConfig) -> TradeCosts:
    """Compute buy-side fees: commission (min 5 RMB) + transfer fee (no stamp duty)."""
    if shares <= 0 or price <= 0:
        return TradeCosts(0.0, 0.0, 0.0, 0.0, 0.0)
    notional = float(price) * int(shares)
    commission = max(config.min_commission, notional * config.commission_rate)
    transfer_fee = notional * config.transfer_fee_rate
    total_fee = commission + transfer_fee
    return TradeCosts(
        notional=notional,
        commission=commission,
        stamp_duty=0.0,
        transfer_fee=transfer_fee,
        total_fee=total_fee,
    )


def calc_sell_costs(price: float, shares: int, config: StrategyConfig) -> TradeCosts:
    """Compute sell-side fees: commission (min 5 RMB) + stamp duty + transfer fee."""
    if shares <= 0 or price <= 0:
        return TradeCosts(0.0, 0.0, 0.0, 0.0, 0.0)
    notional = float(price) * int(shares)
    commission = max(config.min_commission, notional * config.commission_rate)
    stamp_duty = notional * config.stamp_duty_rate
    transfer_fee = notional * config.transfer_fee_rate
    total_fee = commission + stamp_duty + transfer_fee
    return TradeCosts(
        notional=notional,
        commission=commission,
        stamp_duty=stamp_duty,
        transfer_fee=transfer_fee,
        total_fee=total_fee,
    )


def calc_lot_shares_with_fee_reserve(
    entry_ref: float,
    stop_dist: float,
    total_equity: float,
    available_cash: float,
    config: StrategyConfig,
    *,
    regime_scale: float = 1.0,
    event_scale: float = 1.0,
) -> int:
    """Size A-share lots under ATR risk budget, notional cap, cash, and 5 RMB min-commission reserve."""
    if (
        entry_ref <= 0
        or stop_dist <= 0
        or total_equity <= 0
        or available_cash <= 0
        or regime_scale <= 0
        or event_scale <= 0
        or not all(
            math.isfinite(x)
            for x in (entry_ref, stop_dist, total_equity, available_cash, regime_scale, event_scale)
        )
    ):
        return 0

    risk_budget = total_equity * config.max_risk_per_trade
    max_notional = min(
        total_equity * config.max_position_pct * regime_scale * event_scale,
        available_cash,
    )
    if max_notional <= config.min_commission:
        return 0

    unit_cost = (
        entry_ref
        * (1.0 + config.slippage)
        * (1.0 + config.commission_rate + config.transfer_fee_rate)
    )
    raw_shares = min(
        risk_budget / stop_dist,
        (max_notional - config.min_commission) / unit_cost,
    )
    shares = round_lot_shares(raw_shares)
    exec_price = entry_ref * (1.0 + config.slippage)
    while shares >= 100:
        costs = calc_buy_costs(exec_price, shares, config)
        if costs.notional + costs.total_fee <= available_cash + 1e-9:
            break
        shares -= 100
    return shares
