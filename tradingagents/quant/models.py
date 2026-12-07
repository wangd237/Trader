"""Pure-Python domain contracts for the A-share quantitative signal and risk engine."""
from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BoardType(StrEnum):
    """A-share listing board classification."""

    MAIN = "MAIN"
    CHINEXT = "CHINEXT"
    STAR = "STAR"
    BSE = "BSE"


class MarketRegime(StrEnum):
    """Deterministic market or stock trend regime."""

    BULL_TREND = "BULL_TREND"
    RANGE = "RANGE"
    BEAR_TREND = "BEAR_TREND"


class EventRiskLevel(StrEnum):
    """Announcement / catalyst risk severity; UNAVAILABLE fails closed."""

    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    VETO = "VETO"
    UNAVAILABLE = "UNAVAILABLE"


class TradeAction(StrEnum):
    """Final deterministic action emitted by RiskGate."""

    BUY = "BUY"
    HOLD = "HOLD"
    REDUCE = "REDUCE"
    SELL = "SELL"
    NO_TRADE = "NO_TRADE"


class StrategyConfig(BaseModel):
    """Immutable strategy, risk, execution cost, and backtest configuration."""

    model_config = ConfigDict(frozen=True)

    # Universe & liquidity filters
    min_listing_days: int = Field(default=60, ge=1)
    min_avg_turnover_20d: float = Field(default=50_000_000.0, ge=0.0)
    max_bias_ma20: float = Field(default=0.12, gt=0.0, le=1.0)

    # Setup & stop/target geometry
    atr_stop_mult: float = Field(default=2.0, gt=0.0)
    min_stop_atr_mult: float = Field(default=1.0, gt=0.0)
    max_stop_atr_mult: float = Field(default=3.0, gt=0.0)
    max_stop_pct: float = Field(default=0.08, gt=0.0, le=0.5)
    entry_upper_pct: float = Field(default=0.03, gt=0.0, le=0.3)
    tp1_r_mult: float = Field(default=2.0, gt=0.0)
    tp2_r_mult: float = Field(default=3.5, gt=0.0)
    min_rr: float = Field(default=1.5, gt=0.0)

    # Position sizing & risk scales
    max_risk_per_trade: float = Field(default=0.015, gt=0.0, le=0.2)
    max_position_pct: float = Field(default=0.25, gt=0.0, le=1.0)
    range_regime_scale: float = Field(default=0.6, gt=0.0, le=1.0)
    high_event_risk_scale: float = Field(default=0.5, gt=0.0, le=1.0)
    stagnation_review_days: int = Field(default=20, ge=1)
    max_holding_days: int | None = Field(default=None, ge=1)
    default_capital: float = Field(default=100_000.0, gt=0.0)

    # Event & announcement filtering
    lookback_event_days: int = Field(default=14, ge=1)
    enable_announcement_filter: bool = True

    # A-share realistic execution costs
    commission_rate: float = Field(default=0.00025, ge=0.0)
    min_commission: float = Field(default=5.0, ge=0.0)
    stamp_duty_rate: float = Field(default=0.0005, ge=0.0)
    transfer_fee_rate: float = Field(default=0.00001, ge=0.0)
    slippage: float = Field(default=0.001, ge=0.0)

    # Backtest parameters
    warmup_days: int = Field(default=120, ge=60)
    annual_trading_days: int = Field(default=242, ge=1)


class PositionState(BaseModel):
    """Immutable single-ticker position state shared between live RiskGate and backtest."""

    model_config = ConfigDict(frozen=True)

    ticker: str
    shares: int = Field(default=0, ge=0)
    available_shares: int = Field(default=0, ge=0)
    entry_date: str | None = None
    entry_price: float | None = None
    current_stop_loss: float | None = None
    tp1: float | None = None
    tp2: float | None = None
    highest_since_entry: float | None = None
    last_adj_factor: float | None = None
    holding_days: int = Field(default=0, ge=0)
    tp1_hit: bool = False
    pending_forced_exit: bool = False
    stagnation_warning: bool = False
    entry_cost_total: float = Field(default=0.0, ge=0.0)


class PortfolioRiskConfig(BaseModel):
    """Portfolio-level concentration and total risk exposure limits."""

    model_config = ConfigDict(frozen=True)

    max_total_position_pct: float = Field(default=0.80, gt=0.0, le=1.0)
    max_single_position_pct: float = Field(default=0.25, gt=0.0, le=1.0)
    max_industry_pct: float = Field(default=0.35, gt=0.0, le=1.0)
    max_portfolio_risk_pct: float = Field(default=0.06, gt=0.0, le=1.0)


class PositionEvaluation(BaseModel):
    """Unified deterministic exit/hold evaluation shared by live RiskGate and backtest."""

    model_config = ConfigDict(frozen=True)

    action: TradeAction
    sell_shares: int = Field(default=0, ge=0)
    exit_reason: str = ""
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    stagnation_warning: bool = False
    new_stop_loss: float | None = None
    new_highest: float | None = None
    tp1_hit: bool = False
    updated_position: PositionState


class QuantSignalDraft(BaseModel):
    """Deterministic technical indicator and candidate signal output from signal_engine."""

    ticker: str
    trade_date: str
    stock_regime: MarketRegime
    market_regime: MarketRegime
    index_symbol: str
    setup_type: Literal["PULLBACK", "BREAKOUT", "NONE"] = "NONE"
    has_setup: bool = False

    # Raw & adjustment prices
    raw_open: float
    raw_high: float
    raw_low: float
    raw_close: float
    prev_raw_close: float | None = None
    adj_factor: float

    # Daily limit status
    limit_up: float | None = None
    limit_down: float | None = None
    is_limit_up: bool = False
    is_limit_down: bool = False
    is_one_word_limit_up: bool = False
    is_one_word_limit_down: bool = False

    # Candidate trade plan (in raw RMB rounded to 0.01)
    entry_ref: float
    entry_upper: float
    stop_loss: float
    stop_distance: float
    stop_distance_valid: bool
    stop_invalid_reason: str = ""
    tp1: float
    tp2: float
    rr_ratio: float | None = None

    # Key indicator values
    atr14_hfq: float | None = None
    atr14_raw: float | None = None
    adx14: float | None = None
    rsi14: float | None = None
    ma10_hfq: float | None = None
    ma20_hfq: float | None = None
    ma60_hfq: float | None = None
    ema10_hfq: float | None = None
    ema20_hfq: float | None = None
    bias_ma20: float | None = None
    volume_ratio_20: float | None = None
    avg_turnover_20d: float | None = None
    rs20: float | None = None
    rs60: float | None = None
    volatility_pct_20: float | None = None

    available_bars: int = Field(ge=0)
    score: float = 0.0
    reasons: list[str] = Field(default_factory=list)


class EventAssessment(BaseModel):
    """Structured event-risk and catalyst assessment over CNINFO disclosures."""

    ticker: str
    trade_date: str
    event_risk_level: EventRiskLevel
    catalyst_score: int = Field(default=0, ge=-2, le=2)
    veto_keywords_hit: list[str] = Field(default_factory=list)
    high_keywords_hit: list[str] = Field(default_factory=list)
    announcements_checked: int = Field(default=0, ge=0)
    announcement_titles: list[str] = Field(default_factory=list)
    summary: str = ""
    used_llm: bool = False
    fail_closed_reason: str = ""


class RiskCheckResult(BaseModel):
    """Auditable outcome of a single deterministic risk gate."""

    rule: str
    passed: bool
    severity: Literal["INFO", "WARN", "VETO", "SKIPPED_HISTORICAL"]
    detail: str


class TradeSignal(BaseModel):
    """Final actionable or rejected trade signal output from RiskGate."""

    ticker: str
    trade_date: str
    action: TradeAction
    setup_type: str = "NONE"
    stock_regime: MarketRegime
    market_regime: MarketRegime
    index_symbol: str

    entry_ref: float | None = None
    entry_upper: float | None = None
    stop_loss: float | None = None
    tp1: float | None = None
    tp2: float | None = None
    rr_ratio: float | None = None

    suggested_shares: int = Field(default=0, ge=0)
    suggested_notional: float = Field(default=0.0, ge=0.0)
    position_pct: float = Field(default=0.0, ge=0.0)
    risk_amount: float = Field(default=0.0, ge=0.0)

    event_assessment: EventAssessment
    risk_checks: list[RiskCheckResult] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    updated_position: PositionState | None = None
    quant_draft: QuantSignalDraft | None = None


class TradeRecord(BaseModel):
    """Completed round-trip trade record emitted by the bar-level backtester."""

    ticker: str
    signal_date: str
    entry_date: str
    exit_date: str
    shares_entered: int = Field(gt=0)
    shares_exited: int = Field(gt=0)
    entry_price: float = Field(gt=0.0)
    exit_price: float = Field(gt=0.0)
    gross_pnl: float
    net_pnl: float
    total_fees: float = Field(ge=0.0)
    return_pct: float
    r_multiple: float | None = None
    holding_days: int = Field(ge=0)
    exit_reason: str
    setup_type: str = ""
    tp1_executed: bool = False
    notes: str = ""


class BacktestReport(BaseModel):
    """Comprehensive performance and risk report from daily bar-level backtest."""

    ticker: str
    index_symbol: str
    start_date: str
    end_date: str
    initial_capital: float = Field(gt=0.0)
    final_equity: float
    total_return: float
    annualized_return: float | None = None
    benchmark_return: float | None = None
    excess_return: float | None = None
    max_drawdown: float
    sharpe_ratio: float | None = None

    total_trades: int = Field(ge=0)
    winning_trades: int = Field(ge=0)
    losing_trades: int = Field(ge=0)
    win_rate: float | None = None
    avg_win: float | None = None
    avg_loss: float | None = None
    payoff_ratio: float | None = None
    profit_factor: float | None = None
    expectancy: float | None = None
    total_fees: float = Field(default=0.0, ge=0.0)
    trading_days: int = Field(default=0, ge=0)

    low_sample_warning: bool = False
    survivorship_bias_warning: bool = True
    warnings: list[str] = Field(default_factory=list)
    trades: list[TradeRecord] = Field(default_factory=list)
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)
    skipped_entries: list[dict[str, str]] = Field(default_factory=list)
