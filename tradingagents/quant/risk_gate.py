"""Deterministic 8-gate hard risk filter, ATR lot sizer, and PositionState machine."""
from __future__ import annotations

from tradingagents.quant.ashare_rules import calc_lot_shares_with_fee_reserve, round_price
from tradingagents.quant.models import (
    EventAssessment,
    EventRiskLevel,
    MarketRegime,
    PositionState,
    QuantSignalDraft,
    RiskCheckResult,
    StrategyConfig,
    TradeAction,
    TradeSignal,
)


def _evaluate_hard_gates(
    draft: QuantSignalDraft,
    event: EventAssessment,
    cfg: StrategyConfig,
    *,
    is_st: bool | None,
    historical_mode: bool,
) -> tuple[list[RiskCheckResult], float, float, list[str]]:
    checks: list[RiskCheckResult] = []
    warnings: list[str] = []

    # 1. ST / *ST / delisting check
    if historical_mode and is_st is None:
        checks.append(
            RiskCheckResult(
                rule="st_delist_check",
                passed=True,
                severity="SKIPPED_HISTORICAL",
                detail="No PIT ST/delisting history in backtest; survivorship_bias_warning active",
            )
        )
        warnings.append("survivorship_bias_warning: PIT ST/delisting status unavailable")
    elif is_st is True:
        checks.append(
            RiskCheckResult(
                rule="st_delist_check",
                passed=False,
                severity="VETO",
                detail="Security name indicates ST/*ST/delisting risk",
            )
        )
    elif is_st is None:
        checks.append(
            RiskCheckResult(
                rule="st_delist_check",
                passed=False,
                severity="VETO",
                detail="Live ST/delisting status unavailable (fail-closed)",
            )
        )
    else:
        checks.append(
            RiskCheckResult(
                rule="st_delist_check",
                passed=True,
                severity="INFO",
                detail="Not ST/*ST/delisting",
            )
        )

    # 2. Listing age >= 60 bars
    age_ok = draft.available_bars >= cfg.min_listing_days
    checks.append(
        RiskCheckResult(
            rule="listing_age_check",
            passed=age_ok,
            severity="INFO" if age_ok else "VETO",
            detail=(
                f"available_bars={draft.available_bars} >= {cfg.min_listing_days}"
                if age_ok
                else f"available_bars={draft.available_bars} < {cfg.min_listing_days}"
            ),
        )
    )

    # 3. 20d avg turnover >= 50M RMB
    turnover = draft.avg_turnover_20d
    liq_ok = turnover is not None and turnover >= cfg.min_avg_turnover_20d
    checks.append(
        RiskCheckResult(
            rule="liquidity_check",
            passed=liq_ok,
            severity="INFO" if liq_ok else "VETO",
            detail=(
                f"avg_turnover_20d={turnover:,.0f} >= {cfg.min_avg_turnover_20d:,.0f}"
                if liq_ok and turnover is not None
                else f"avg_turnover_20d={turnover or 0.0:,.0f} < {cfg.min_avg_turnover_20d:,.0f}"
            ),
        )
    )

    # 4. Daily limit-up & overheat MA20 bias check
    bias = draft.bias_ma20
    if draft.is_limit_up:
        checks.append(
            RiskCheckResult(
                rule="limit_and_overheat_check",
                passed=False,
                severity="VETO",
                detail="Daily limit-up reached; cannot chase",
            )
        )
    elif bias is None or bias > cfg.max_bias_ma20:
        detail = (
            "MA20 bias unavailable"
            if bias is None
            else f"MA20 bias {bias:.2%} > {cfg.max_bias_ma20:.0%}"
        )
        checks.append(
            RiskCheckResult(
                rule="limit_and_overheat_check",
                passed=False,
                severity="VETO",
                detail=detail,
            )
        )
    else:
        checks.append(
            RiskCheckResult(
                rule="limit_and_overheat_check",
                passed=True,
                severity="INFO",
                detail=f"Not limit-up and MA20 bias {bias:.2%} <= {cfg.max_bias_ma20:.0%}",
            )
        )

    # 5. Benchmark Market Regime check
    regime_scale = 1.0
    if draft.market_regime == MarketRegime.BEAR_TREND:
        checks.append(
            RiskCheckResult(
                rule="market_regime_check",
                passed=False,
                severity="VETO",
                detail=f"Benchmark {draft.index_symbol} in BEAR_TREND; new longs blocked",
            )
        )
    elif draft.market_regime == MarketRegime.RANGE:
        regime_scale = cfg.range_regime_scale
        checks.append(
            RiskCheckResult(
                rule="market_regime_check",
                passed=True,
                severity="WARN",
                detail=f"Benchmark {draft.index_symbol} in RANGE; cap scaled by {regime_scale:.2f}",
            )
        )
    else:
        checks.append(
            RiskCheckResult(
                rule="market_regime_check",
                passed=True,
                severity="INFO",
                detail=f"Benchmark {draft.index_symbol} in BULL_TREND",
            )
        )

    # 6. Stop distance bounds & min R:R check
    rr_ok = draft.rr_ratio is not None and draft.rr_ratio >= cfg.min_rr
    stop_rr_ok = draft.stop_distance_valid and rr_ok
    if not draft.stop_distance_valid:
        stop_detail = draft.stop_invalid_reason or "stop distance invalid"
    elif not rr_ok:
        stop_detail = f"rr_ratio={draft.rr_ratio} < {cfg.min_rr}"
    else:
        stop_detail = f"stop_dist={draft.stop_distance:.2f}, rr_ratio={draft.rr_ratio:.2f}"
    checks.append(
        RiskCheckResult(
            rule="stop_and_rr_check",
            passed=stop_rr_ok,
            severity="INFO" if stop_rr_ok else "VETO",
            detail=stop_detail,
        )
    )

    # 7. Event risk check (Fail-Closed on UNAVAILABLE)
    event_scale = 1.0
    if event.event_risk_level in (EventRiskLevel.VETO, EventRiskLevel.UNAVAILABLE):
        checks.append(
            RiskCheckResult(
                rule="event_risk_check",
                passed=False,
                severity="VETO",
                detail=(
                    f"Event risk {event.event_risk_level}: "
                    f"{event.fail_closed_reason or event.summary}"
                ),
            )
        )
    elif event.event_risk_level == EventRiskLevel.HIGH:
        event_scale = cfg.high_event_risk_scale
        checks.append(
            RiskCheckResult(
                rule="event_risk_check",
                passed=True,
                severity="WARN",
                detail=f"Event risk HIGH; cap scaled by {event_scale:.2f}",
            )
        )
    else:
        checks.append(
            RiskCheckResult(
                rule="event_risk_check",
                passed=True,
                severity="INFO",
                detail=f"Event risk level {event.event_risk_level}",
            )
        )

    return checks, regime_scale, event_scale, warnings


def _evaluate_holding_position(
    draft: QuantSignalDraft,
    event: EventAssessment,
    pos: PositionState,
    cfg: StrategyConfig,
    checks: list[RiskCheckResult],
    warnings: list[str],
) -> TradeSignal:
    cur_stop = pos.current_stop_loss if pos.current_stop_loss is not None else draft.stop_loss
    base_high = pos.highest_since_entry if pos.highest_since_entry is not None else (pos.entry_price or draft.raw_high)
    new_highest = max(base_high, draft.raw_high)

    exit_reasons: list[str] = []
    if event.event_risk_level == EventRiskLevel.VETO:
        exit_reasons.append("Event assessment VETO triggered forced exit")
    if cur_stop is not None and draft.raw_close < cur_stop:
        exit_reasons.append(f"Close {draft.raw_close:.2f} < trailing stop {cur_stop:.2f}")
    if draft.stock_regime == MarketRegime.BEAR_TREND:
        exit_reasons.append("Stock regime deteriorated to BEAR_TREND")
    if pos.holding_days >= cfg.max_holding_days:
        exit_reasons.append(f"Holding days {pos.holding_days} >= max {cfg.max_holding_days}")

    if exit_reasons:
        checks.append(
            RiskCheckResult(
                rule="position_sizing_check",
                passed=True,
                severity="WARN",
                detail="Exit triggered for existing holding: " + "; ".join(exit_reasons),
            )
        )
        return TradeSignal(
            ticker=draft.ticker,
            trade_date=draft.trade_date,
            action=TradeAction.SELL,
            setup_type=draft.setup_type,
            stock_regime=draft.stock_regime,
            market_regime=draft.market_regime,
            index_symbol=draft.index_symbol,
            entry_ref=pos.entry_price or draft.entry_ref,
            entry_upper=draft.entry_upper,
            stop_loss=cur_stop,
            tp1=pos.tp1 or draft.tp1,
            tp2=pos.tp2 or draft.tp2,
            rr_ratio=draft.rr_ratio,
            suggested_shares=pos.shares,
            suggested_notional=round(pos.shares * draft.raw_close, 2),
            position_pct=0.0,
            risk_amount=0.0,
            event_assessment=event,
            risk_checks=checks,
            blocking_reasons=[],
            warnings=warnings + exit_reasons,
            updated_position=pos,
            quant_draft=draft,
        )

    # Hold & raise trailing stop monotonically
    new_stop = cur_stop
    if draft.atr14_raw is not None and draft.atr14_raw > 0:
        candidate_stop = round_price(new_highest - cfg.atr_stop_mult * draft.atr14_raw)
        new_stop = max(cur_stop, candidate_stop)

    updated_pos = pos.model_copy(
        update={
            "highest_since_entry": new_highest,
            "current_stop_loss": new_stop,
        }
    )
    checks.append(
        RiskCheckResult(
            rule="position_sizing_check",
            passed=True,
            severity="INFO",
            detail=f"Hold {pos.shares} shares; trailing stop updated {cur_stop:.2f} -> {new_stop:.2f}",
        )
    )
    return TradeSignal(
        ticker=draft.ticker,
        trade_date=draft.trade_date,
        action=TradeAction.HOLD,
        setup_type=draft.setup_type,
        stock_regime=draft.stock_regime,
        market_regime=draft.market_regime,
        index_symbol=draft.index_symbol,
        entry_ref=pos.entry_price or draft.entry_ref,
        entry_upper=draft.entry_upper,
        stop_loss=new_stop,
        tp1=pos.tp1 or draft.tp1,
        tp2=pos.tp2 or draft.tp2,
        rr_ratio=draft.rr_ratio,
        suggested_shares=0,
        suggested_notional=round(pos.shares * draft.raw_close, 2),
        position_pct=0.0,
        risk_amount=0.0,
        event_assessment=event,
        risk_checks=checks,
        blocking_reasons=[],
        warnings=warnings,
        updated_position=updated_pos,
        quant_draft=draft,
    )


def apply_risk_gate(
    draft: QuantSignalDraft,
    event: EventAssessment,
    *,
    position: PositionState | None = None,
    total_equity: float | None = None,
    available_cash: float | None = None,
    config: StrategyConfig | None = None,
    is_st: bool | None = None,
    historical_mode: bool = False,
) -> TradeSignal:
    """Apply all 8 deterministic hard risk gates, size lots, and step PositionState."""
    cfg = config or StrategyConfig()
    pos = position or PositionState(ticker=draft.ticker)
    equity = float(total_equity) if total_equity is not None else cfg.default_capital
    cash = float(available_cash) if available_cash is not None else equity

    checks, regime_scale, event_scale, warnings = _evaluate_hard_gates(
        draft, event, cfg, is_st=is_st, historical_mode=historical_mode
    )

    if pos.shares > 0:
        return _evaluate_holding_position(draft, event, pos, cfg, checks, warnings)

    # 8. ATR volatility sizing with 100-share board lot & 5 RMB min-commission reserve
    shares = calc_lot_shares_with_fee_reserve(
        entry_ref=draft.entry_ref,
        stop_dist=draft.stop_distance,
        total_equity=equity,
        available_cash=cash,
        config=cfg,
        regime_scale=regime_scale,
        event_scale=event_scale,
    )
    if shares < 100:
        checks.append(
            RiskCheckResult(
                rule="position_sizing_check",
                passed=False,
                severity="VETO",
                detail="insufficient_capital_for_one_lot",
            )
        )
    else:
        checks.append(
            RiskCheckResult(
                rule="position_sizing_check",
                passed=True,
                severity="INFO",
                detail=f"Sized {shares} shares (regime_scale={regime_scale:.2f}, event_scale={event_scale:.2f})",
            )
        )

    blocking_reasons = [f"{c.rule}: {c.detail}" for c in checks if not c.passed]
    if not draft.has_setup:
        blocking_reasons.append("setup_check: No qualified Setup A/B long signal")

    if not blocking_reasons and shares >= 100:
        notional = round(shares * draft.entry_ref, 2)
        pos_pct = round(notional / equity, 4) if equity > 0 else 0.0
        risk_amt = round(shares * draft.stop_distance, 2)
        return TradeSignal(
            ticker=draft.ticker,
            trade_date=draft.trade_date,
            action=TradeAction.BUY,
            setup_type=draft.setup_type,
            stock_regime=draft.stock_regime,
            market_regime=draft.market_regime,
            index_symbol=draft.index_symbol,
            entry_ref=draft.entry_ref,
            entry_upper=draft.entry_upper,
            stop_loss=draft.stop_loss,
            tp1=draft.tp1,
            tp2=draft.tp2,
            rr_ratio=draft.rr_ratio,
            suggested_shares=shares,
            suggested_notional=notional,
            position_pct=pos_pct,
            risk_amount=risk_amt,
            event_assessment=event,
            risk_checks=checks,
            blocking_reasons=[],
            warnings=warnings,
            updated_position=pos,
            quant_draft=draft,
        )

    return TradeSignal(
        ticker=draft.ticker,
        trade_date=draft.trade_date,
        action=TradeAction.NO_TRADE,
        setup_type=draft.setup_type,
        stock_regime=draft.stock_regime,
        market_regime=draft.market_regime,
        index_symbol=draft.index_symbol,
        entry_ref=draft.entry_ref,
        entry_upper=draft.entry_upper,
        stop_loss=draft.stop_loss,
        tp1=draft.tp1,
        tp2=draft.tp2,
        rr_ratio=draft.rr_ratio,
        suggested_shares=0,
        suggested_notional=0.0,
        position_pct=0.0,
        risk_amount=0.0,
        event_assessment=event,
        risk_checks=checks,
        blocking_reasons=blocking_reasons,
        warnings=warnings,
        updated_position=pos,
        quant_draft=draft,
    )
