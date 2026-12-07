"""Daily bar-level A-share simulation engine sharing pure quant & RiskGate contracts."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tradingagents.dataflows.vendors.ashare import (
    load_announcements,
    load_dual_ohlcv,
    load_index_ohlcv,
    resolve_index_for_ashare,
)
from tradingagents.quant.ashare_rules import (
    calc_buy_costs,
    calc_limit_prices,
    calc_sell_costs,
    classify_board,
    is_one_word_limit_down,
    is_one_word_limit_up,
)
from tradingagents.quant.event_filter import assess_events
from tradingagents.quant.indicators import compute_indicators
from tradingagents.quant.models import (
    BacktestReport,
    EventRiskLevel,
    MarketRegime,
    PositionState,
    StrategyConfig,
    TradeAction,
    TradeRecord,
    TradeSignal,
)
from tradingagents.quant.risk_gate import (
    apply_risk_gate,
    evaluate_position_exit,
    scale_position_levels_for_adj_factor,
)
from tradingagents.quant.signal_engine import evaluate_quant_signal


@dataclass
class _OpenTrade:
    ticker: str
    signal_date: str
    entry_date: str
    shares_entered: int
    entry_price: float
    entry_notional: float
    entry_fee: float
    initial_stop_dist: float
    setup_type: str
    total_fees: float
    shares_exited: int = 0
    gross_exit_value: float = 0.0
    tp1_executed: bool = False


def _validate_backtest_inputs(start_date: str, end_date: str, initial_capital: float) -> tuple[pd.Timestamp, pd.Timestamp]:
    if initial_capital <= 0 or not math.isfinite(initial_capital):
        raise ValueError(f"initial_capital must be positive, got {initial_capital!r}")
    try:
        s_ts = pd.Timestamp(start_date).normalize()
        e_ts = pd.Timestamp(end_date).normalize()
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid backtest dates: {start_date!r}..{end_date!r}") from exc
    if pd.isna(s_ts) or pd.isna(e_ts) or s_ts > e_ts:
        raise ValueError(f"Invalid backtest date window: {start_date}..{end_date}")
    return s_ts, e_ts


def _sell_shares(
    *,
    shares_to_sell: int,
    raw_exec_price: float,
    exit_date: str,
    exit_reason: str,
    cfg: StrategyConfig,
    open_trade: _OpenTrade,
    pos: PositionState,
    cash: float,
    trades: list[TradeRecord],
) -> tuple[float, PositionState, _OpenTrade | None]:
    costs = calc_sell_costs(raw_exec_price, shares_to_sell, cfg)
    cash += costs.notional - costs.total_fee
    open_trade.shares_exited += shares_to_sell
    open_trade.total_fees += costs.total_fee
    open_trade.gross_exit_value += costs.notional

    remaining = pos.shares - shares_to_sell
    if remaining == 0:
        gross_pnl = open_trade.gross_exit_value - open_trade.entry_notional
        net_pnl = gross_pnl - open_trade.total_fees
        avg_exit = open_trade.gross_exit_value / open_trade.shares_exited
        cost_basis = open_trade.entry_notional + open_trade.entry_fee
        ret_pct = net_pnl / cost_basis if cost_basis > 0 else 0.0
        risk_denom = open_trade.shares_entered * open_trade.initial_stop_dist
        r_mult = (net_pnl / risk_denom) if risk_denom > 0 else None
        trades.append(
            TradeRecord(
                ticker=open_trade.ticker,
                signal_date=open_trade.signal_date,
                entry_date=open_trade.entry_date,
                exit_date=exit_date,
                shares_entered=open_trade.shares_entered,
                shares_exited=open_trade.shares_exited,
                entry_price=round(open_trade.entry_price, 6),
                exit_price=round(avg_exit, 6),
                gross_pnl=round(gross_pnl, 4),
                net_pnl=round(net_pnl, 4),
                total_fees=round(open_trade.total_fees, 4),
                return_pct=round(ret_pct, 6),
                r_multiple=round(r_mult, 4) if r_mult is not None else None,
                holding_days=max(1, pos.holding_days),
                exit_reason=exit_reason,
                setup_type=open_trade.setup_type,
                tp1_executed=open_trade.tp1_executed,
            )
        )
        return cash, PositionState(ticker=pos.ticker), None

    updated_pos = pos.model_copy(
        update={
            "shares": remaining,
            "available_shares": remaining,
        }
    )
    return cash, updated_pos, open_trade


def _process_existing_position(
    *,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    today_str: str,
    one_word_down: bool,
    pending_sell_signal: bool,
    cfg: StrategyConfig,
    pos: PositionState,
    open_trade: _OpenTrade,
    cash: float,
    trades: list[TradeRecord],
) -> tuple[float, PositionState, _OpenTrade | None, bool]:
    """Process T+1+ exits via unified evaluate_position_exit; return updated state and cleared sell flag."""
    if pos.available_shares <= 0 or pos.entry_date == today_str:
        return cash, pos, open_trade, pending_sell_signal

    if one_word_down:
        return (
            cash,
            pos.model_copy(update={"pending_forced_exit": True}),
            open_trade,
            pending_sell_signal,
        )

    if pos.pending_forced_exit or pending_sell_signal:
        reason = "FORCED_EXIT_AFTER_LIMIT_DOWN" if pos.pending_forced_exit else "SIGNAL_SELL"
        exec_price = bar_open * (1.0 - cfg.slippage)
        cash, pos, active = _sell_shares(
            shares_to_sell=pos.shares,
            raw_exec_price=exec_price,
            exit_date=today_str,
            exit_reason=reason,
            cfg=cfg,
            open_trade=open_trade,
            pos=pos,
            cash=cash,
            trades=trades,
        )
        return cash, pos, active, False

    eval_res = evaluate_position_exit(
        pos,
        raw_close=bar_close,
        raw_high=bar_high,
        raw_low=bar_low,
        stock_regime=MarketRegime.BULL_TREND,
        event_risk_level=EventRiskLevel.NONE,
        atr14_raw=None,
        config=cfg,
        intraday_mode=True,
    )

    if eval_res.action == TradeAction.SELL and eval_res.exit_reason == "STOP_LOSS":
        raw_fill = min(bar_open, pos.current_stop_loss)
        exec_price = raw_fill * (1.0 - cfg.slippage)
        cash, pos, active = _sell_shares(
            shares_to_sell=pos.shares,
            raw_exec_price=exec_price,
            exit_date=today_str,
            exit_reason="STOP_LOSS",
            cfg=cfg,
            open_trade=open_trade,
            pos=pos,
            cash=cash,
            trades=trades,
        )
        return cash, pos, active, False

    active: _OpenTrade | None = open_trade
    if eval_res.action == TradeAction.SELL and eval_res.exit_reason == "TP1_FULL":
        exec_price = max(bar_open, pos.tp1) * (1.0 - cfg.slippage)
        active.tp1_executed = True
        cash, pos, active = _sell_shares(
            shares_to_sell=pos.shares,
            raw_exec_price=exec_price,
            exit_date=today_str,
            exit_reason="TP1_FULL",
            cfg=cfg,
            open_trade=active,
            pos=pos,
            cash=cash,
            trades=trades,
        )
        return cash, pos, active, False

    if eval_res.action == TradeAction.REDUCE and eval_res.sell_shares >= 100:
        exec_price = max(bar_open, pos.tp1) * (1.0 - cfg.slippage)
        active.tp1_executed = True
        cash, pos, active = _sell_shares(
            shares_to_sell=eval_res.sell_shares,
            raw_exec_price=exec_price,
            exit_date=today_str,
            exit_reason="TP1_PARTIAL",
            cfg=cfg,
            open_trade=active,
            pos=pos,
            cash=cash,
            trades=trades,
        )
        pos = pos.model_copy(
            update={
                "tp1_hit": True,
                "current_stop_loss": eval_res.new_stop_loss,
            }
        )
        eval_tp2 = evaluate_position_exit(
            pos,
            raw_close=bar_close,
            raw_high=bar_high,
            raw_low=bar_low,
            stock_regime=MarketRegime.BULL_TREND,
            event_risk_level=EventRiskLevel.NONE,
            atr14_raw=None,
            config=cfg,
            intraday_mode=True,
        )
        if eval_tp2.action == TradeAction.SELL and eval_tp2.exit_reason == "TP2_EXIT" and active is not None:
            exec_price2 = max(bar_open, pos.tp2) * (1.0 - cfg.slippage)
            cash, pos, active = _sell_shares(
                shares_to_sell=pos.shares,
                raw_exec_price=exec_price2,
                exit_date=today_str,
                exit_reason="TP1_TP2",
                cfg=cfg,
                open_trade=active,
                pos=pos,
                cash=cash,
                trades=trades,
            )
        return cash, pos, active, False

    if eval_res.action == TradeAction.SELL and eval_res.exit_reason == "TP2_EXIT":
        exec_price = max(bar_open, pos.tp2) * (1.0 - cfg.slippage)
        cash, pos, active = _sell_shares(
            shares_to_sell=pos.shares,
            raw_exec_price=exec_price,
            exit_date=today_str,
            exit_reason="TP1_TP2" if active.tp1_executed else "TP2_EXIT",
            cfg=cfg,
            open_trade=active,
            pos=pos,
            cash=cash,
            trades=trades,
        )
        return cash, pos, active, False

    return cash, pos, active, False


def _try_execute_pending_buy(
    *,
    pending_buy: TradeSignal,
    bar_open: float,
    bar_high: float,
    adj_factor: float | None,
    today_str: str,
    one_word_up: bool,
    cfg: StrategyConfig,
    cash: float,
    skipped_entries: list[dict[str, str]],
) -> tuple[float, PositionState | None, _OpenTrade | None]:
    if one_word_up:
        skipped_entries.append({"date": today_str, "reason": "one_word_limit_up"})
        return cash, None, None
    if pending_buy.stop_loss is not None and bar_open <= pending_buy.stop_loss:
        skipped_entries.append({"date": today_str, "reason": "open_below_stop_loss"})
        return cash, None, None
    if pending_buy.entry_upper is not None and bar_open > pending_buy.entry_upper:
        skipped_entries.append({"date": today_str, "reason": "open_above_entry_upper"})
        return cash, None, None

    exec_price = bar_open * (1.0 + cfg.slippage)
    shares = pending_buy.suggested_shares
    while shares >= 100:
        costs = calc_buy_costs(exec_price, shares, cfg)
        if costs.notional + costs.total_fee <= cash + 1e-9:
            break
        shares -= 100
    if shares < 100:
        skipped_entries.append({"date": today_str, "reason": "insufficient_cash_at_open"})
        return cash, None, None

    costs = calc_buy_costs(exec_price, shares, cfg)
    cash -= costs.notional + costs.total_fee
    pos = PositionState(
        ticker=pending_buy.ticker,
        shares=shares,
        available_shares=0,  # T+1 lock: cannot sell on entry day
        entry_date=today_str,
        entry_price=exec_price,
        current_stop_loss=pending_buy.stop_loss,
        tp1=pending_buy.tp1,
        tp2=pending_buy.tp2,
        highest_since_entry=bar_high,
        last_adj_factor=adj_factor,
        holding_days=0,
        tp1_hit=False,
        entry_cost_total=costs.notional + costs.total_fee,
    )
    stop_dist = max(0.0, (pending_buy.entry_ref or exec_price) - (pending_buy.stop_loss or 0.0))
    open_trade = _OpenTrade(
        ticker=pending_buy.ticker,
        signal_date=pending_buy.trade_date,
        entry_date=today_str,
        shares_entered=shares,
        entry_price=exec_price,
        entry_notional=costs.notional,
        entry_fee=costs.total_fee,
        initial_stop_dist=stop_dist,
        setup_type=pending_buy.setup_type,
        total_fees=costs.total_fee,
    )
    return cash, pos, open_trade


def _compute_report_metrics(
    *,
    ticker: str,
    index_symbol: str,
    start_date: str,
    end_date: str,
    initial_capital: float,
    cfg: StrategyConfig,
    trades: list[TradeRecord],
    equity_curve: list[dict[str, Any]],
    skipped_entries: list[dict[str, str]],
    bench_start: float | None,
    bench_end: float | None,
    has_open_position: bool,
    is_st: bool | None,
    open_trade_fees: float = 0.0,
    stagnation_dates: list[str] | None = None,
    stagnation_review_days: int = 20,
) -> BacktestReport:
    trading_days = len(equity_curve)
    final_equity = float(equity_curve[-1]["equity"]) if equity_curve else float(initial_capital)
    total_return = (final_equity / initial_capital) - 1.0
    annualized_return = (
        ((final_equity / initial_capital) ** (cfg.annual_trading_days / trading_days) - 1.0)
        if trading_days > 0 and final_equity > 0
        else None
    )

    benchmark_return = (
        (bench_end / bench_start - 1.0)
        if (bench_start is not None and bench_end is not None and bench_start > 0)
        else None
    )
    excess_return = (total_return - benchmark_return) if benchmark_return is not None else None

    equities = np.array([pt["equity"] for pt in equity_curve], dtype=float)
    if len(equities) > 0:
        peaks = np.maximum.accumulate(equities)
        drawdowns = np.where(peaks > 0, (peaks - equities) / peaks, 0.0)
        max_drawdown = float(np.max(drawdowns))
    else:
        max_drawdown = 0.0

    sharpe_ratio: float | None = None
    if len(equities) >= 3:
        prev = equities[:-1]
        valid = prev > 0
        if np.all(valid):
            rets = np.diff(equities) / prev
            std = float(np.std(rets, ddof=1))
            if std > 0:
                sharpe_ratio = float(np.mean(rets) / std * math.sqrt(cfg.annual_trading_days))

    total_trades = len(trades)
    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [t.net_pnl for t in trades if t.net_pnl <= 0]
    win_rate = (len(wins) / total_trades) if total_trades > 0 else None
    avg_win = (sum(wins) / len(wins)) if wins else None
    avg_loss = (sum(losses) / len(losses)) if losses else None
    payoff_ratio = (
        abs(avg_win / avg_loss)
        if (avg_win is not None and avg_loss is not None and avg_loss != 0)
        else None
    )
    profit_factor = (
        (sum(wins) / abs(sum(losses)))
        if (wins and losses and sum(losses) != 0)
        else None
    )
    expectancy = (sum(t.net_pnl for t in trades) / total_trades) if total_trades > 0 else None
    total_fees = sum(t.total_fees for t in trades) + float(open_trade_fees)

    low_sample_warning = total_trades < 15
    survivorship_bias_warning = is_st is None
    warnings: list[str] = []
    if low_sample_warning:
        warnings.append("low_sample_warning: total_trades < 15; backtest statistics have low statistical power")
    if survivorship_bias_warning:
        warnings.append("survivorship_bias_warning: historical backtest has no point-in-time ST/delisting table")
    if has_open_position:
        warnings.append("open_position_at_end_date: remaining shares marked to market at end_date")
    if stagnation_dates:
        warnings.append(
            f"stagnation_warning: held >= {stagnation_review_days} trading days without profit "
            f"(triggered on {len(stagnation_dates)} bar(s), first {stagnation_dates[0]})"
        )

    return BacktestReport(
        ticker=ticker,
        index_symbol=index_symbol,
        start_date=start_date,
        end_date=end_date,
        initial_capital=initial_capital,
        final_equity=round(final_equity, 4),
        total_return=round(total_return, 6),
        annualized_return=round(annualized_return, 6) if annualized_return is not None else None,
        benchmark_return=round(benchmark_return, 6) if benchmark_return is not None else None,
        excess_return=round(excess_return, 6) if excess_return is not None else None,
        max_drawdown=round(max_drawdown, 6),
        sharpe_ratio=round(sharpe_ratio, 4) if sharpe_ratio is not None else None,
        total_trades=total_trades,
        winning_trades=len(wins),
        losing_trades=len(losses),
        win_rate=round(win_rate, 6) if win_rate is not None else None,
        avg_win=round(avg_win, 4) if avg_win is not None else None,
        avg_loss=round(avg_loss, 4) if avg_loss is not None else None,
        payoff_ratio=round(payoff_ratio, 4) if payoff_ratio is not None else None,
        profit_factor=round(profit_factor, 4) if profit_factor is not None else None,
        expectancy=round(expectancy, 4) if expectancy is not None else None,
        total_fees=round(total_fees, 4),
        trading_days=trading_days,
        low_sample_warning=low_sample_warning,
        survivorship_bias_warning=survivorship_bias_warning,
        warnings=warnings,
        trades=trades,
        equity_curve=equity_curve,
        skipped_entries=skipped_entries,
    )


def run_backtest(
    ticker: str,
    start_date: str,
    end_date: str,
    *,
    initial_capital: float = 100_000.0,
    config: StrategyConfig | None = None,
    use_llm: bool = False,
    llm: Any = None,
    cache_dir: str | Path | None = None,
    stock_df: pd.DataFrame | None = None,
    index_df: pd.DataFrame | None = None,
    announcements_fetcher: Callable[[str, str, str], list[dict[str, Any]]] | None = None,
    is_st: bool | None = None,
) -> BacktestReport:
    """Run deterministic daily bar-level A-share simulation with T+1, limits, and realistic fees."""
    cfg = config or StrategyConfig()
    norm_ticker = ticker.strip().upper()
    classify_board(norm_ticker)
    index_symbol = resolve_index_for_ashare(norm_ticker)
    start_ts, end_ts = _validate_backtest_inputs(start_date, end_date, initial_capital)

    if stock_df is None or index_df is None:
        warmup_start = (start_ts - pd.Timedelta(days=max(240, cfg.warmup_days * 2))).strftime("%Y-%m-%d")
        if stock_df is None:
            stock_df = load_dual_ohlcv(norm_ticker, warmup_start, end_date, cache_dir=cache_dir)
        if index_df is None:
            index_df = load_index_ohlcv(index_symbol, warmup_start, end_date, cache_dir=cache_dir)

    ind_df = compute_indicators(stock_df, index_df)
    ind_df = ind_df[ind_df["Date"] <= end_ts].reset_index(drop=True)
    sim_indices = ind_df.index[ind_df["Date"] >= start_ts].tolist()
    if not sim_indices:
        raise ValueError(f"No trading bars for {norm_ticker} in {start_date}..{end_date}")

    cash = float(initial_capital)
    pos = PositionState(ticker=norm_ticker)
    open_trade: _OpenTrade | None = None
    pending_buy: TradeSignal | None = None
    pending_sell_signal = False
    trades: list[TradeRecord] = []
    equity_curve: list[dict[str, Any]] = []
    skipped_entries: list[dict[str, str]] = []
    stagnation_dates: list[str] = []

    first_sim = sim_indices[0]
    bench_start = (
        float(ind_df.loc[first_sim - 1, "IndexClose"])
        if first_sim > 0 and pd.notna(ind_df.loc[first_sim - 1, "IndexClose"])
        else (
            float(ind_df.loc[first_sim, "IndexClose"])
            if pd.notna(ind_df.loc[first_sim, "IndexClose"])
            else None
        )
    )
    bench_end: float | None = None

    for i in sim_indices:
        row = ind_df.iloc[i]
        today_str = pd.Timestamp(row["Date"]).strftime("%Y-%m-%d")
        bar_open = float(row["Open"])
        bar_high = float(row["High"])
        bar_low = float(row["Low"])
        bar_close = float(row["Close"])
        curr_adj = float(row["AdjFactor"]) if "AdjFactor" in row and pd.notna(row["AdjFactor"]) else None

        if pos.shares > 0 and pos.last_adj_factor is not None and curr_adj is not None and abs(curr_adj - pos.last_adj_factor) > 1e-12:
            pos = scale_position_levels_for_adj_factor(
                pos,
                prev_adj_factor=pos.last_adj_factor,
                curr_adj_factor=curr_adj,
            )

        prev_close = float(ind_df.loc[i - 1, "Close"]) if i > 0 else None
        one_word_up = False
        one_word_down = False
        if prev_close is not None and prev_close > 0:
            lim_up, lim_down = calc_limit_prices(norm_ticker, prev_close, today_str, is_st=bool(is_st))
            one_word_up = is_one_word_limit_up(bar_open, bar_high, bar_low, bar_close, lim_up)
            one_word_down = is_one_word_limit_down(bar_open, bar_high, bar_low, bar_close, lim_down)

        # 1. Process exits on existing holdings (strictly >= T+1 after buy day)
        if pos.shares > 0 and open_trade is not None:
            cash, pos, open_trade, pending_sell_signal = _process_existing_position(
                bar_open=bar_open,
                bar_high=bar_high,
                bar_low=bar_low,
                bar_close=bar_close,
                today_str=today_str,
                one_word_down=one_word_down,
                pending_sell_signal=pending_sell_signal,
                cfg=cfg,
                pos=pos,
                open_trade=open_trade,
                cash=cash,
                trades=trades,
            )

        # 2. Execute pending BUY from yesterday's EOD signal if flat
        if pending_buy is not None:
            if pos.shares == 0:
                cash, new_pos, new_trade = _try_execute_pending_buy(
                    pending_buy=pending_buy,
                    bar_open=bar_open,
                    bar_high=bar_high,
                    adj_factor=curr_adj,
                    today_str=today_str,
                    one_word_up=one_word_up,
                    cfg=cfg,
                    cash=cash,
                    skipped_entries=skipped_entries,
                )
                if new_pos is not None and new_trade is not None:
                    pos = new_pos
                    open_trade = new_trade
            pending_buy = None

        # 3. EOD mark-to-market & T+1 unlock / holding day increment
        if pos.shares > 0:
            pos = pos.model_copy(
                update={
                    "available_shares": pos.shares,
                    "holding_days": pos.holding_days + 1,
                }
            )
        equity = cash + pos.shares * bar_close
        idx_close = float(row["IndexClose"]) if pd.notna(row["IndexClose"]) else None
        if idx_close is not None:
            bench_end = idx_close
        bench_nav = (
            initial_capital * (idx_close / bench_start)
            if (idx_close is not None and bench_start is not None and bench_start > 0)
            else None
        )
        equity_curve.append(
            {
                "date": today_str,
                "equity": round(equity, 4),
                "cash": round(cash, 4),
                "shares": pos.shares,
                "benchmark_equity": round(bench_nav, 4) if bench_nav is not None else None,
            }
        )

        # 4. EOD signal evaluation & RiskGate for next trading day
        draft = evaluate_quant_signal(
            ind_df,
            row_idx=i,
            ticker=norm_ticker,
            index_symbol=index_symbol,
            config=cfg,
            is_st=bool(is_st),
        )
        fetcher = announcements_fetcher
        if use_llm and fetcher is None:
            fetcher = load_announcements
        event = assess_events(
            ticker=norm_ticker,
            trade_date=today_str,
            fetcher=fetcher,
            use_llm=use_llm,
            llm=llm,
            config=cfg,
        )
        signal = apply_risk_gate(
            draft,
            event,
            position=pos,
            total_equity=equity,
            available_cash=cash,
            config=cfg,
            is_st=is_st,
            historical_mode=(is_st is None),
        )
        if pos.shares == 0:
            if signal.action == TradeAction.BUY:
                pending_buy = signal
        else:
            if signal.action == TradeAction.SELL:
                pending_sell_signal = True
            elif signal.action == TradeAction.REDUCE:
                # T+0 intraday spike above TP1 cannot sell today; preserve new high without setting tp1_hit
                cur_high = pos.highest_since_entry if pos.highest_since_entry is not None else bar_high
                pos = pos.model_copy(update={"highest_since_entry": max(cur_high, bar_high)})
            elif signal.action == TradeAction.HOLD and signal.updated_position is not None:
                pos = signal.updated_position
                if pos.stagnation_warning:
                    stagnation_dates.append(today_str)
                    equity_curve[-1]["stagnation_warning"] = True

    return _compute_report_metrics(
        ticker=norm_ticker,
        index_symbol=index_symbol,
        start_date=start_date,
        end_date=end_date,
        initial_capital=initial_capital,
        cfg=cfg,
        trades=trades,
        equity_curve=equity_curve,
        skipped_entries=skipped_entries,
        bench_start=bench_start,
        bench_end=bench_end,
        has_open_position=pos.shares > 0,
        is_st=is_st,
        open_trade_fees=open_trade.total_fees if open_trade is not None else 0.0,
        stagnation_dates=stagnation_dates,
        stagnation_review_days=cfg.stagnation_review_days,
    )
