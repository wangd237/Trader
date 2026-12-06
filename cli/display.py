"""Rich console rendering for TradeSignal instruction sheets and BacktestReport."""
from __future__ import annotations

from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tradingagents.quant.models import BacktestReport, TradeAction, TradeSignal

console = Console()

_ACTION_STYLE = {
    TradeAction.BUY: "bold green",
    TradeAction.HOLD: "bold cyan",
    TradeAction.SELL: "bold red",
    TradeAction.NO_TRADE: "bold yellow",
}


def _fmt_opt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    return "N/A" if val is None else f"{format(val, fmt)}{suffix}"


def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val:+.2%}"


def display_trade_signal(signal: TradeSignal) -> None:
    """Render a structured TradeSignal instruction sheet to the Rich console."""
    style = _ACTION_STYLE.get(signal.action, "bold white")
    summary = (
        f"[{style}]{signal.action.value}[/{style}]  "
        f"| Ticker: [bold]{signal.ticker}[/bold]  "
        f"| Date: {signal.trade_date}  "
        f"| Setup: [bold]{signal.setup_type}[/bold]\n"
        f"Regime: Stock={signal.stock_regime.value} | "
        f"Index({signal.index_symbol})={signal.market_regime.value} | "
        f"Event={signal.event_assessment.event_risk_level.value} (score {signal.event_assessment.catalyst_score:+d})"
    )
    console.print(Panel(summary, title="Trade Signal Summary", border_style="cyan", padding=(0, 2)))

    plan_table = Table(title="Execution Plan & Sizing", box=box.ROUNDED, show_header=True)
    plan_table.add_column("Field", style="bold")
    plan_table.add_column("Value", justify="right")
    plan_table.add_row("Entry Reference", _fmt_opt(signal.entry_ref))
    plan_table.add_row("Entry Upper Limit", _fmt_opt(signal.entry_upper))
    plan_table.add_row("Stop Loss", _fmt_opt(signal.stop_loss))
    plan_table.add_row("Target 1 (2R)", _fmt_opt(signal.tp1))
    plan_table.add_row("Target 2 (3.5R)", _fmt_opt(signal.tp2))
    plan_table.add_row("R:R Ratio", _fmt_opt(signal.rr_ratio))
    plan_table.add_row("Suggested Shares", f"{signal.suggested_shares:,}")
    plan_table.add_row("Suggested Notional", _fmt_opt(signal.suggested_notional, ",.2f", " RMB"))
    plan_table.add_row("Position Weight", f"{signal.position_pct:.2%}")
    plan_table.add_row("Risk Amount", _fmt_opt(signal.risk_amount, ",.2f", " RMB"))
    console.print(plan_table)

    if signal.quant_draft is not None:
        d = signal.quant_draft
        ind_table = Table(title="Quantitative Factors", box=box.ROUNDED, show_header=True)
        ind_table.add_column("Indicator", style="bold")
        ind_table.add_column("Value", justify="right")
        ind_table.add_row("Raw Close / AdjFactor", f"{d.raw_close:.2f} / {d.adj_factor:.4f}")
        ind_table.add_row("MA10 / MA20 / MA60 (hfq)", f"{_fmt_opt(d.ma10_hfq)} / {_fmt_opt(d.ma20_hfq)} / {_fmt_opt(d.ma60_hfq)}")
        ind_table.add_row("ATR14 (raw) / ADX14 / RSI14", f"{_fmt_opt(d.atr14_raw)} / {_fmt_opt(d.adx14)} / {_fmt_opt(d.rsi14)}")
        ind_table.add_row("MA20 Bias / Vol Ratio 20", f"{_fmt_pct(d.bias_ma20)} / {_fmt_opt(d.volume_ratio_20)}")
        ind_table.add_row("20d Avg Turnover", _fmt_opt(d.avg_turnover_20d, ",.0f", " RMB"))
        ind_table.add_row("RS20 / RS60", f"{_fmt_pct(d.rs20)} / {_fmt_pct(d.rs60)}")
        ind_table.add_row("Composite Score", f"{d.score:.2f} / 100")
        console.print(ind_table)

    risk_table = Table(title="Deterministic Risk Audit", box=box.ROUNDED, show_header=True)
    risk_table.add_column("Rule", style="bold")
    risk_table.add_column("Status", justify="center")
    risk_table.add_column("Severity", justify="center")
    risk_table.add_column("Detail")
    for chk in signal.risk_checks:
        status = "[green]PASS[/green]" if chk.passed else "[red]FAIL[/red]"
        risk_table.add_row(chk.rule, status, chk.severity, chk.detail)
    console.print(risk_table)

    if signal.blocking_reasons:
        console.print(
            Panel(
                "\n".join(f"- {r}" for r in signal.blocking_reasons),
                title="Blocking Reasons",
                border_style="red",
            )
        )
    if signal.warnings:
        console.print(
            Panel(
                "\n".join(f"- {w}" for w in signal.warnings),
                title="Warnings",
                border_style="yellow",
            )
        )


def display_backtest_report(report: BacktestReport) -> None:
    """Render a BacktestReport summary, warnings, and closed trade log."""
    metrics = Table(
        title=f"Backtest Report: {report.ticker} ({report.start_date} .. {report.end_date})",
        box=box.ROUNDED,
        show_header=True,
    )
    metrics.add_column("Metric", style="bold")
    metrics.add_column("Value", justify="right")
    metrics.add_row("Benchmark Index", report.index_symbol)
    metrics.add_row("Trading Days", str(report.trading_days))
    metrics.add_row("Initial Capital", f"{report.initial_capital:,.2f} RMB")
    metrics.add_row("Final Equity", f"{report.final_equity:,.2f} RMB")
    metrics.add_row("Total Return", _fmt_pct(report.total_return))
    metrics.add_row("Annualized Return (242d)", _fmt_pct(report.annualized_return))
    metrics.add_row("Benchmark Return", _fmt_pct(report.benchmark_return))
    metrics.add_row("Excess Return", _fmt_pct(report.excess_return))
    metrics.add_row("Max Drawdown", f"{report.max_drawdown:.2%}")
    metrics.add_row("Sharpe Ratio", _fmt_opt(report.sharpe_ratio))
    metrics.add_row("Trades (Win / Loss)", f"{report.total_trades} ({report.winning_trades} / {report.losing_trades})")
    metrics.add_row("Win Rate", "N/A" if report.win_rate is None else f"{report.win_rate:.2%}")
    metrics.add_row("Payoff Ratio", _fmt_opt(report.payoff_ratio))
    metrics.add_row("Profit Factor", _fmt_opt(report.profit_factor))
    metrics.add_row("Expectancy", _fmt_opt(report.expectancy, ",.2f", " RMB"))
    metrics.add_row("Total Fees", f"{report.total_fees:,.2f} RMB")
    console.print(metrics)

    if report.warnings:
        console.print(
            Panel(
                "\n".join(f"- {w}" for w in report.warnings),
                title="Backtest Warnings",
                border_style="yellow",
            )
        )

    if report.trades:
        t_table = Table(title="Closed Trades", box=box.ROUNDED, show_header=True)
        for col in ("Entry", "Exit", "Shares", "Entry Px", "Exit Px", "Net PnL", "Return", "Days", "Reason"):
            t_table.add_column(col)
        for t in report.trades[-20:]:
            t_table.add_row(
                t.entry_date,
                t.exit_date,
                str(t.shares_entered),
                f"{t.entry_price:.2f}",
                f"{t.exit_price:.2f}",
                f"{t.net_pnl:+,.2f}",
                f"{t.return_pct:+.2%}",
                str(t.holding_days),
                t.exit_reason,
            )
        console.print(t_table)


def display_complete_report(final_state: dict[str, Any]) -> None:
    """Display the TradeSignal stored in a finished graph state."""
    raw = final_state.get("trade_signal")
    signal = raw if isinstance(raw, TradeSignal) else TradeSignal.model_validate(raw)
    display_trade_signal(signal)
