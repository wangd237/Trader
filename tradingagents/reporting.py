"""Structured TradeSignal and BacktestReport Markdown/JSON report writers."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from tradingagents.quant.models import BacktestReport, TradeSignal


def _coerce_signal(final_state_or_signal: dict[str, Any] | TradeSignal) -> TradeSignal:
    if isinstance(final_state_or_signal, TradeSignal):
        return final_state_or_signal
    raw = final_state_or_signal.get("trade_signal")
    if isinstance(raw, TradeSignal):
        return raw
    if isinstance(raw, dict):
        return TradeSignal.model_validate(raw)
    raise ValueError("final_state does not contain a valid trade_signal")


def _fmt_num(val: float | None, fmt: str = ".2f") -> str:
    return "N/A" if val is None else format(val, fmt)


def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val:+.2%}"


def render_trade_signal_markdown(
    signal: TradeSignal, settings: dict[str, Any] | None = None
) -> str:
    """Render a TradeSignal into a complete auditable Markdown trade instruction sheet."""
    lines: list[str] = [
        f"# Trading Signal Sheet: {signal.ticker}",
        "",
        f"- **Analysis Date**: {signal.trade_date}",
        f"- **Action**: **{signal.action.value}** (Setup: `{signal.setup_type}`)",
        f"- **Regime**: Stock `{signal.stock_regime.value}` | Benchmark `{signal.index_symbol}` `{signal.market_regime.value}`",
        f"- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    if settings:
        mode = (
            f"LLM enabled ({settings.get('quick_think_provider') or settings.get('llm_provider', '?')} "
            f"{settings.get('quick_think_llm', '?')})"
            if settings.get("use_llm")
            else "Pure Quant (use_llm=False)"
        )
        lines.append(f"- **Trader {settings.get('version', '?')}**: {mode}")
    lines.append("")

    # Execution & Position Sizing
    lines.extend(
        [
            "## I. Execution Plan & Position Sizing",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Action | **{signal.action.value}** |",
            f"| Entry Reference | {_fmt_num(signal.entry_ref)} |",
            f"| Entry Upper Limit | {_fmt_num(signal.entry_upper)} |",
            f"| Stop Loss | {_fmt_num(signal.stop_loss)} |",
            f"| Target 1 (2R) | {_fmt_num(signal.tp1)} |",
            f"| Target 2 (3.5R) | {_fmt_num(signal.tp2)} |",
            f"| R:R Ratio | {_fmt_num(signal.rr_ratio)} |",
            f"| Suggested Shares | {signal.suggested_shares:,} |",
            f"| Suggested Notional | {_fmt_num(signal.suggested_notional, ',.2f')} RMB |",
            f"| Position Weight | {signal.position_pct:.2%} |",
            f"| Risk Budget | {_fmt_num(signal.risk_amount, ',.2f')} RMB |",
            "",
        ]
    )

    # Quantitative Factors
    draft = signal.quant_draft
    if draft is not None:
        lines.extend(
            [
                "## II. Quantitative Factors",
                "",
                "| Indicator | Value |",
                "|---|---|",
                f"| Raw Close | {_fmt_num(draft.raw_close)} |",
                f"| AdjFactor (hfq/raw) | {_fmt_num(draft.adj_factor, '.4f')} |",
                f"| MA10 / MA20 / MA60 (hfq) | {_fmt_num(draft.ma10_hfq)} / {_fmt_num(draft.ma20_hfq)} / {_fmt_num(draft.ma60_hfq)} |",
                f"| EMA10 / EMA20 (hfq) | {_fmt_num(draft.ema10_hfq)} / {_fmt_num(draft.ema20_hfq)} |",
                f"| ATR14 (raw) | {_fmt_num(draft.atr14_raw)} |",
                f"| ADX14 / RSI14 | {_fmt_num(draft.adx14)} / {_fmt_num(draft.rsi14)} |",
                f"| MA20 Bias | {_fmt_pct(draft.bias_ma20)} |",
                f"| 20d Volume Ratio | {_fmt_num(draft.volume_ratio_20)} |",
                f"| 20d Avg Turnover | {_fmt_num(draft.avg_turnover_20d, ',.0f')} RMB |",
                f"| RS20 / RS60 | {_fmt_pct(draft.rs20)} / {_fmt_pct(draft.rs60)} |",
                f"| 20d Vol Percentile | {_fmt_num(draft.volatility_pct_20)} |",
                f"| Composite Score | {draft.score:.2f} / 100 |",
                "",
            ]
        )

    # Risk Gate Audit
    lines.extend(
        [
            "## III. Deterministic Risk Audit",
            "",
            "| Rule | Passed | Severity | Detail |",
            "|---|---|---|---|",
        ]
    )
    for chk in signal.risk_checks:
        status = "PASS" if chk.passed else "FAIL"
        lines.append(f"| `{chk.rule}` | {status} | `{chk.severity}` | {chk.detail} |")
    lines.append("")

    # Event Assessment
    ev = signal.event_assessment
    lines.extend(
        [
            "## IV. Disclosures & Event Risk",
            "",
            f"- **Event Risk Level**: `{ev.event_risk_level.value}` (Catalyst Score: `{ev.catalyst_score:+d}`, LLM Used: `{ev.used_llm}`)",
            f"- **Disclosures Checked**: {ev.announcements_checked}",
            f"- **VETO Keywords Hit**: {', '.join(ev.veto_keywords_hit) or 'None'}",
            f"- **HIGH Keywords Hit**: {', '.join(ev.high_keywords_hit) or 'None'}",
            f"- **Summary**: {ev.summary or 'N/A'}",
        ]
    )
    if ev.fail_closed_reason:
        lines.append(f"- **Fail-Closed Reason**: `{ev.fail_closed_reason}`")
    if ev.announcement_titles:
        lines.append("")
        lines.append("### Recent Disclosures")
        for title in ev.announcement_titles[:15]:
            lines.append(f"- {title}")
    lines.append("")

    if signal.blocking_reasons or signal.warnings:
        lines.extend(["## V. Blocking Reasons & Warnings", ""])
        for reason in signal.blocking_reasons:
            lines.append(f"- **BLOCKED**: {reason}")
        for warn in signal.warnings:
            lines.append(f"- **WARNING**: {warn}")
        lines.append("")

    return "\n".join(lines)


def render_backtest_report_markdown(report: BacktestReport) -> str:
    """Render a BacktestReport into a Markdown performance and trade log report."""
    lines: list[str] = [
        f"# Backtest Report: {report.ticker}",
        "",
        f"- **Benchmark**: `{report.index_symbol}`",
        f"- **Window**: {report.start_date} .. {report.end_date} ({report.trading_days} trading days)",
        f"- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## I. Performance & Risk Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Initial Capital | {report.initial_capital:,.2f} RMB |",
        f"| Final Equity | {report.final_equity:,.2f} RMB |",
        f"| Total Return | {_fmt_pct(report.total_return)} |",
        f"| Annualized Return (242d) | {_fmt_pct(report.annualized_return)} |",
        f"| Benchmark Return | {_fmt_pct(report.benchmark_return)} |",
        f"| Excess Return | {_fmt_pct(report.excess_return)} |",
        f"| Max Drawdown | {report.max_drawdown:.2%} |",
        f"| Sharpe Ratio | {_fmt_num(report.sharpe_ratio)} |",
        f"| Total Trades | {report.total_trades} (W: {report.winning_trades} / L: {report.losing_trades}) |",
        f"| Win Rate | {'N/A' if report.win_rate is None else f'{report.win_rate:.2%}'} |",
        f"| Avg Win / Avg Loss | {_fmt_num(report.avg_win, ',.2f')} / {_fmt_num(report.avg_loss, ',.2f')} |",
        f"| Payoff Ratio | {_fmt_num(report.payoff_ratio)} |",
        f"| Profit Factor | {_fmt_num(report.profit_factor)} |",
        f"| Expectancy (per trade) | {_fmt_num(report.expectancy, ',.2f')} RMB |",
        f"| Total Fees | {report.total_fees:,.2f} RMB |",
        "",
    ]

    if report.warnings:
        lines.extend(["## II. Risk & Statistical Warnings", ""])
        for w in report.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(["## III. Trade Log", ""])
    if not report.trades:
        lines.append("_No closed trades executed in this backtest window._")
    else:
        lines.extend(
            [
                "| Signal | Entry | Exit | Shares | Entry Px | Exit Px | Net PnL | Return | R | Days | Reason |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for t in report.trades:
            lines.append(
                f"| {t.signal_date} | {t.entry_date} | {t.exit_date} | {t.shares_entered} | "
                f"{t.entry_price:.2f} | {t.exit_price:.2f} | {t.net_pnl:+,.2f} | "
                f"{t.return_pct:+.2%} | {_fmt_num(t.r_multiple)} | {t.holding_days} | `{t.exit_reason}` |"
            )
    lines.append("")

    if report.skipped_entries:
        lines.extend(["## IV. Skipped Entry Signals", ""])
        for sk in report.skipped_entries:
            lines.append(f"- {sk.get('date', '?')}: `{sk.get('reason', '?')}`")
        lines.append("")

    return "\n".join(lines)


def write_report_tree(
    final_state: dict[str, Any],
    ticker: str,
    save_path: str | Path,
    settings: dict[str, Any] | None = None,
    html: bool = True,
) -> Path:
    """Write ``complete_report.md``, ``trade_signal.json``, and optional ``complete_report.html``."""
    out_dir = Path(save_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    signal = _coerce_signal(final_state)

    (out_dir / "trade_signal.json").write_text(
        signal.model_dump_json(indent=2), encoding="utf-8"
    )
    md_path = out_dir / "complete_report.md"
    md_path.write_text(
        render_trade_signal_markdown(signal, settings=settings), encoding="utf-8"
    )

    if html:
        from tradingagents.report_html import render_report

        (out_dir / "complete_report.html").write_text(
            render_report(ticker, final_state, settings=settings), encoding="utf-8"
        )
    return md_path


def write_backtest_report(
    report: BacktestReport, save_path: str | Path, *, html: bool = True
) -> Path:
    """Write ``backtest_report.md``, ``backtest_report.json``, and optional ``backtest_report.html``."""
    out_dir = Path(save_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "backtest_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    md_path = out_dir / "backtest_report.md"
    md_path.write_text(render_backtest_report_markdown(report), encoding="utf-8")

    if html:
        from tradingagents.report_html import render_backtest_html

        (out_dir / "backtest_report.html").write_text(
            render_backtest_html(report), encoding="utf-8"
        )
    return md_path
