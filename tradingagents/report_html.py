"""Self-contained CSP-safe HTML renderer for TradeSignal and BacktestReport."""
from __future__ import annotations

from datetime import datetime
from html import escape
from importlib.resources import files
from typing import Any

from markdown_it import MarkdownIt

from tradingagents.quant.models import BacktestReport, TradeAction, TradeSignal
from tradingagents.reporting import (
    _coerce_signal,
    render_backtest_report_markdown,
    render_trade_signal_markdown,
)

_TONE = {
    TradeAction.BUY.value: "up",
    TradeAction.SELL.value: "down",
    TradeAction.HOLD.value: "level",
    TradeAction.NO_TRADE.value: "review",
}

_LOGO = files("tradingagents").joinpath("assets/trader-logo.svg").read_text(encoding="utf-8").strip()
_COMPANY = "https://github.com/wangd237/Trader"
_ORG = "https://github.com/wangd237"
_PROJECT = f"{_ORG}/Trader"

_CSS = """
:root {
  --paper: #fbfbfa; --ink: #1c2126; --muted: #5d6670; --rule: #e2e5e8; --wash: #f2f4f5;
  --accent: #087a59; --up: #087a59; --down: #b4372f; --level: #5d6670; --edge: #d3d8dc;
  --serif: Charter, "Bitstream Charter", "Sitka Text", Cambria, Georgia, serif;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  color-scheme: light dark;
}
@media (prefers-color-scheme: dark) {
  :root {
    --paper: #131a1f; --ink: #e4e8eb; --muted: #9aa6af; --rule: #263239; --wash: #1a242a;
    --accent: #14c290; --up: #14c290; --down: #ef6f63; --level: #9aa6af; --edge: #3d4c55;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 16px/1.6 var(--sans); }
.page { max-width: 56rem; margin: 0 auto; padding: 2.5rem 1.5rem 4.5rem; }
.masthead { padding-bottom: 1.5rem; border-bottom: 1px solid var(--rule); }
.masthead .logo { display: block; width: fit-content; margin: 0 0 1.5rem; }
.masthead .logo svg { display: block; height: 1.5rem; width: auto; }
.masthead h1 { margin: 0; font: 600 2.2rem/1.15 var(--sans); display: flex; flex-wrap: wrap; gap: 0.3em 0.6em; align-items: baseline; }
.badge.up { color: var(--up); } .badge.down { color: var(--down); } .badge.level { color: var(--level); } .badge.review { color: var(--muted); }
.meta { margin: 0.5rem 0 0; color: var(--muted); font-size: 0.9rem; }
main h2 { margin: 2.4rem 0 0.75rem; padding-top: 1rem; border-top: 2px solid var(--ink); font-size: 1.25rem; }
main h3 { margin: 1.4rem 0 0.5rem; font-size: 1.05rem; color: var(--accent); }
.table { overflow-x: auto; margin: 0 0 1.25rem; }
table { border-collapse: collapse; width: 100%; font-size: 0.88rem; font-variant-numeric: tabular-nums; }
th, td { padding: 0.45rem 0.7rem; text-align: left; border-bottom: 1px solid var(--rule); }
th { font-weight: 600; border-bottom-color: var(--muted); }
code { font: 0.85em/1.4 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: var(--wash); padding: 0.1em 0.3em; border-radius: 3px; }
.credit { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--rule); color: var(--muted); font-size: 0.82rem; }
.credit a { color: inherit; text-decoration: none; }
"""


def _markdown_renderer() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")
    md.add_render_rule("table_open", lambda *a: '<div class="table"><table>\n')
    md.add_render_rule("table_close", lambda *a: "</table></div>\n")
    return md


def _wrap_html(*, page_title: str, heading_html: str, subtitle: str, body_md: str) -> str:
    md = _markdown_renderer()
    rendered_body = md.render(body_md)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{escape(page_title)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="page" id="top">
<header class="masthead">
<a class="logo" href="{_COMPANY}" rel="noopener" aria-label="Trader">{_LOGO}</a>
<h1>{heading_html}</h1>
<p class="meta">{escape(subtitle)}</p>
</header>
<main>
{rendered_body}
</main>
<footer class="credit"><a href="{_PROJECT}" rel="noopener">Trader A-Share Quant Signal &amp; Risk Engine</a> · Generated {escape(datetime.now().strftime('%Y-%m-%d %H:%M'))}</footer>
</div>
</body>
</html>
"""


def render_report(
    ticker: str,
    final_state: dict[str, Any] | TradeSignal,
    settings: dict[str, Any] | None = None,
    parts=None,
) -> str:
    """Render structured TradeSignal into a self-contained CSP-safe HTML page."""
    signal = _coerce_signal(final_state)
    action = signal.action.value
    tone = _TONE.get(action, "review")
    heading = f'<span>{escape(ticker)}</span> <span class="badge {tone}">{escape(action)}</span>'
    subtitle = (
        f"Analysis Date: {signal.trade_date} | Stock Regime: {signal.stock_regime.value} | "
        f"Benchmark ({signal.index_symbol}): {signal.market_regime.value}"
    )
    md_text = render_trade_signal_markdown(signal, settings=settings)
    # Strip top markdown H1 since masthead renders the styled H1.
    body_lines = md_text.splitlines()[1:]
    return _wrap_html(
        page_title=f"{ticker} {signal.trade_date} {action}: Trader Signal",
        heading_html=heading,
        subtitle=subtitle,
        body_md="\n".join(body_lines),
    )


def render_backtest_html(report: BacktestReport) -> str:
    """Render a BacktestReport into a self-contained CSP-safe HTML page."""
    tone = "up" if report.total_return >= 0 else "down"
    heading = f'<span>{escape(report.ticker)} Backtest</span> <span class="badge {tone}">{report.total_return:+.2%}</span>'
    subtitle = (
        f"Window: {report.start_date} .. {report.end_date} ({report.trading_days} days) | "
        f"Benchmark: {report.index_symbol} | Trades: {report.total_trades}"
    )
    md_text = render_backtest_report_markdown(report)
    body_lines = md_text.splitlines()[1:]
    return _wrap_html(
        page_title=f"{report.ticker} Backtest ({report.start_date}..{report.end_date})",
        heading_html=heading,
        subtitle=subtitle,
        body_md="\n".join(body_lines),
    )
