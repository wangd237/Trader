"""Execute single-date A-share quant signal analysis from CLI."""
from __future__ import annotations

import sys
from pathlib import Path

import typer

from cli.display import console, display_complete_report
from cli.selections import get_user_selections, unattended_gaps
from cli.stats_handler import StatsCallbackHandler
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.default_config import build_default_config
from tradingagents.graph.trading_graph import TradingAgentsGraph


def _run_directory(config: dict, ticker: str, trade_date: str) -> Path:
    return Path(config["results_dir"]) / safe_ticker_component(ticker) / trade_date


def _build_run_config(selections: dict, checkpoint: bool | None) -> dict:
    config = build_default_config()
    config["use_llm"] = bool(selections.get("use_llm", False))
    config["llm_provider"] = selections["llm_provider"].lower()
    config["backend_url"] = selections.get("backend_url")
    config["quick_think_llm"] = selections["quick_think_llm"]
    config["deep_think_llm"] = selections["deep_think_llm"]
    config["output_language"] = selections.get("output_language", "English")
    if checkpoint is not None:
        config["checkpoint_enabled"] = checkpoint
    return config


def run_analysis(checkpoint: bool | None = None, portfolio=None, flags: dict | None = None) -> None:
    flags = flags or {}
    if not (sys.stdin and sys.stdin.isatty()):
        gaps = unattended_gaps(flags)
        if gaps:
            console.print("[red]No terminal to answer the setup questions. Set:[/red]")
            for gap in gaps:
                console.print(f"  {gap}")
            raise typer.Exit(code=1)

    selections = get_user_selections(flags)
    config = _build_run_config(selections, checkpoint)
    use_llm = bool(selections["use_llm"])
    callbacks = [StatsCallbackHandler()] if use_llm else None

    graph = TradingAgentsGraph(use_llm=use_llm, config=config, callbacks=callbacks)
    try:
        final_state, signal = graph.propagate(
            selections["ticker"],
            selections["analysis_date"],
            portfolio=portfolio,
            capital=selections["capital"],
        )
    except Exception as exc:
        console.print(f"[red]Analysis failed: {exc}[/red]")
        raise typer.Exit(code=1) from None

    console.print(f"\n[bold cyan]Analysis Complete: {signal.ticker} -> {signal.action.value}[/bold cyan]\n")
    _offer_reports(
        final_state,
        graph,
        selections["ticker"],
        save=flags.get("save"),
        show=flags.get("show"),
        html=flags.get("html"),
    )


def _offer_reports(final_state, graph, ticker: str, save=None, show=None, html=None) -> None:
    asked = save is None
    if asked:
        save = typer.prompt("Save report?", default="Y").strip().upper() in ("Y", "YES", "")
    if save:
        save_path = graph.default_report_path(ticker)
        if asked:
            save_path = Path(
                typer.prompt("Save path (press Enter for default)", default=str(save_path)).strip()
            )
        use_html = True if html is None else bool(html)
        try:
            report_file = graph.save_reports(final_state, ticker, save_path, html=use_html)
            console.print(f"[green]✓ Report saved to:[/green] {save_path.resolve()} ({report_file.name})")
        except Exception as exc:
            console.print(f"[red]Error saving report: {exc}[/red]")

    if show is None:
        show = typer.prompt("Display signal summary on screen?", default="Y").strip().upper() in ("Y", "YES", "")
    if show:
        display_complete_report(final_state)
