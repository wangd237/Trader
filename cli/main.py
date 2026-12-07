"""Typer CLI entry point for Trader A-share quantitative signal and backtest."""
from __future__ import annotations

import sqlite3
import sys
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from cli.display import console, display_backtest_report
from cli.run import run_analysis
from cli.selections import check_quick_provider
from tradingagents.backtest import run_backtest
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.dataflows.vendors.ashare import load_announcements
from tradingagents.default_config import build_default_config
from tradingagents.llm_clients import create_tier_client
from tradingagents.llm_clients.openai_client import SIGNED_IN_PROVIDERS
from tradingagents.platform.db import backup_db, restore_db
from tradingagents.platform.paths import ConfigurationError, resolve_platform_paths
from tradingagents.portfolio import load_portfolio
from tradingagents.quant.ashare_rules import classify_board
from tradingagents.quant.models import StrategyConfig
from tradingagents.reporting import write_backtest_report

if sys.platform == "win32":  # pragma: no cover - platform dependent
    from prompt_toolkit.output.win32 import NoConsoleScreenBufferError

    _NO_CONSOLE_ERRORS: tuple[type[BaseException], ...] = (NoConsoleScreenBufferError,)
else:
    _NO_CONSOLE_ERRORS = ()

app = typer.Typer(
    name="Trader",
    help="Trader CLI: A-share quantitative trading signals, risk gate, and backtesting",
    add_completion=True,
)


@app.callback(invoke_without_command=True)
def analyze(
    ctx: typer.Context,
    ticker: str | None = typer.Option(None, "--ticker", help="A-share ticker, e.g. 600519.SH or 300750.SZ"),
    date: str | None = typer.Option(None, "--date", help="EOD analysis date YYYY-MM-DD"),
    use_llm: bool = typer.Option(
        False,
        "--llm/--no-llm",
        help="Enable single-call LLM announcement screening (default: --no-llm pure quant)",
    ),
    portfolio: str | None = typer.Option(
        None,
        "--portfolio",
        help="JSON file with current holdings and cash",
    ),
    capital: float | None = typer.Option(
        None,
        "--capital",
        help="Account equity capital in RMB (default: 100000, or derived from --portfolio when omitted)",
    ),
    checkpoint: bool | None = typer.Option(
        None,
        "--checkpoint/--no-checkpoint",
        help="Enable/disable LangGraph checkpoint resume",
    ),
    clear_checkpoints: bool = typer.Option(
        False,
        "--clear-checkpoints",
        help="Delete all saved checkpoints before running",
    ),
    save: bool | None = typer.Option(None, "--save/--no-save", help="Save TradeSignal reports under results_dir"),
    show: bool | None = typer.Option(None, "--show/--no-show", help="Display TradeSignal summary on screen"),
    html: bool | None = typer.Option(None, "--html/--no-html", help="Also generate complete_report.html"),
):
    """Run single-date A-share quantitative signal & risk analysis."""
    if ctx.invoked_subcommand is not None:
        return
    if clear_checkpoints:
        from tradingagents.graph.checkpointer import clear_all_checkpoints

        n = clear_all_checkpoints(build_default_config()["data_cache_dir"])
        console.print(f"[yellow]Cleared {n} checkpoint(s).[/yellow]")

    portfolio_context = None
    if portfolio:
        try:
            portfolio_context = load_portfolio(portfolio)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None

    flags = {
        "ticker": ticker,
        "date": date,
        "use_llm": use_llm,
        "capital": capital,
        "save": save,
        "show": show,
        "html": html,
    }
    try:
        run_analysis(checkpoint=checkpoint, portfolio=portfolio_context, flags=flags)
    except _NO_CONSOLE_ERRORS:
        typer.echo(
            "Error: no Windows console available. Pass --ticker/--date/--no-llm/--no-save/--show "
            "or run from a real console window.",
            err=True,
        )
        raise typer.Exit(code=1) from None


@app.command()
def backtest(
    ticker: str = typer.Argument(..., help="A-share ticker, e.g. 600519.SH"),
    start: str = typer.Option(..., "--start", help="First backtest date YYYY-MM-DD"),
    end: str = typer.Option(..., "--end", help="Last backtest date YYYY-MM-DD"),
    capital: float = typer.Option(100_000.0, "--capital", help="Initial capital in RMB"),
    use_llm: bool = typer.Option(
        False,
        "--llm/--no-llm",
        help="Enable single-call LLM announcement screening (default: --no-llm)",
    ),
    save: bool = typer.Option(False, "--save/--no-save", help="Save Markdown/JSON/HTML backtest report"),
    html: bool = typer.Option(True, "--html/--no-html", help="Include HTML backtest report when saving"),
):
    """Run daily bar-level A-share backtest with T+1, price limits, and realistic fees."""
    norm_ticker = ticker.strip().upper()
    try:
        classify_board(norm_ticker)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    cfg = build_default_config()
    strategy_cfg = StrategyConfig.model_validate(cfg.get("strategy") or {})
    llm_instance = None
    fetcher = None
    if use_llm:
        provider = str(cfg.get("llm_provider") or "openai").lower()
        check_quick_provider(provider, cfg.get("backend_url"), config=cfg)
        llm_instance = create_tier_client(cfg, "quick").get_llm()
        fetcher = load_announcements

    try:
        report = run_backtest(
            norm_ticker,
            start,
            end,
            initial_capital=capital,
            config=strategy_cfg,
            use_llm=use_llm,
            llm=llm_instance,
            announcements_fetcher=fetcher,
            cache_dir=cfg.get("data_cache_dir"),
        )
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    display_backtest_report(report)
    if save:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(cfg["results_dir"]) / "backtest" / f"{safe_ticker_component(norm_ticker)}_{stamp}"
        md_path = write_backtest_report(report, out_dir, html=html)
        console.print(f"\n[green]✓ Backtest report saved to:[/green] {out_dir.resolve()} ({md_path.name})")


Plan = StrEnum("Plan", {name: name for name in SIGNED_IN_PROVIDERS})


@app.command()
def login(plan: Annotated[Plan, typer.Argument(help="The plan to sign in with")]):
    """Sign in to chatgpt provider via ChatGPT Plus/Pro subscription."""
    from tradingagents.llm_clients import chatgpt_auth

    try:
        email = chatgpt_auth.sign_in(
            say=lambda line: console.print(line, soft_wrap=True, markup=False, highlight=False)
        )
    except chatgpt_auth.ChatGPTAuthError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from None
    console.print(f"[green]Signed in to ChatGPT as {escape(email)}.[/green]")


@app.command()
def logout(plan: Annotated[Plan, typer.Argument(help="The plan to sign out of")]):
    """Sign out of ChatGPT account."""
    from tradingagents.llm_clients import chatgpt_auth

    outcome = chatgpt_auth.sign_out()
    if outcome == "revoked":
        console.print("Signed out of ChatGPT.")
    elif outcome == "forgotten":
        console.print(
            "[yellow]Signed out here, but OpenAI could not be reached to revoke the sign-in.[/yellow]"
        )
    else:
        console.print("Not signed in to ChatGPT.")


db_app = typer.Typer(name="db", help="Manage platform SQLite backups and offline restore.")
app.add_typer(db_app, name="db")


@db_app.command("backup")
def db_backup(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
    tag: str | None = typer.Option(None, "--tag", help="Optional backup tag"),
):
    """Create an online SQLite backup and verify integrity."""
    try:
        paths = resolve_platform_paths(explicit_dir=data_dir)
        backup_path = backup_db(paths.db_path, paths.backups_dir, tag=tag)
    except (ConfigurationError, FileNotFoundError, ValueError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(f"[green]✓ Backup created and verified:[/green] {backup_path}", soft_wrap=True)


@db_app.command("restore")
def db_restore(
    backup_file: Annotated[Path, typer.Argument(help="Backup .db file to restore from")],
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Offline restore from a verified backup file (never run while Web server is active)."""
    try:
        paths = resolve_platform_paths(explicit_dir=data_dir)
        restored = restore_db(backup_file, paths.db_path)
    except (ConfigurationError, FileNotFoundError, ValueError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(f"[green]✓ Database restored and verified:[/green] {restored}", soft_wrap=True)


if __name__ == "__main__":
    app()
