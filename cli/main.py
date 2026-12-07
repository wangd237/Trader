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
from tradingagents.dataflows.vendors.ashare import load_announcements, load_security_profile
from tradingagents.default_config import build_default_config
from tradingagents.llm_clients import create_tier_client
from tradingagents.llm_clients.openai_client import SIGNED_IN_PROVIDERS
from tradingagents.platform.account_service import AccountService
from tradingagents.platform.db import backup_db, migrate_db, restore_db
from tradingagents.platform.paths import ConfigurationError, resolve_platform_paths
from tradingagents.platform.scanner import EODScanner, ScanAlreadyRunningError
from tradingagents.platform.watchlist_service import WatchlistService
from tradingagents.portfolio import load_portfolio
from tradingagents.quant.ashare_rules import normalize_ashare_ticker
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
    try:
        norm_ticker = normalize_ashare_ticker(ticker)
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


account_app = typer.Typer(name="account", help="Manage the real trading account ledger and positions.")
app.add_typer(account_app, name="account")


def _open_account_service(data_dir: str | None) -> AccountService:
    paths = resolve_platform_paths(explicit_dir=data_dir)
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)
    return AccountService(paths.db_path)


@account_app.command("init")
def account_init(
    cash: str = typer.Option(..., "--cash", help="Initial cash deposit in CNY"),
    name: str = typer.Option("默认实盘账户", "--name", help="Account display name"),
    date: str | None = typer.Option(None, "--date", help="Initial deposit date YYYY-MM-DD"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Initialize the single real trading account with initial capital."""
    try:
        svc = _open_account_service(data_dir)
        summary = svc.init_account(initial_cash=cash, name=name, trade_date=date)
    except (ConfigurationError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(
        f"[green]✓ Account initialized:[/green] {escape(summary.name)} | cash={summary.cash:,.2f} CNY",
        soft_wrap=True,
    )


@account_app.command("status")
def account_status(
    as_of: str | None = typer.Option(None, "--as-of", help="As-of date YYYY-MM-DD for T+1 sellable shares"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Show account cash, realized PnL, and active positions with T+1 available shares."""
    try:
        svc = _open_account_service(data_dir)
        summary = svc.get_account_summary()
        positions = svc.list_positions(as_of_date=as_of)
    except (ConfigurationError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(
        f"[bold]{escape(summary.name)}[/bold] | cash={summary.cash:,.2f} | "
        f"cost={summary.total_cost:,.2f} | realized_pnl={summary.realized_pnl_cum:,.2f} | "
        f"positions={summary.positions_count}",
        soft_wrap=True,
    )
    for pos in positions:
        console.print(
            f"  {pos.ticker}: shares={pos.shares} (avail={pos.available_shares}) | "
            f"avg_cost={pos.avg_cost} | stop={pos.current_stop_loss} | tp1={pos.tp1} | tp2={pos.tp2}",
            soft_wrap=True,
        )


@account_app.command("cashflow")
def account_cashflow(
    flow_type: str = typer.Option(..., "--type", help="DEPOSIT | WITHDRAW | ADJUSTMENT"),
    amount: str = typer.Option(..., "--amount", help="Amount in CNY"),
    date: str = typer.Option(..., "--date", help="Trade date YYYY-MM-DD"),
    note: str = typer.Option("", "--note", help="Optional note"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Record a deposit, withdrawal, or cash adjustment."""
    try:
        svc = _open_account_service(data_dir)
        cf = svc.record_cash_flow(flow_type=flow_type, amount=amount, trade_date=date, note=note)
    except (ConfigurationError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(
        f"[green]✓ Cash flow #{cf.id} recorded:[/green] {cf.flow_type} {cf.amount} on {cf.trade_date}",
        soft_wrap=True,
    )


@account_app.command("exec")
def account_exec(
    ticker: str = typer.Option(..., "--ticker", help="A-share ticker, e.g. 600519.SH"),
    direction: str = typer.Option(..., "--direction", help="BUY | SELL"),
    shares: int = typer.Option(..., "--shares", help="Executed share quantity"),
    price: str = typer.Option(..., "--price", help="Executed fill price in CNY"),
    date: str = typer.Option(..., "--date", help="Trade date YYYY-MM-DD"),
    time: str | None = typer.Option(None, "--time", help="Execution timestamp ISO string"),
    commission: str | None = typer.Option(None, "--commission", help="Commission in CNY"),
    stamp_duty: str | None = typer.Option(None, "--stamp-duty", help="Stamp duty in CNY"),
    transfer_fee: str | None = typer.Option(None, "--transfer-fee", help="Transfer fee in CNY"),
    other_fee: str | None = typer.Option(None, "--other-fee", help="Other fee in CNY"),
    stop_loss: str | None = typer.Option(None, "--stop-loss", help="Initial stop loss price"),
    tp1: str | None = typer.Option(None, "--tp1", help="Initial TP1 target price"),
    tp2: str | None = typer.Option(None, "--tp2", help="Initial TP2 target price"),
    plan_id: int | None = typer.Option(None, "--plan-id", help="Linked trade plan ID"),
    note: str = typer.Option("", "--note", help="Execution note"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Record a manual execution fill and replay the ledger."""
    try:
        svc = _open_account_service(data_dir)
        rec = svc.record_execution(
            ticker=ticker,
            direction=direction,
            shares=shares,
            price=price,
            trade_date=date,
            executed_at=time,
            commission=commission,
            stamp_duty=stamp_duty,
            transfer_fee=transfer_fee,
            other_fee=other_fee,
            plan_id=plan_id,
            init_stop_loss=stop_loss,
            init_tp1=tp1,
            init_tp2=tp2,
            note=note,
        )
    except (ConfigurationError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(
        f"[green]✓ Execution #{rec.id} recorded:[/green] {rec.direction} {rec.shares} {rec.ticker} @ {rec.price}",
        soft_wrap=True,
    )


@account_app.command("corp-action")
def account_corp_action(
    ticker: str = typer.Option(..., "--ticker", help="A-share ticker"),
    action_type: str = typer.Option(
        ..., "--type", help="CASH_DIVIDEND | BONUS_SHARES | SHARE_SPLIT | MANUAL_ADJUST"
    ),
    date: str = typer.Option(..., "--date", help="Ex-date YYYY-MM-DD"),
    cash_amount: str = typer.Option("0.00", "--cash-amount", help="Cash amount in CNY"),
    share_delta: int = typer.Option(0, "--share-delta", help="Share quantity change"),
    note: str = typer.Option("", "--note", help="Corporate action note"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Record a corporate action (dividend, bonus shares, split, or adjustment)."""
    try:
        svc = _open_account_service(data_dir)
        ca = svc.record_corporate_action(
            ticker=ticker,
            ex_date=date,
            action_type=action_type,
            cash_amount=cash_amount,
            share_delta=share_delta,
            note=note,
        )
    except (ConfigurationError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(
        f"[green]✓ Corporate action #{ca.id} recorded:[/green] {ca.action_type} {ca.ticker}",
        soft_wrap=True,
    )


@account_app.command("void")
def account_void(
    kind: str = typer.Option(..., "--kind", help="execution | cashflow | corp-action"),
    record_id: int = typer.Option(..., "--id", help="Record ID to void"),
    reason: str = typer.Option("", "--reason", help="Void reason"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Void an erroneous ledger record and verify replay invariants."""
    norm_kind = kind.strip().lower()
    try:
        svc = _open_account_service(data_dir)
        if norm_kind == "execution":
            svc.void_execution(record_id, reason=reason)
        elif norm_kind == "cashflow":
            svc.void_cash_flow(record_id, reason=reason)
        elif norm_kind in ("corp-action", "corp_action", "corporate-action"):
            svc.void_corporate_action(record_id, reason=reason)
        else:
            raise ValueError(f"Unsupported void kind: {kind!r}")
    except (ConfigurationError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(f"[green]✓ Voided {norm_kind} #{record_id}[/green]", soft_wrap=True)


watchlist_app = typer.Typer(name="watchlist", help="Manage the A-share watchlist pool.")
app.add_typer(watchlist_app, name="watchlist")


def _open_watchlist_service(data_dir: str | None) -> WatchlistService:
    paths = resolve_platform_paths(explicit_dir=data_dir)
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)
    return WatchlistService(paths.db_path, profile_loader=load_security_profile)


@watchlist_app.command("add")
def watchlist_add(
    ticker: Annotated[str, typer.Argument(help="A-share ticker, e.g. 600519.SH")],
    name: str = typer.Option("", "--name", help="Display name"),
    group: str = typer.Option("默认分组", "--group", help="Watchlist group"),
    industry: str | None = typer.Option(None, "--industry", help="Industry label"),
    notes: str = typer.Option("", "--notes", help="Notes"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Add or reactivate a symbol in the watchlist."""
    try:
        svc = _open_watchlist_service(data_dir)
        item = svc.add_item(
            ticker, name=name, group_name=group, industry=industry, notes=notes,
            fetch_profile=True,
        )
    except (ConfigurationError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(
        f"[green]✓ Added {item.ticker}[/green] ({escape(item.name or '-')}, {escape(item.group_name)}, {escape(item.industry)})",
        soft_wrap=True,
    )


@watchlist_app.command("remove")
def watchlist_remove(
    ticker: Annotated[str, typer.Argument(help="A-share ticker to remove")],
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Deactivate a symbol in the watchlist."""
    try:
        svc = _open_watchlist_service(data_dir)
        svc.remove_item(ticker)
    except (ConfigurationError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(f"[green]✓ Removed {escape(normalize_ashare_ticker(ticker))}[/green]", soft_wrap=True)


@watchlist_app.command("list")
def watchlist_list(
    group: str | None = typer.Option(None, "--group", help="Filter by group"),
    all_items: bool = typer.Option(False, "--all", help="Include inactive items"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """List watchlist symbols."""
    try:
        svc = _open_watchlist_service(data_dir)
        items = svc.list_items(group_name=group, active_only=not all_items)
    except (ConfigurationError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    if not items:
        console.print("[yellow]Watchlist is empty.[/yellow]")
        return
    for item in items:
        state = "ACTIVE" if item.is_active else "INACTIVE"
        console.print(
            f"  {item.ticker} | {escape(item.name or '-')} | {item.board} | "
            f"{escape(item.group_name)} | {escape(item.industry)} | {state}",
            soft_wrap=True,
        )


@app.command("scan")
def platform_scan(
    date: str | None = typer.Option(None, "--date", help="EOD scan date YYYY-MM-DD (default: today)"),
    use_llm: bool = typer.Option(
        False,
        "--llm/--no-llm",
        help="Enable single-call LLM announcement screening for held/qualifying symbols",
    ),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Run EOD batch scan across active watchlist and held positions."""
    scan_date = date or datetime.now().strftime("%Y-%m-%d")
    try:
        paths = resolve_platform_paths(explicit_dir=data_dir)
        migrate_db(paths.db_path, backups_dir=paths.backups_dir)
        llm_instance = None
        llm_model = "default"
        if use_llm:
            cfg = build_default_config()
            provider = str(cfg.get("llm_provider") or "openai").lower()
            check_quick_provider(provider, cfg.get("backend_url"), config=cfg)
            llm_instance = create_tier_client(cfg, "quick").get_llm()
            llm_model = str(cfg.get("quick_think_llm") or "default")
        scanner = EODScanner(
            paths.db_path,
            cache_dir=paths.market_cache_dir,
            llm=llm_instance,
            llm_model=llm_model,
        )
        run = scanner.run_scan(trade_date=scan_date, trigger_source="CLI", use_llm=use_llm)
    except (ConfigurationError, ScanAlreadyRunningError, ValueError, KeyError, sqlite3.Error, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(
        f"[green]✓ Scan #{run.id} {run.status}[/green] | date={run.trade_date} | "
        f"symbols={run.succeeded_symbols}/{run.total_symbols} | "
        f"active_plans={run.summary.get('active_plans', 0)} | "
        f"blocked={run.summary.get('budget_blocked_plans', 0)}",
        soft_wrap=True,
    )


@app.command("web")
def platform_web(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (default: 127.0.0.1)"),
    port: int = typer.Option(8000, "--port", help="Bind port (default: 8000)"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Override TRADER_DATA_DIR"),
):
    """Start the local Trader Web workbench (FastAPI + built React SPA)."""
    try:
        paths = resolve_platform_paths(explicit_dir=data_dir)
    except ConfigurationError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1) from None

    try:
        import uvicorn

        from tradingagents.platform.web.app import create_app
    except ImportError as exc:
        console.print(
            f"[red]Web dependencies missing ({escape(str(exc))}). Install with `pip install \"trader[platform]\"`.[/red]",
            soft_wrap=True,
        )
        raise typer.Exit(code=1) from None

    console.print(
        f"[green]Starting Trader Web workbench at http://{host}:{port}[/green] (data_dir={paths.root})",
        soft_wrap=True,
    )
    uvicorn.run(create_app(data_dir=paths.root), host=host, port=port)


if __name__ == "__main__":
    app()
