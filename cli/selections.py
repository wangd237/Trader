"""Interactive and unattended CLI selection helpers for A-share quant analysis."""
from __future__ import annotations

import datetime
import os

import typer
from rich.align import Align
from rich.panel import Panel

from cli import updates
from cli.display import console
from cli.prefs import load_last_run, sanitize, save_last_run
from cli.prompts import (
    ask_glm_region,
    ask_minimax_region,
    ask_output_language,
    ask_qwen_region,
    confirm_ollama_endpoint,
    ensure_api_key,
    ensure_signed_in,
    get_ticker,
    parse_analysis_date,
    prompt_openai_compatible_url,
    resolve_backend_url,
    select_llm_provider,
    select_shallow_thinking_agent,
)
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients.openai_client import check_endpoint
from tradingagents.quant.ashare_rules import classify_board


def parse_ashare_ticker(value: str) -> str:
    """Validate and normalize an A-share ticker such as 600519.SH."""
    cleaned = value.strip().upper()
    classify_board(cleaned)
    return cleaned


def unattended_gaps(flags: dict) -> list[str]:
    """List required CLI flags missing when running without an interactive terminal."""
    gaps = [f"--{name}" for name in ("ticker", "date") if flags.get(name) is None]
    if flags.get("use_llm") and not DEFAULT_CONFIG.get("unified_llm"):
        if not os.environ.get("TRADINGAGENTS_LLM_PROVIDER"):
            gaps.append("TRADINGAGENTS_LLM_PROVIDER")
        if not os.environ.get("TRADINGAGENTS_QUICK_THINK_LLM"):
            gaps.append("TRADINGAGENTS_QUICK_THINK_LLM")
    return gaps


def _from_flag(parse, value, *args):
    try:
        return parse(value, *args)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None


def check_quick_provider(
    provider: str, backend_url: str | None = None, *, config: dict | None = None
) -> None:
    cfg = DEFAULT_CONFIG if config is None else config
    if cfg.get("unified_llm"):
        return
    quick_provider = (cfg.get("quick_think_provider") or provider).lower()
    url = cfg.get("quick_think_backend_url") or (
        backend_url if quick_provider == provider.lower() else None
    )
    try:
        check_endpoint(quick_provider, url)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None
    ensure_signed_in(quick_provider)
    ensure_api_key(quick_provider)


_check_quick_provider = check_quick_provider


def get_analysis_date() -> str:
    while True:
        date_str = typer.prompt("", default=datetime.datetime.now().strftime("%Y-%m-%d"))
        try:
            return parse_analysis_date(date_str)
        except ValueError as exc:
            console.print(f"[red]Error: {exc}[/red]")


def _prompt_selections(prefs: dict, flags: dict) -> dict:
    welcome_box = Panel(
        "[bold green]Trader: A-Share Quantitative Signal & Risk CLI[/bold green]\n\n"
        "Pipeline: MarketData → (QuantSignal ∥ EventCatalyst) → RiskGate\n"
        "[dim]Pure Quant default (--no-llm); optional single-call LLM event screening (--llm)[/dim]",
        border_style="green",
        padding=(1, 2),
        title="Welcome to Trader",
    )
    console.print(Align.center(welcome_box))
    console.print()

    if os.environ.get("TRADER_ENABLE_UPSTREAM_NOTICES") == "1" and updates.enabled():
        updates.show(console)
        updates.start_background_refresh()

    if flags.get("ticker") is not None:
        selected_ticker = _from_flag(parse_ashare_ticker, flags["ticker"])
        console.print(f"[green]✓ Ticker from --ticker:[/green] {selected_ticker}")
    else:
        raw_ticker = get_ticker()
        selected_ticker = _from_flag(parse_ashare_ticker, raw_ticker)

    if flags.get("date") is not None:
        analysis_date = _from_flag(parse_analysis_date, flags["date"])
        console.print(f"[green]✓ Analysis date from --date:[/green] {analysis_date}")
    else:
        analysis_date = get_analysis_date()

    use_llm = bool(flags.get("use_llm", DEFAULT_CONFIG.get("use_llm", False)))
    raw_capital = flags.get("capital")
    capital = float(raw_capital) if raw_capital is not None else None

    prefs = sanitize(prefs)
    output_language = DEFAULT_CONFIG.get("output_language", "English")
    if use_llm and not (os.environ.get("TRADINGAGENTS_OUTPUT_LANGUAGE") or DEFAULT_CONFIG.get("unified_llm")):
        output_language = ask_output_language(prefs.get("output_language"))

    selected_llm_provider = str(DEFAULT_CONFIG.get("llm_provider", "openai")).lower()
    backend_url = DEFAULT_CONFIG.get("backend_url")
    selected_quick_llm = str(DEFAULT_CONFIG.get("quick_think_llm", "gpt-6-luna"))

    if use_llm:
        provider_from_env = bool(os.environ.get("TRADINGAGENTS_LLM_PROVIDER")) or bool(DEFAULT_CONFIG.get("unified_llm"))
        if provider_from_env:
            backend_url = resolve_backend_url(selected_llm_provider, env_url=backend_url)
        else:
            selected_llm_provider, backend_url = select_llm_provider(prefs.get("llm_provider"))
            if selected_llm_provider == "qwen":
                selected_llm_provider, backend_url = ask_qwen_region()
            elif selected_llm_provider == "minimax":
                selected_llm_provider, backend_url = ask_minimax_region()
            elif selected_llm_provider == "glm":
                selected_llm_provider, backend_url = ask_glm_region()
            backend_url = resolve_backend_url(
                selected_llm_provider, backend_url, env_url=DEFAULT_CONFIG.get("backend_url")
            )
            if selected_llm_provider == "openai_compatible" and not backend_url:
                remembered_url = prefs.get("backend_url") if prefs.get("llm_provider") == selected_llm_provider else None
                backend_url = prompt_openai_compatible_url(remembered_url)
            if selected_llm_provider == "ollama":
                confirm_ollama_endpoint(backend_url)

        _check_quick_provider(selected_llm_provider, backend_url)

        if not (DEFAULT_CONFIG.get("unified_llm") or os.environ.get("TRADINGAGENTS_QUICK_THINK_LLM")):
            remembered = prefs if prefs.get("llm_provider") == selected_llm_provider else {}
            selected_quick_llm = select_shallow_thinking_agent(
                selected_llm_provider, remembered.get("quick_think_llm")
            )

    return {
        "ticker": selected_ticker,
        "analysis_date": analysis_date,
        "use_llm": use_llm,
        "capital": capital,
        "llm_provider": selected_llm_provider,
        "backend_url": backend_url,
        "quick_think_llm": selected_quick_llm,
        "deep_think_llm": selected_quick_llm,
        "output_language": output_language,
    }


def get_user_selections(flags: dict | None = None) -> dict:
    """Resolve CLI selections from flags, env, and interactive prompts."""
    selections = _prompt_selections(load_last_run(), flags or {})
    save_last_run(selections)
    return selections
