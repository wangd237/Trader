"""Persist and sanitize CLI preferences across runs."""
from __future__ import annotations

import json
import os
from pathlib import Path

from cli.prompts import LISTED_LIVE, _llm_provider_table
from tradingagents.dataflows.files import replace_file
from tradingagents.llm_clients.model_catalog import get_model_options

_PREFS_PATH = Path(os.path.expanduser("~")) / ".tradingagents" / "cli_prefs.json"

REMEMBERED = (
    "output_language",
    "use_llm",
    "llm_provider",
    "quick_think_llm",
    "deep_think_llm",
    "backend_url",
)


def load_last_run() -> dict:
    """Load saved CLI preferences; return empty dict if missing or malformed."""
    try:
        data = json.loads(_PREFS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_last_run(selections: dict) -> None:
    """Persist safe subset of CLI preferences using atomic file replacement."""
    kept = {
        k: v
        for k, v in selections.items()
        if k in REMEMBERED and v is not None and v != "" and v != []
    }
    try:
        _PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        replace_file(
            _PREFS_PATH,
            lambda temp: Path(temp).write_text(json.dumps(kept, indent=2), encoding="utf-8"),
        )
    except OSError:
        return


def sanitize(prefs: dict, asset_type: str = "stock") -> dict:
    """Keep only still-valid preference fields across CLI versions."""
    _ = asset_type
    kept: dict = {}
    if isinstance(prefs.get("output_language"), str):
        kept["output_language"] = prefs["output_language"]
    if isinstance(prefs.get("use_llm"), bool):
        kept["use_llm"] = prefs["use_llm"]

    provider = prefs.get("llm_provider")
    base = (provider or "").split("-cn")[0]
    if base and base in {key for _, key, _ in _llm_provider_table()}:
        kept["llm_provider"] = provider
        if isinstance(prefs.get("backend_url"), str) and prefs["backend_url"]:
            kept["backend_url"] = prefs["backend_url"]
        for field, mode in (("quick_think_llm", "quick"), ("deep_think_llm", "deep")):
            try:
                offered = {model for _, model in get_model_options(base, mode)}
            except KeyError:
                continue
            listed_live = base in LISTED_LIVE and isinstance(prefs.get(field), str)
            if prefs.get(field) in offered or listed_live:
                kept[field] = prefs[field]
    return kept
