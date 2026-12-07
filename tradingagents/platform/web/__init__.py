"""FastAPI web backend for the local Trader personal trading platform."""
from __future__ import annotations

from tradingagents.platform.web.app import create_app

__all__ = ["create_app"]
