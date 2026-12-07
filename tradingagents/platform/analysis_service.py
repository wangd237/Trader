"""Stock K-line/indicator analysis, manual Fail-Closed LLM screening, and ATR stop estimator."""
from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagents.dataflows.vendors.ashare import (
    load_announcements,
    load_dual_ohlcv,
    load_index_ohlcv,
    load_security_profile,
    resolve_index_for_ashare,
)
from tradingagents.default_config import build_default_config
from tradingagents.llm_clients import create_tier_client
from tradingagents.platform.announcement_store import AnnouncementStore
from tradingagents.platform.db import connect_db
from tradingagents.platform.ledger import validate_iso_date
from tradingagents.quant.ashare_rules import normalize_ashare_ticker, round_price
from tradingagents.quant.indicators import compute_indicators
from tradingagents.quant.models import (
    EventAssessment,
    EventRiskLevel,
    StrategyConfig,
)
from tradingagents.quant.risk_gate import apply_risk_gate
from tradingagents.quant.signal_engine import evaluate_quant_signal


def _default_llm_provider() -> tuple[Any, str]:
    cfg = build_default_config()
    llm = create_tier_client(cfg, "quick").get_llm()
    model = str(cfg.get("quick_think_llm") or "default")
    return llm, model


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return round(f, 4) if pd.notna(f) else None


class AnalysisService:
    """Provides K-line + indicators + 8-gate risk audit + announcements + ATR stop estimation."""

    def __init__(
        self,
        db_path: Path,
        *,
        cache_dir: Path | None = None,
        dual_ohlcv_loader: Callable[..., pd.DataFrame] | None = None,
        index_ohlcv_loader: Callable[..., pd.DataFrame] | None = None,
        announcements_fetcher: Callable[[str, str, str], list[dict[str, Any]]] | None = None,
        profile_loader: Callable[[str], dict[str, Any]] | None = None,
        llm_provider: Callable[[], tuple[Any, str]] | None = None,
    ):
        self.db_path = Path(db_path)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._dual_loader = dual_ohlcv_loader or load_dual_ohlcv
        self._index_loader = index_ohlcv_loader or load_index_ohlcv
        self._ann_fetcher = announcements_fetcher or load_announcements
        self._profile_loader = profile_loader or load_security_profile
        self._llm_provider = llm_provider or _default_llm_provider
        self._ann_store = AnnouncementStore(self.db_path)

    def get_stock_analysis(
        self,
        ticker: str,
        *,
        trade_date: str | None = None,
        lookback_bars: int = 120,
        capital: float | None = None,
        config: StrategyConfig | None = None,
    ) -> dict[str, Any]:
        norm_ticker = normalize_ashare_ticker(ticker)
        day = validate_iso_date(trade_date or datetime.now().strftime("%Y-%m-%d"), "trade_date")
        cfg = config or StrategyConfig()
        if capital is not None and (not math.isfinite(capital) or capital <= 0):
            raise ValueError("capital must be a finite positive amount")
        analysis_capital = capital if capital is not None else cfg.default_capital

        warmup_start = (
            datetime.strptime(day, "%Y-%m-%d") - timedelta(days=max(260, lookback_bars * 2))
        ).strftime("%Y-%m-%d")
        index_symbol = resolve_index_for_ashare(norm_ticker)

        stock_df = self._dual_loader(norm_ticker, warmup_start, day, cache_dir=self.cache_dir)
        index_df = self._index_loader(index_symbol, warmup_start, day, cache_dir=self.cache_dir)
        ind_df = compute_indicators(stock_df, index_df)
        ind_df = ind_df[ind_df["Date"] <= pd.Timestamp(day)].reset_index(drop=True)
        if ind_df.empty:
            raise ValueError(f"No bars available for {norm_ticker} on or before {day}")
        bar_date = pd.Timestamp(ind_df.iloc[-1]["Date"]).strftime("%Y-%m-%d")

        is_st: bool | None = None
        company_name = ""
        industry = "UNKNOWN"
        try:
            prof = self._profile_loader(norm_ticker)
            if isinstance(prof, dict):
                if "is_st" in prof:
                    is_st = bool(prof["is_st"])
                company_name = str(prof.get("company_name") or "")
                industry = str(prof.get("industry") or "UNKNOWN")
        except Exception:
            is_st = None

        row_idx = len(ind_df) - 1
        draft = evaluate_quant_signal(
            ind_df,
            index_df,
            ticker=norm_ticker,
            index_symbol=index_symbol,
            trade_date=bar_date,
            row_idx=row_idx,
            config=cfg,
            is_st=bool(is_st),
        )

        # Evaluate deterministic announcements (best-effort cached display; live Fail-Closed on fetch error)
        event = self._ann_store.screen_ticker_events(
            ticker=norm_ticker,
            trade_date=bar_date,
            fetcher=self._ann_fetcher,
            use_llm=False,
            config=cfg,
        )
        signal = apply_risk_gate(
            draft,
            event,
            config=cfg,
            is_st=is_st,
            total_equity=analysis_capital,
            available_cash=analysis_capital,
        )

        tail = ind_df.tail(max(20, int(lookback_bars)))
        candles: list[dict[str, Any]] = []
        for _, r in tail.iterrows():
            raw_adj = r["AdjFactor"]
            if pd.isna(raw_adj) or not math.isfinite(float(raw_adj)) or float(raw_adj) <= 0:
                raise ValueError(f"Invalid AdjFactor for {norm_ticker}: {raw_adj!r}")
            adj = float(raw_adj)
            ma10 = _safe_float(r["MA10"] / adj) if "MA10" in r and pd.notna(r["MA10"]) else None
            ma20 = _safe_float(r["MA20"] / adj) if "MA20" in r and pd.notna(r["MA20"]) else None
            ma60 = _safe_float(r["MA60"] / adj) if "MA60" in r and pd.notna(r["MA60"]) else None
            candles.append(
                {
                    "time": pd.Timestamp(r["Date"]).strftime("%Y-%m-%d"),
                    "open": round(float(r["Open"]), 2),
                    "high": round(float(r["High"]), 2),
                    "low": round(float(r["Low"]), 2),
                    "close": round(float(r["Close"]), 2),
                    "volume": round(float(r["Volume"]), 2),
                    "ma10": round(ma10, 2) if ma10 is not None else None,
                    "ma20": round(ma20, 2) if ma20 is not None else None,
                    "ma60": round(ma60, 2) if ma60 is not None else None,
                }
            )

        cached_anns = self._ann_store.list_cached_announcements(
            norm_ticker, limit=30, as_of_date=bar_date
        )
        latest_db_signal = None
        with closing(connect_db(self.db_path)) as conn:
            row = conn.execute(
                "SELECT id, trade_date, engine_kind, action, score, event_risk_level "
                "FROM signals WHERE ticker = ? AND trade_date <= ? "
                "ORDER BY trade_date DESC, id DESC LIMIT 1",
                (norm_ticker, bar_date),
            ).fetchone()
            if row is not None:
                latest_db_signal = dict(row)

        return {
            "ticker": norm_ticker,
            "company_name": company_name,
            "industry": industry,
            "trade_date": day,
            "bar_date": bar_date,
            "capital_assumption": analysis_capital,
            "max_position_pct": cfg.max_position_pct,
            "one_lot_reference_cost": round(100 * draft.entry_ref, 2),
            "candles": candles,
            "latest_signal": signal.model_dump(mode="json"),
            "latest_db_signal": latest_db_signal,
            "risk_checks": [c.model_dump(mode="json") for c in signal.risk_checks],
            "announcements": [
                {
                    "id": a.id,
                    "announcement_id": a.announcement_id,
                    "published_at": a.published_at,
                    "title": a.title,
                    "url": a.url,
                    "rule_risk_level": a.rule_risk_level,
                    "rule_keywords": a.rule_keywords,
                }
                for a in cached_anns
            ],
        }

    def trigger_manual_llm_event(
        self,
        ticker: str,
        *,
        trade_date: str | None = None,
        config: StrategyConfig | None = None,
    ) -> EventAssessment:
        norm_ticker = normalize_ashare_ticker(ticker)
        day = validate_iso_date(trade_date or datetime.now().strftime("%Y-%m-%d"), "trade_date")
        cfg = config or StrategyConfig()
        try:
            llm, model = self._llm_provider()
        except Exception as exc:
            return EventAssessment(
                ticker=norm_ticker,
                trade_date=day,
                event_risk_level=EventRiskLevel.UNAVAILABLE,
                catalyst_score=0,
                summary="LLM client initialization failed (fail-closed)",
                used_llm=False,
                fail_closed_reason=f"LLM init failed: {type(exc).__name__}: {exc}",
            )
        return self._ann_store.screen_ticker_events(
            ticker=norm_ticker,
            trade_date=day,
            fetcher=self._ann_fetcher,
            use_llm=True,
            llm=llm,
            llm_model=model,
            config=cfg,
        )

    def estimate_stops(
        self,
        *,
        ticker: str,
        trade_date: str,
        entry_price: float,
        config: StrategyConfig | None = None,
    ) -> dict[str, Any]:
        norm_ticker = normalize_ashare_ticker(ticker)
        day = validate_iso_date(trade_date, "trade_date")
        if not math.isfinite(entry_price) or entry_price <= 0:
            raise ValueError("entry_price must be a finite positive number")
        cfg = config or StrategyConfig()

        start = (datetime.strptime(day, "%Y-%m-%d") - timedelta(days=90)).strftime("%Y-%m-%d")
        stock_df = self._dual_loader(norm_ticker, start, day, cache_dir=self.cache_dir)
        dummy_index = stock_df[["Date", "Open", "High", "Low", "Close", "Volume", "Amount"]].copy()
        ind_df = compute_indicators(stock_df, dummy_index)
        ind_df = ind_df[ind_df["Date"] <= pd.Timestamp(day)].reset_index(drop=True)
        if ind_df.empty or pd.isna(ind_df.iloc[-1]["ATR14"]):
            raise RuntimeError(f"Insufficient OHLCV bars to estimate ATR14 for {norm_ticker} on {day}")

        last = ind_df.iloc[-1]
        adj = float(last["AdjFactor"])
        atr14_raw = float(last["ATR14"]) / adj
        stop_dist = min(cfg.atr_stop_mult * atr14_raw, entry_price * cfg.max_stop_pct)
        stop_loss = round_price(max(0.01, entry_price - stop_dist))
        actual_dist = max(0.01, entry_price - stop_loss)
        tp1 = round_price(entry_price + cfg.tp1_r_mult * actual_dist)
        tp2 = round_price(entry_price + cfg.tp2_r_mult * actual_dist)
        return {
            "ticker": norm_ticker,
            "trade_date": day,
            "entry_price": round_price(entry_price),
            "atr14_raw": round(atr14_raw, 4),
            "stop_loss": stop_loss,
            "tp1": tp1,
            "tp2": tp2,
        }
