"""EOD batch scanner: single-flight lock, tiered announcement screening, and short-tx budget allocation."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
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
from tradingagents.platform.account_service import (
    AccountService,
    _load_ledger_rows,
    _load_watchlist_industries,
    _require_account,
    parse_account_configs,
)
from tradingagents.platform.announcement_store import AnnouncementStore
from tradingagents.platform.db import connect_db, transaction
from tradingagents.platform.ledger import (
    compute_available_shares,
    quantize_2dp,
    replay_ledger,
    validate_iso_date,
)
from tradingagents.platform.plan_service import (
    allocate_buy_candidate,
    build_live_budget_state,
    next_trading_day,
)
from tradingagents.quant.indicators import compute_indicators
from tradingagents.quant.models import (
    EventAssessment,
    EventRiskLevel,
    PositionEvaluation,
    PositionState,
    QuantSignalDraft,
    StrategyConfig,
    TradeAction,
    TradeSignal,
)
from tradingagents.quant.risk_gate import (
    _evaluate_hard_gates,
    apply_risk_gate,
    evaluate_position_exit,
    scale_position_levels_for_adj_factor,
)
from tradingagents.quant.signal_engine import evaluate_quant_signal

logger = logging.getLogger(__name__)

_LOCKS_GUARD = threading.Lock()
_DB_SCAN_LOCKS: dict[Path, threading.Lock] = {}


class ScanAlreadyRunningError(RuntimeError):
    """Raised when an EOD scan is already in progress for the target database."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _get_scan_lock(db_path: Path) -> threading.Lock:
    key = db_path.resolve()
    with _LOCKS_GUARD:
        lock = _DB_SCAN_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _DB_SCAN_LOCKS[key] = lock
        return lock


def cleanup_stale_scans(db_path: Path) -> int:
    """Mark leftover RUNNING scan_runs from an interrupted process as FAILED."""
    now_iso = _utc_now_iso()
    with closing(connect_db(db_path)) as conn, transaction(conn):
        cur = conn.execute(
            """
            UPDATE scan_runs
            SET status = 'FAILED',
                error_message = COALESCE(error_message, 'Recovered stale RUNNING scan on startup'),
                finished_at = ?
            WHERE status = 'RUNNING'
            """,
            (now_iso,),
        )
        return cur.rowcount


@dataclass(frozen=True)
class ScanRunView:
    id: int
    trade_date: str
    trigger_source: str
    use_llm: bool
    status: str
    total_symbols: int
    succeeded_symbols: int
    failed_symbols: int
    summary: dict[str, Any]
    error_message: str | None
    started_at: str
    finished_at: str | None


@dataclass
class _SymbolScanWorkResult:
    ticker: str
    is_held: bool
    draft: QuantSignalDraft | None = None
    event: EventAssessment | None = None
    event_risk_label: str = "NOT_CHECKED_NO_SETUP"
    signal: TradeSignal | None = None
    position_eval: PositionEvaluation | None = None
    scaled_position: PositionState | None = None
    holding_days_computed: int = 0
    bar_dates: list[str] | None = None
    regime_scale: float = 1.0
    event_scale: float = 1.0
    error: str | None = None


def _row_to_scan_run(r: sqlite3.Row) -> ScanRunView:
    return ScanRunView(
        id=int(r["id"]),
        trade_date=str(r["trade_date"]),
        trigger_source=str(r["trigger_source"]),
        use_llm=bool(r["use_llm"]),
        status=str(r["status"]),
        total_symbols=int(r["total_symbols"]),
        succeeded_symbols=int(r["succeeded_symbols"]),
        failed_symbols=int(r["failed_symbols"]),
        summary=json.loads(r["summary_json"] or "{}"),
        error_message=r["error_message"],
        started_at=str(r["started_at"]),
        finished_at=r["finished_at"],
    )


def _retry_call(fn: Callable[[], Any], *, retries: int = 2, backoff_s: float = 0.05) -> Any:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(backoff_s * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _supersede_open_plans_for_ticker(
    conn: sqlite3.Connection,
    *,
    ticker: str,
    now_iso: str,
) -> list[int]:
    rows = conn.execute(
        """
        SELECT id FROM trade_plans
        WHERE account_id = 1 AND ticker = ? AND status IN ('ACTIVE', 'BUDGET_BLOCKED')
        """,
        (ticker,),
    ).fetchall()
    old_ids = [int(r["id"]) for r in rows]
    if old_ids:
        placeholders = ",".join("?" for _ in old_ids)
        conn.execute(
            f"UPDATE trade_plans SET status = 'SUPERSEDED', updated_at = ? WHERE id IN ({placeholders})",
            [now_iso, *old_ids],
        )
    return old_ids


def _link_superseded(conn: sqlite3.Connection, old_ids: list[int], new_plan_id: int) -> None:
    if not old_ids:
        return
    placeholders = ",".join("?" for _ in old_ids)
    conn.execute(
        f"UPDATE trade_plans SET superseded_by_id = ? WHERE id IN ({placeholders})",
        [new_plan_id, *old_ids],
    )


class EODScanner:
    """Orchestrates out-of-transaction IO/quant/tiered-events and short-transaction budget allocation."""

    def __init__(
        self,
        db_path: Path,
        *,
        cache_dir: Path | None = None,
        dual_ohlcv_loader: Callable[..., pd.DataFrame] | None = None,
        index_ohlcv_loader: Callable[..., pd.DataFrame] | None = None,
        announcements_fetcher: Callable[[str, str, str], list[dict[str, Any]]] | None = None,
        profile_loader: Callable[[str], dict[str, Any]] | None = None,
        quant_evaluator: Callable[..., QuantSignalDraft] | None = None,
        llm: Any = None,
        llm_model: str = "default",
        max_workers: int = 2,
    ):
        self.db_path = Path(db_path)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._dual_loader = dual_ohlcv_loader or load_dual_ohlcv
        self._index_loader = index_ohlcv_loader or load_index_ohlcv
        self._ann_fetcher = announcements_fetcher or load_announcements
        self._profile_loader = profile_loader or load_security_profile
        self._quant_eval = quant_evaluator or evaluate_quant_signal
        self._llm = llm
        self._llm_model = llm_model
        self._max_workers = max(1, min(int(max_workers), 4))
        self._ann_store = AnnouncementStore(self.db_path)
        self._account_service = AccountService(self.db_path)

    def list_scans(self, *, limit: int = 50) -> list[ScanRunView]:
        with closing(connect_db(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT * FROM scan_runs ORDER BY trade_date DESC, id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [_row_to_scan_run(r) for r in rows]

    def get_scan(self, scan_run_id: int) -> ScanRunView:
        with closing(connect_db(self.db_path)) as conn:
            row = conn.execute("SELECT * FROM scan_runs WHERE id = ?", (scan_run_id,)).fetchone()
            if row is None:
                raise KeyError(f"Scan run #{scan_run_id} not found")
            return _row_to_scan_run(row)

    def _compute_symbol_io(
        self,
        *,
        ticker: str,
        trade_date: str,
        warmup_start: str,
        strategy_cfg: StrategyConfig,
        held_pos_row: dict[str, Any] | None,
        held_available_shares: int,
        use_llm: bool,
        index_cache: dict[str, pd.DataFrame],
        index_lock: threading.Lock,
    ) -> _SymbolScanWorkResult:
        is_held = held_pos_row is not None
        try:
            index_symbol = resolve_index_for_ashare(ticker)
            stock_df = _retry_call(
                lambda: self._dual_loader(ticker, warmup_start, trade_date, cache_dir=self.cache_dir)
            )
            with index_lock:
                index_df = index_cache.get(index_symbol)
            if index_df is None:
                fetched_idx = _retry_call(
                    lambda: self._index_loader(index_symbol, warmup_start, trade_date, cache_dir=self.cache_dir)
                )
                with index_lock:
                    index_cache[index_symbol] = fetched_idx
                    index_df = fetched_idx

            ind_df = compute_indicators(stock_df, index_df)
            target_ts = pd.Timestamp(trade_date)
            ind_df = ind_df[ind_df["Date"] <= target_ts].reset_index(drop=True)
            if ind_df.empty:
                raise ValueError(f"No bars on or before {trade_date} for {ticker}")
            row_idx = len(ind_df) - 1

            is_st: bool | None = None
            try:
                prof = self._profile_loader(ticker)
                if isinstance(prof, dict) and "is_st" in prof:
                    is_st = bool(prof["is_st"])
            except Exception:
                is_st = None

            draft = self._quant_eval(
                ind_df,
                index_df,
                ticker=ticker,
                index_symbol=index_symbol,
                trade_date=trade_date,
                row_idx=row_idx,
                config=strategy_cfg,
                is_st=bool(is_st),
            )

            # Held position: scale risk anchors for adj_factor change BEFORE exit evaluation
            bar_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in ind_df["Date"]]
            if is_held and held_pos_row is not None:
                entry_ts = pd.Timestamp(str(held_pos_row["entry_date"]))
                bars_since = int((ind_df["Date"] > entry_ts).sum())
                holding_days = max(int(held_pos_row["holding_days"]), bars_since)
                pos_state = PositionState(
                    ticker=ticker,
                    shares=int(held_pos_row["shares"]),
                    available_shares=held_available_shares,
                    entry_date=str(held_pos_row["entry_date"]),
                    entry_price=float(Decimal(str(held_pos_row["avg_cost"]))),
                    current_stop_loss=(
                        float(Decimal(str(held_pos_row["current_stop_loss"])))
                        if held_pos_row["current_stop_loss"] is not None
                        else None
                    ),
                    tp1=float(Decimal(str(held_pos_row["tp1"]))) if held_pos_row["tp1"] is not None else None,
                    tp2=float(Decimal(str(held_pos_row["tp2"]))) if held_pos_row["tp2"] is not None else None,
                    highest_since_entry=(
                        float(Decimal(str(held_pos_row["highest_since_entry"])))
                        if held_pos_row["highest_since_entry"] is not None
                        else None
                    ),
                    last_adj_factor=(
                        float(Decimal(str(held_pos_row["last_adj_factor"])))
                        if held_pos_row["last_adj_factor"] is not None
                        else None
                    ),
                    holding_days=holding_days,
                    tp1_hit=bool(held_pos_row["tp1_hit"]),
                    pending_forced_exit=bool(held_pos_row["pending_forced_exit"]),
                    stagnation_warning=bool(held_pos_row["stagnation_warning"]),
                )
                if pos_state.last_adj_factor is not None:
                    pos_state = scale_position_levels_for_adj_factor(
                        pos_state,
                        prev_adj_factor=pos_state.last_adj_factor,
                        curr_adj_factor=draft.adj_factor,
                    )
                else:
                    pos_state = pos_state.model_copy(update={"last_adj_factor": draft.adj_factor})

                # Tiered Step B: Held positions always check announcements
                event = self._ann_store.screen_ticker_events(
                    ticker=ticker,
                    trade_date=trade_date,
                    fetcher=self._ann_fetcher,
                    use_llm=use_llm,
                    llm=self._llm,
                    llm_model=self._llm_model,
                    config=strategy_cfg,
                )
                pos_eval = evaluate_position_exit(
                    pos_state,
                    raw_close=draft.raw_close,
                    raw_high=draft.raw_high,
                    raw_low=draft.raw_low,
                    stock_regime=draft.stock_regime,
                    event_risk_level=event.event_risk_level,
                    atr14_raw=draft.atr14_raw,
                    config=strategy_cfg,
                    intraday_mode=False,
                )
                sig = apply_risk_gate(
                    draft,
                    event,
                    position=pos_state,
                    config=strategy_cfg,
                    is_st=is_st,
                )
                return _SymbolScanWorkResult(
                    ticker=ticker,
                    is_held=True,
                    draft=draft,
                    event=event,
                    event_risk_label=event.event_risk_level.value,
                    signal=sig,
                    position_eval=pos_eval,
                    scaled_position=pos_state,
                    holding_days_computed=holding_days,
                    bar_dates=bar_dates,
                )

            # Non-held watchlist symbol: Step A pure quant pre-check (gates 1-6 + setup, NO fake capital cap)
            neutral_event = EventAssessment(
                ticker=ticker,
                trade_date=trade_date,
                event_risk_level=EventRiskLevel.NONE,
                summary="Not checked (no quant setup)",
            )
            pre_checks, _, _, pre_warnings = _evaluate_hard_gates(
                draft, neutral_event, strategy_cfg, is_st=is_st, historical_mode=False
            )
            pre_blocking = [f"{c.rule}: {c.detail}" for c in pre_checks if not c.passed]
            if not draft.has_setup:
                pre_blocking.append("setup_check: No qualified Setup A/B long signal")
            if pre_blocking:
                pre_sig = TradeSignal(
                    ticker=draft.ticker,
                    trade_date=draft.trade_date,
                    action=TradeAction.NO_TRADE,
                    setup_type=draft.setup_type,
                    stock_regime=draft.stock_regime,
                    market_regime=draft.market_regime,
                    index_symbol=draft.index_symbol,
                    entry_ref=draft.entry_ref,
                    entry_upper=draft.entry_upper,
                    stop_loss=draft.stop_loss,
                    tp1=draft.tp1,
                    tp2=draft.tp2,
                    rr_ratio=draft.rr_ratio,
                    event_assessment=neutral_event,
                    risk_checks=pre_checks,
                    blocking_reasons=pre_blocking,
                    warnings=pre_warnings,
                    quant_draft=draft,
                )
                return _SymbolScanWorkResult(
                    ticker=ticker,
                    is_held=False,
                    draft=draft,
                    event=neutral_event,
                    event_risk_label="NOT_CHECKED_NO_SETUP",
                    signal=pre_sig,
                    bar_dates=bar_dates,
                )

            # Tiered Step B: Only qualifying BUY candidates fetch announcements / LLM
            event = self._ann_store.screen_ticker_events(
                ticker=ticker,
                trade_date=trade_date,
                fetcher=self._ann_fetcher,
                use_llm=use_llm,
                llm=self._llm,
                llm_model=self._llm_model,
                config=strategy_cfg,
            )
            final_checks, regime_scale, event_scale, final_warnings = _evaluate_hard_gates(
                draft, event, strategy_cfg, is_st=is_st, historical_mode=False
            )
            final_blocking = [f"{c.rule}: {c.detail}" for c in final_checks if not c.passed]
            final_action = TradeAction.BUY if not final_blocking else TradeAction.NO_TRADE
            final_sig = TradeSignal(
                ticker=draft.ticker,
                trade_date=draft.trade_date,
                action=final_action,
                setup_type=draft.setup_type,
                stock_regime=draft.stock_regime,
                market_regime=draft.market_regime,
                index_symbol=draft.index_symbol,
                entry_ref=draft.entry_ref,
                entry_upper=draft.entry_upper,
                stop_loss=draft.stop_loss,
                tp1=draft.tp1,
                tp2=draft.tp2,
                rr_ratio=draft.rr_ratio,
                event_assessment=event,
                risk_checks=final_checks,
                blocking_reasons=final_blocking,
                warnings=final_warnings,
                quant_draft=draft,
            )
            return _SymbolScanWorkResult(
                ticker=ticker,
                is_held=False,
                draft=draft,
                event=event,
                event_risk_label=event.event_risk_level.value,
                signal=final_sig,
                bar_dates=bar_dates,
                regime_scale=regime_scale,
                event_scale=event_scale,
            )
        except Exception as exc:
            logger.warning("Scan failed for %s on %s: %s", ticker, trade_date, exc)
            return _SymbolScanWorkResult(
                ticker=ticker,
                is_held=is_held,
                error=f"{type(exc).__name__}: {exc}",
            )

    def run_scan(
        self,
        *,
        trade_date: str,
        trigger_source: str = "CLI",
        use_llm: bool = False,
    ) -> ScanRunView:
        day = validate_iso_date(trade_date, "trade_date")
        src = trigger_source.strip().upper()
        if src not in ("CLI", "WEB"):
            raise ValueError(f"trigger_source must be CLI or WEB, got {trigger_source!r}")

        lock = _get_scan_lock(self.db_path)
        if not lock.acquire(blocking=False):
            raise ScanAlreadyRunningError("A scan is already running in this process")

        scan_run_id: int | None = None
        try:
            now_iso = _utc_now_iso()
            with closing(connect_db(self.db_path)) as conn, transaction(conn):
                acct = _require_account(conn)
                running = conn.execute(
                    "SELECT id FROM scan_runs WHERE status = 'RUNNING' LIMIT 1"
                ).fetchone()
                if running is not None:
                    raise ScanAlreadyRunningError(
                        f"Scan run #{running['id']} is currently RUNNING in database"
                    )

                strat_cfg, _ = parse_account_configs(acct["config_json"])
                wl_rows = conn.execute(
                    "SELECT ticker FROM watchlist_items WHERE is_active = 1"
                ).fetchall()
                pos_rows = conn.execute(
                    "SELECT * FROM positions WHERE account_id = 1"
                ).fetchall()
                _, executions, _ = _load_ledger_rows(conn)

                pos_by_ticker = {str(r["ticker"]): dict(r) for r in pos_rows}
                avail_by_ticker = {
                    ticker: compute_available_shares(int(r["shares"]), ticker, day, executions)
                    for ticker, r in pos_by_ticker.items()
                }
                universe = sorted({str(r["ticker"]) for r in wl_rows} | set(pos_by_ticker.keys()))

                cur = conn.execute(
                    """
                    INSERT INTO scan_runs (
                        trade_date, trigger_source, use_llm, status,
                        total_symbols, started_at
                    ) VALUES (?, ?, ?, 'RUNNING', ?, ?)
                    """,
                    (day, src, 1 if use_llm else 0, len(universe), now_iso),
                )
                scan_run_id = int(cur.lastrowid)

            # Out-of-transaction IO & quant computation (max_workers=2)
            warmup_start = (
                datetime.strptime(day, "%Y-%m-%d") - timedelta(days=max(240, strat_cfg.warmup_days * 2))
            ).strftime("%Y-%m-%d")
            index_cache: dict[str, pd.DataFrame] = {}
            index_lock = threading.Lock()
            results: list[_SymbolScanWorkResult] = []

            if universe:
                with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
                    futures = {
                        pool.submit(
                            self._compute_symbol_io,
                            ticker=sym,
                            trade_date=day,
                            warmup_start=warmup_start,
                            strategy_cfg=strat_cfg,
                            held_pos_row=pos_by_ticker.get(sym),
                            held_available_shares=avail_by_ticker.get(sym, 0),
                            use_llm=use_llm,
                            index_cache=index_cache,
                            index_lock=index_lock,
                        ): sym
                        for sym in universe
                    }
                    for fut in as_completed(futures):
                        results.append(fut.result())

            # Short BEGIN IMMEDIATE commit transaction: re-read latest positions/cash and allocate
            valid_for = next_trading_day(day)
            price_map: dict[str, Decimal] = {}
            for item in results:
                if item.draft is not None:
                    price_map[item.ticker] = quantize_2dp(item.draft.raw_close)

            succeeded = 0
            failed = 0
            errors_by_ticker: dict[str, str] = {}
            active_plans_count = 0
            blocked_plans_count = 0
            warnings_summary: list[str] = []

            finish_iso = _utc_now_iso()
            with closing(connect_db(self.db_path)) as conn, transaction(conn):
                # Expire outdated plans
                conn.execute(
                    """
                    UPDATE trade_plans SET status = 'EXPIRED', updated_at = ?
                    WHERE account_id = 1 AND status IN ('ACTIVE', 'BUDGET_BLOCKED')
                      AND valid_for_date < ?
                    """,
                    (finish_iso, day),
                )

                # Re-read freshest positions, cash, industries inside write lock
                fresh_pos_rows = {
                    str(r["ticker"]): dict(r)
                    for r in conn.execute("SELECT * FROM positions WHERE account_id = 1").fetchall()
                }
                industries = _load_watchlist_industries(conn)
                cash_flows, fresh_execs, corp_actions = _load_ledger_rows(conn)
                _ = replay_ledger(cash_flows, fresh_execs, corp_actions)

                # Supersede old open plans ONLY for tickers that succeeded in this scan
                succeeded_tickers = {
                    r.ticker for r in results if r.error is None and r.draft is not None and r.signal is not None
                }
                old_plans_by_ticker: dict[str, list[int]] = {}
                for sym in sorted(succeeded_tickers):
                    old_ids = _supersede_open_plans_for_ticker(conn, ticker=sym, now_iso=finish_iso)
                    if old_ids:
                        old_plans_by_ticker[sym] = old_ids

                budget, fresh_strat, fresh_risk = build_live_budget_state(
                    conn, price_map=price_map, as_of_date=day
                )

                buy_candidates: list[tuple[_SymbolScanWorkResult, int]] = []

                for res in sorted(results, key=lambda x: x.ticker):
                    if res.error is not None or res.draft is None or res.signal is None:
                        failed += 1
                        errors_by_ticker[res.ticker] = res.error or "Unknown scan error"
                        continue
                    succeeded += 1

                    # Re-check whether ticker is actually held right now inside write lock
                    currently_held = res.ticker in fresh_pos_rows
                    fresh_ev: PositionEvaluation | None = None
                    fresh_scaled: PositionState | None = None
                    fresh_holding_days = res.holding_days_computed
                    signal_action_value = res.signal.action.value

                    if currently_held:
                        fresh_row = fresh_pos_rows[res.ticker]
                        fresh_entry_date = str(fresh_row["entry_date"])
                        if res.bar_dates:
                            bars_since = sum(1 for d in res.bar_dates if d > fresh_entry_date)
                            fresh_holding_days = max(int(fresh_row["holding_days"]), bars_since)
                        else:
                            fresh_holding_days = int(fresh_row["holding_days"])
                        fresh_avail = compute_available_shares(
                            int(fresh_row["shares"]), res.ticker, day, fresh_execs
                        )
                        fresh_pos_state = PositionState(
                            ticker=res.ticker,
                            shares=int(fresh_row["shares"]),
                            available_shares=fresh_avail,
                            entry_date=fresh_entry_date,
                            entry_price=float(Decimal(str(fresh_row["avg_cost"]))),
                            current_stop_loss=(
                                float(Decimal(str(fresh_row["current_stop_loss"])))
                                if fresh_row["current_stop_loss"] is not None
                                else None
                            ),
                            tp1=float(Decimal(str(fresh_row["tp1"]))) if fresh_row["tp1"] is not None else None,
                            tp2=float(Decimal(str(fresh_row["tp2"]))) if fresh_row["tp2"] is not None else None,
                            highest_since_entry=(
                                float(Decimal(str(fresh_row["highest_since_entry"])))
                                if fresh_row["highest_since_entry"] is not None
                                else None
                            ),
                            last_adj_factor=(
                                float(Decimal(str(fresh_row["last_adj_factor"])))
                                if fresh_row["last_adj_factor"] is not None
                                else None
                            ),
                            holding_days=fresh_holding_days,
                            tp1_hit=bool(fresh_row["tp1_hit"]),
                            pending_forced_exit=bool(fresh_row["pending_forced_exit"]),
                            stagnation_warning=bool(fresh_row["stagnation_warning"]),
                        )
                        if fresh_pos_state.last_adj_factor is not None:
                            fresh_scaled = scale_position_levels_for_adj_factor(
                                fresh_pos_state,
                                prev_adj_factor=fresh_pos_state.last_adj_factor,
                                curr_adj_factor=res.draft.adj_factor,
                            )
                        else:
                            fresh_scaled = fresh_pos_state.model_copy(
                                update={"last_adj_factor": res.draft.adj_factor}
                            )
                        ev_level = (
                            res.event.event_risk_level
                            if res.event is not None
                            else EventRiskLevel.NONE
                        )
                        fresh_ev = evaluate_position_exit(
                            fresh_scaled,
                            raw_close=res.draft.raw_close,
                            raw_high=res.draft.raw_high,
                            raw_low=res.draft.raw_low,
                            stock_regime=res.draft.stock_regime,
                            event_risk_level=ev_level,
                            atr14_raw=res.draft.atr14_raw,
                            config=fresh_strat,
                            intraday_mode=False,
                        )
                        signal_action_value = fresh_ev.action.value

                    engine_kind = "POSITION" if currently_held else "ENTRY"
                    payload = {
                        "regime_scale": res.regime_scale,
                        "event_scale": res.event_scale,
                        "signal": res.signal.model_dump(mode="json"),
                    }
                    sig_cur = conn.execute(
                        """
                        INSERT INTO signals (
                            scan_run_id, ticker, trade_date, engine_kind, action,
                            setup_type, score, rr_ratio, entry_ref, entry_upper,
                            stop_loss, tp1, tp2, event_risk_level, payload_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            scan_run_id,
                            res.ticker,
                            day,
                            engine_kind,
                            signal_action_value,
                            res.draft.setup_type,
                            float(res.draft.score),
                            res.draft.rr_ratio,
                            str(quantize_2dp(res.draft.entry_ref)),
                            str(quantize_2dp(res.draft.entry_upper)),
                            str(quantize_2dp(res.draft.stop_loss)),
                            str(quantize_2dp(res.draft.tp1)),
                            str(quantize_2dp(res.draft.tp2)),
                            res.event_risk_label,
                            json.dumps(payload, ensure_ascii=False),
                            finish_iso,
                        ),
                    )
                    signal_id = int(sig_cur.lastrowid)

                    if currently_held and fresh_ev is not None and fresh_scaled is not None:
                        ev = fresh_ev
                        # Persist updated trailing stop / adj_factor / stagnation_warning
                        # NOTE: do NOT set tp1_hit=1 here on REDUCE plan generation; wait for execution!
                        new_stop = (
                            str(quantize_2dp(ev.new_stop_loss))
                            if ev.action == TradeAction.HOLD and ev.new_stop_loss is not None
                            else (
                                str(quantize_2dp(fresh_scaled.current_stop_loss))
                                if fresh_scaled.current_stop_loss is not None
                                else None
                            )
                        )
                        new_highest = (
                            str(quantize_2dp(ev.new_highest))
                            if ev.new_highest is not None
                            else None
                        )
                        new_tp1 = (
                            str(quantize_2dp(fresh_scaled.tp1))
                            if fresh_scaled.tp1 is not None
                            else None
                        )
                        new_tp2 = (
                            str(quantize_2dp(fresh_scaled.tp2))
                            if fresh_scaled.tp2 is not None
                            else None
                        )
                        conn.execute(
                            """
                            UPDATE positions
                            SET current_stop_loss = ?, tp1 = ?, tp2 = ?,
                                highest_since_entry = ?, last_adj_factor = ?,
                                holding_days = ?, stagnation_warning = ?, updated_at = ?
                            WHERE ticker = ?
                            """,
                            (
                                new_stop,
                                new_tp1,
                                new_tp2,
                                new_highest,
                                str(res.draft.adj_factor),
                                fresh_holding_days,
                                1 if ev.stagnation_warning else 0,
                                finish_iso,
                                res.ticker,
                            ),
                        )
                        if ev.action in (TradeAction.SELL, TradeAction.REDUCE):
                            direction = "SELL_ALL" if ev.action == TradeAction.SELL else "SELL_PARTIAL"
                            plan_cur = conn.execute(
                                """
                                INSERT INTO trade_plans (
                                    account_id, scan_run_id, signal_id, ticker, trade_date,
                                    valid_for_date, direction, status, stop_loss, tp1, tp2,
                                    suggested_shares, suggested_notional, reserved_cash,
                                    risk_amount, block_reason, created_at, updated_at
                                ) VALUES (1, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?, '0.00', '0.00', '', ?, ?)
                                """,
                                (
                                    scan_run_id,
                                    signal_id,
                                    res.ticker,
                                    day,
                                    valid_for,
                                    direction,
                                    new_stop,
                                    new_tp1,
                                    new_tp2,
                                    ev.sell_shares,
                                    str(quantize_2dp(Decimal(ev.sell_shares) * price_map[res.ticker])),
                                    finish_iso,
                                    finish_iso,
                                ),
                            )
                            new_pid = int(plan_cur.lastrowid)
                            _link_superseded(conn, old_plans_by_ticker.get(res.ticker, []), new_pid)
                            active_plans_count += 1
                    elif not currently_held and res.signal.action == TradeAction.BUY:
                        buy_candidates.append((res, signal_id))

                # Sort BUY candidates strictly by (score DESC, rr_ratio DESC, ticker ASC)
                buy_candidates.sort(
                    key=lambda pair: (
                        -float(pair[0].draft.score if pair[0].draft else 0.0),
                        -float((pair[0].draft.rr_ratio or 0.0) if pair[0].draft else 0.0),
                        pair[0].ticker,
                    )
                )

                for rank, (res, signal_id) in enumerate(buy_candidates, start=1):
                    assert res.draft is not None
                    ind = industries.get(res.ticker, "UNKNOWN")
                    alloc = allocate_buy_candidate(
                        budget=budget,
                        ticker=res.ticker,
                        industry=ind,
                        entry_ref=quantize_2dp(res.draft.entry_ref),
                        stop_loss=quantize_2dp(res.draft.stop_loss),
                        strategy_cfg=fresh_strat,
                        risk_cfg=fresh_risk,
                        regime_scale=res.regime_scale,
                        event_scale=res.event_scale,
                    )
                    warnings_summary.extend(alloc.warnings)
                    status = "ACTIVE" if alloc.allocated else "BUDGET_BLOCKED"
                    if alloc.allocated:
                        active_plans_count += 1
                    else:
                        blocked_plans_count += 1

                    plan_cur = conn.execute(
                        """
                        INSERT INTO trade_plans (
                            account_id, scan_run_id, signal_id, ticker, trade_date,
                            valid_for_date, direction, status, priority_rank,
                            entry_ref, entry_upper, stop_loss, tp1, tp2,
                            suggested_shares, suggested_notional, reserved_cash,
                            risk_amount, block_reason, created_at, updated_at
                        ) VALUES (1, ?, ?, ?, ?, ?, 'BUY', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            scan_run_id,
                            signal_id,
                            res.ticker,
                            day,
                            valid_for,
                            status,
                            rank,
                            str(quantize_2dp(res.draft.entry_ref)),
                            str(quantize_2dp(res.draft.entry_upper)),
                            str(quantize_2dp(res.draft.stop_loss)),
                            str(quantize_2dp(res.draft.tp1)),
                            str(quantize_2dp(res.draft.tp2)),
                            alloc.suggested_shares,
                            str(alloc.suggested_notional),
                            str(alloc.reserved_cash),
                            str(alloc.risk_amount),
                            alloc.block_reason,
                            finish_iso,
                            finish_iso,
                        ),
                    )
                    new_pid = int(plan_cur.lastrowid)
                    _link_superseded(conn, old_plans_by_ticker.get(res.ticker, []), new_pid)

                if len(universe) > 0 and succeeded == 0 and failed > 0:
                    final_status = "FAILED"
                elif failed > 0:
                    final_status = "PARTIAL"
                else:
                    final_status = "COMPLETED"

                missing_held_prices = sorted(t for t in fresh_pos_rows if t not in price_map)
                if missing_held_prices:
                    warnings_summary.append(
                        f"Skipped equity_snapshot for {day}: missing mark prices for held ticker(s) {missing_held_prices}"
                    )

                summary_payload = {
                    "active_plans": active_plans_count,
                    "budget_blocked_plans": blocked_plans_count,
                    "errors": errors_by_ticker,
                    "warnings": warnings_summary,
                }
                conn.execute(
                    """
                    UPDATE scan_runs
                    SET status = ?, succeeded_symbols = ?, failed_symbols = ?,
                        summary_json = ?, finished_at = ?
                    WHERE id = ?
                    """,
                    (
                        final_status,
                        succeeded,
                        failed,
                        json.dumps(summary_payload, ensure_ascii=False),
                        finish_iso,
                        scan_run_id,
                    ),
                )

            # Step D: Persist daily equity snapshot if all held positions have mark prices
            held_now = self._account_service.list_positions(as_of_date=day)
            if all(p.ticker in price_map for p in held_now):
                self._account_service.record_equity_snapshot(day, price_map)

            return self.get_scan(scan_run_id)
        except ScanAlreadyRunningError:
            raise
        except Exception as exc:
            if scan_run_id is not None:
                with closing(connect_db(self.db_path)) as conn, transaction(conn):
                    conn.execute(
                        "UPDATE scan_runs SET status = 'FAILED', error_message = ?, finished_at = ? WHERE id = ?",
                        (f"{type(exc).__name__}: {exc}", _utc_now_iso(), scan_run_id),
                    )
            raise
        finally:
            lock.release()
