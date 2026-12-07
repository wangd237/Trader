"""Watchlist CRUD service with optional offline-safe industry/name enrichment."""
from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tradingagents.platform.db import connect_db, transaction
from tradingagents.quant.ashare_rules import classify_board, normalize_ashare_ticker

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class WatchlistItem:
    id: int
    ticker: str
    name: str
    board: str
    group_name: str
    industry: str
    notes: str
    is_active: bool
    created_at: str
    updated_at: str


class WatchlistService:
    """SQLite-backed watchlist management with optional profile enrichment."""

    def __init__(
        self,
        db_path: Path,
        *,
        profile_loader: Callable[[str], dict[str, Any]] | None = None,
    ):
        self.db_path = Path(db_path)
        self._profile_loader = profile_loader

    @staticmethod
    def _row_to_item(r: sqlite3.Row) -> WatchlistItem:
        return WatchlistItem(
            id=int(r["id"]),
            ticker=str(r["ticker"]),
            name=str(r["name"]),
            board=str(r["board"]),
            group_name=str(r["group_name"]),
            industry=str(r["industry"]),
            notes=str(r["notes"]),
            is_active=bool(r["is_active"]),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    def _enrich_profile(
        self,
        ticker: str,
        name: str,
        industry: str | None,
        *,
        fetch_profile: bool,
    ) -> tuple[str, str]:
        resolved_name = name.strip()
        resolved_industry = (industry or "").strip()
        needs_enrich = fetch_profile and self._profile_loader is not None and (
            not resolved_name or not resolved_industry or resolved_industry == "UNKNOWN"
        )
        if needs_enrich and self._profile_loader is not None:
            try:
                profile = self._profile_loader(ticker) or {}
                if not resolved_name and profile.get("company_name"):
                    resolved_name = str(profile["company_name"]).strip()
                if (not resolved_industry or resolved_industry == "UNKNOWN") and profile.get("industry"):
                    resolved_industry = str(profile["industry"]).strip()
            except Exception as exc:
                logger.warning("Optional profile enrichment failed for %s: %s", ticker, exc)
        return resolved_name, resolved_industry or "UNKNOWN"

    def add_item(
        self,
        ticker: str,
        *,
        name: str = "",
        group_name: str = "默认分组",
        industry: str | None = None,
        notes: str = "",
        fetch_profile: bool = False,
    ) -> WatchlistItem:
        norm_ticker = normalize_ashare_ticker(ticker)
        board = classify_board(norm_ticker).value
        resolved_name, resolved_industry = self._enrich_profile(
            norm_ticker, name, industry, fetch_profile=fetch_profile
        )
        clean_group = group_name.strip() or "默认分组"
        clean_notes = notes.strip()
        now_iso = _utc_now_iso()

        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            existing = conn.execute(
                "SELECT * FROM watchlist_items WHERE ticker = ?", (norm_ticker,)
            ).fetchone()
            if existing is not None:
                if existing["is_active"]:
                    if not str(existing["name"]).strip() and resolved_name:
                        conn.execute(
                            """UPDATE watchlist_items
                            SET name = ?, industry = ?, updated_at = ? WHERE ticker = ?""",
                            (
                                resolved_name,
                                resolved_industry
                                if resolved_industry != "UNKNOWN"
                                else str(existing["industry"] or "UNKNOWN"),
                                now_iso,
                                norm_ticker,
                            ),
                        )
                    else:
                        raise ValueError(f"{norm_ticker} is already active in watchlist")
                else:
                    conn.execute(
                        """
                        UPDATE watchlist_items
                        SET name = ?, board = ?, group_name = ?, industry = ?,
                            notes = ?, is_active = 1, updated_at = ?
                        WHERE ticker = ?
                        """,
                        (
                            resolved_name or str(existing["name"]),
                            board,
                            clean_group,
                            resolved_industry
                            if resolved_industry != "UNKNOWN"
                            else str(existing["industry"] or "UNKNOWN"),
                            clean_notes if clean_notes else str(existing["notes"]),
                            now_iso,
                            norm_ticker,
                        ),
                    )
            else:
                conn.execute(
                    """
                    INSERT INTO watchlist_items (
                        ticker, name, board, group_name, industry, notes,
                        is_active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        norm_ticker,
                        resolved_name,
                        board,
                        clean_group,
                        resolved_industry,
                        clean_notes,
                        now_iso,
                        now_iso,
                    ),
                )
            # Keep active position industry in sync if known
            if resolved_industry != "UNKNOWN":
                conn.execute(
                    "UPDATE positions SET industry = ?, updated_at = ? WHERE ticker = ?",
                    (resolved_industry, now_iso, norm_ticker),
                )
        return self.get_item(norm_ticker)

    def get_item(self, ticker: str) -> WatchlistItem:
        norm_ticker = normalize_ashare_ticker(ticker)
        with closing(connect_db(self.db_path)) as conn:
            row = conn.execute(
                "SELECT * FROM watchlist_items WHERE ticker = ?", (norm_ticker,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Watchlist item {norm_ticker} not found")
            return self._row_to_item(row)

    def list_items(
        self,
        *,
        group_name: str | None = None,
        active_only: bool = True,
    ) -> list[WatchlistItem]:
        sql = "SELECT * FROM watchlist_items WHERE 1=1"
        params: list[Any] = []
        if active_only:
            sql += " AND is_active = 1"
        if group_name:
            sql += " AND group_name = ?"
            params.append(group_name.strip())
        sql += " ORDER BY group_name ASC, ticker ASC"
        with closing(connect_db(self.db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_item(r) for r in rows]

    def update_item(
        self,
        ticker: str,
        *,
        name: str | None = None,
        group_name: str | None = None,
        industry: str | None = None,
        notes: str | None = None,
        is_active: bool | None = None,
    ) -> WatchlistItem:
        norm_ticker = normalize_ashare_ticker(ticker)
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            row = conn.execute(
                "SELECT * FROM watchlist_items WHERE ticker = ?", (norm_ticker,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Watchlist item {norm_ticker} not found")

            updates: dict[str, Any] = {"updated_at": now_iso}
            if name is not None:
                updates["name"] = name.strip()
            if group_name is not None:
                updates["group_name"] = group_name.strip() or "默认分组"
            if industry is not None:
                updates["industry"] = industry.strip() or "UNKNOWN"
            if notes is not None:
                updates["notes"] = notes.strip()
            if is_active is not None:
                updates["is_active"] = 1 if is_active else 0

            assignments = ", ".join(f"{k} = ?" for k in updates)
            conn.execute(
                f"UPDATE watchlist_items SET {assignments} WHERE ticker = ?",
                [*updates.values(), norm_ticker],
            )
            if "industry" in updates:
                conn.execute(
                    "UPDATE positions SET industry = ?, updated_at = ? WHERE ticker = ?",
                    (updates["industry"], now_iso, norm_ticker),
                )
        return self.get_item(norm_ticker)

    def remove_item(self, ticker: str, *, hard_delete: bool = False) -> bool:
        norm_ticker = normalize_ashare_ticker(ticker)
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            row = conn.execute(
                "SELECT id FROM watchlist_items WHERE ticker = ?", (norm_ticker,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Watchlist item {norm_ticker} not found")
            if hard_delete:
                conn.execute("DELETE FROM watchlist_items WHERE ticker = ?", (norm_ticker,))
            else:
                conn.execute(
                    "UPDATE watchlist_items SET is_active = 0, updated_at = ? WHERE ticker = ?",
                    (now_iso, norm_ticker),
                )
        return True
