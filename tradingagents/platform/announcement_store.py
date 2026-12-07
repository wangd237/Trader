"""Two-layer SQLite announcement & LLM assessment cache with strict Fail-Closed semantics."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from tradingagents.dataflows.vendors.ashare import extract_announcement_id
from tradingagents.platform.db import connect_db, transaction
from tradingagents.quant.event_filter import (
    _SEVERITY_RANK,
    _filter_announcements_eod,
    _invoke_single_llm_assessment,
    _scan_keywords,
)
from tradingagents.quant.models import EventAssessment, EventRiskLevel, StrategyConfig


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class CachedAnnouncement:
    id: int
    ticker: str
    announcement_id: str
    published_at: str
    title: str
    url: str
    rule_risk_level: str
    rule_keywords: list[str]
    fetched_at: str


def compute_window_content_hash(announcement_ids: list[str]) -> str:
    normalized = sorted(str(x).strip() for x in announcement_ids if str(x).strip())
    return hashlib.sha256("|".join(normalized).encode("utf-8")).hexdigest()


def _item_rule_level(title: str) -> tuple[str, list[str]]:
    veto_hits, high_hits = _scan_keywords([title])
    if veto_hits:
        return "VETO", veto_hits + high_hits
    if high_hits:
        return "HIGH", high_hits
    return "NONE", []


class AnnouncementStore:
    """Persists CNINFO disclosures and LLM event evaluations without ever weakening Fail-Closed."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def upsert_announcements(self, ticker: str, items: list[dict[str, Any]]) -> int:
        norm_ticker = ticker.strip().upper()
        if not items:
            return 0
        now_iso = _utc_now_iso()
        inserted = 0
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            for item in items:
                title = str(item.get("title") or item.get("公告标题") or "").strip()
                published_at = str(
                    item.get("published_at") or item.get("published_date") or item.get("公告时间") or ""
                ).strip()
                url = str(item.get("link") or item.get("url") or item.get("公告链接") or "").strip()
                ann_id = str(item.get("announcement_id") or "").strip() or extract_announcement_id(
                    norm_ticker, published_at, title, url
                )
                level, keywords = _item_rule_level(title)
                cur = conn.execute(
                    """
                    INSERT INTO announcement_cache (
                        ticker, announcement_id, published_at, title, url,
                        rule_risk_level, rule_keywords_json, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(ticker, announcement_id) DO NOTHING
                    """,
                    (
                        norm_ticker,
                        ann_id,
                        published_at,
                        title,
                        url,
                        level,
                        json.dumps(keywords, ensure_ascii=False),
                        now_iso,
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def list_cached_announcements(
        self, ticker: str, *, limit: int = 30, as_of_date: str | None = None
    ) -> list[CachedAnnouncement]:
        norm_ticker = ticker.strip().upper()
        with closing(connect_db(self.db_path)) as conn:
            rows = conn.execute(
                """
                SELECT * FROM announcement_cache
                WHERE ticker = ? AND (? IS NULL OR substr(published_at, 1, 10) <= ?)
                ORDER BY published_at DESC, id DESC
                LIMIT ?
                """,
                (norm_ticker, as_of_date, as_of_date, max(1, int(limit))),
            ).fetchall()
            return [
                CachedAnnouncement(
                    id=int(r["id"]),
                    ticker=str(r["ticker"]),
                    announcement_id=str(r["announcement_id"]),
                    published_at=str(r["published_at"]),
                    title=str(r["title"]),
                    url=str(r["url"]),
                    rule_risk_level=str(r["rule_risk_level"]),
                    rule_keywords=list(json.loads(r["rule_keywords_json"] or "[]")),
                    fetched_at=str(r["fetched_at"]),
                )
                for r in rows
            ]

    def screen_ticker_events(
        self,
        *,
        ticker: str,
        trade_date: str,
        fetcher: Callable[[str, str, str], list[dict[str, Any]]],
        use_llm: bool = False,
        llm: Any = None,
        llm_model: str = "default",
        config: StrategyConfig | None = None,
    ) -> EventAssessment:
        """Fetch live announcements, cache deduplicated disclosures, and reuse LLM cache (Fail-Closed)."""
        cfg = config or StrategyConfig()
        norm_ticker = ticker.strip().upper()
        end_dt = datetime.strptime(trade_date, "%Y-%m-%d")
        start_date = (end_dt - timedelta(days=cfg.lookback_event_days)).strftime("%Y-%m-%d")

        # 1. Live fetch is mandatory; NEVER fall back to announcement_cache on fetch error.
        try:
            raw_items = fetcher(norm_ticker, start_date, trade_date)
        except Exception as exc:
            return EventAssessment(
                ticker=norm_ticker,
                trade_date=trade_date,
                event_risk_level=EventRiskLevel.UNAVAILABLE,
                catalyst_score=0,
                summary="Live announcement fetch failed (fail-closed)",
                used_llm=False,
                fail_closed_reason=f"Live announcement fetch failed: {type(exc).__name__}: {exc}",
            )

        window_items = _filter_announcements_eod(list(raw_items or []), start_date, trade_date)
        normalized_items: list[dict[str, Any]] = []
        for item in window_items:
            title = str(item.get("title") or item.get("公告标题") or "").strip()
            published_at = str(
                item.get("published_at") or item.get("published_date") or item.get("公告时间") or ""
            ).strip()
            url = str(item.get("link") or item.get("url") or item.get("公告链接") or "").strip()
            ann_id = str(item.get("announcement_id") or "").strip() or extract_announcement_id(
                norm_ticker, published_at, title, url
            )
            normalized_items.append(
                {
                    **item,
                    "announcement_id": ann_id,
                    "title": title,
                    "published_at": published_at,
                    "link": url,
                }
            )

        self.upsert_announcements(norm_ticker, normalized_items)

        titles = [item["title"] for item in normalized_items if item["title"]]
        veto_hits, high_hits = _scan_keywords(titles)
        if veto_hits:
            rule_level = EventRiskLevel.VETO
        elif high_hits:
            rule_level = EventRiskLevel.HIGH
        else:
            rule_level = EventRiskLevel.NONE

        if not use_llm or not normalized_items:
            summary = (
                f"Rule keywords hit: veto={veto_hits}, high={high_hits}"
                if (veto_hits or high_hits)
                else f"Checked {len(titles)} disclosures; no deterministic risk keywords hit."
            )
            return EventAssessment(
                ticker=norm_ticker,
                trade_date=trade_date,
                event_risk_level=rule_level,
                catalyst_score=0,
                veto_keywords_hit=veto_hits,
                high_keywords_hit=high_hits,
                announcements_checked=len(titles),
                announcement_titles=titles[:30],
                summary=summary,
                used_llm=False,
            )

        # 2. Check event_llm_cache by (ticker, content_hash, llm_model)
        content_hash = compute_window_content_hash([item["announcement_id"] for item in normalized_items])
        model_key = llm_model.strip() or "default"
        with closing(connect_db(self.db_path)) as conn:
            cached = conn.execute(
                """
                SELECT event_risk_level, catalyst_score, summary
                FROM event_llm_cache
                WHERE ticker = ? AND content_hash = ? AND llm_model = ?
                """,
                (norm_ticker, content_hash, model_key),
            ).fetchone()

        if cached is not None:
            cached_level = EventRiskLevel(str(cached["event_risk_level"]))
            final_level = (
                rule_level
                if _SEVERITY_RANK[rule_level] >= _SEVERITY_RANK[cached_level]
                else cached_level
            )
            return EventAssessment(
                ticker=norm_ticker,
                trade_date=trade_date,
                event_risk_level=final_level,
                catalyst_score=int(cached["catalyst_score"]),
                veto_keywords_hit=veto_hits,
                high_keywords_hit=high_hits,
                announcements_checked=len(titles),
                announcement_titles=titles[:30],
                summary=str(cached["summary"]),
                used_llm=True,
            )

        # 3. Cache miss -> single LLM call (Fail-Closed on missing LLM or parse/call error)
        if llm is None:
            return EventAssessment(
                ticker=norm_ticker,
                trade_date=trade_date,
                event_risk_level=EventRiskLevel.UNAVAILABLE,
                catalyst_score=0,
                veto_keywords_hit=veto_hits,
                high_keywords_hit=high_hits,
                announcements_checked=len(titles),
                announcement_titles=titles[:30],
                summary="LLM requested but unavailable (fail-closed)",
                used_llm=False,
                fail_closed_reason="use_llm=True requires a configured LLM instance",
            )

        try:
            parsed = _invoke_single_llm_assessment(llm, norm_ticker, trade_date, titles)
        except Exception as exc:
            return EventAssessment(
                ticker=norm_ticker,
                trade_date=trade_date,
                event_risk_level=EventRiskLevel.UNAVAILABLE,
                catalyst_score=0,
                veto_keywords_hit=veto_hits,
                high_keywords_hit=high_hits,
                announcements_checked=len(titles),
                announcement_titles=titles[:30],
                summary="LLM event assessment failed (fail-closed)",
                used_llm=False,
                fail_closed_reason=f"LLM event screening failed: {type(exc).__name__}: {exc}",
            )

        llm_level = EventRiskLevel(parsed.event_risk_level)
        now_iso = _utc_now_iso()
        with closing(connect_db(self.db_path)) as conn, transaction(conn):
            conn.execute(
                """
                INSERT INTO event_llm_cache (
                    ticker, content_hash, llm_model, event_risk_level,
                    catalyst_score, summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, content_hash, llm_model) DO UPDATE SET
                    event_risk_level = excluded.event_risk_level,
                    catalyst_score = excluded.catalyst_score,
                    summary = excluded.summary,
                    created_at = excluded.created_at
                """,
                (
                    norm_ticker,
                    content_hash,
                    model_key,
                    llm_level.value,
                    int(parsed.catalyst_score),
                    parsed.summary,
                    now_iso,
                ),
            )

        final_level = (
            rule_level
            if _SEVERITY_RANK[rule_level] >= _SEVERITY_RANK[llm_level]
            else llm_level
        )
        return EventAssessment(
            ticker=norm_ticker,
            trade_date=trade_date,
            event_risk_level=final_level,
            catalyst_score=int(parsed.catalyst_score),
            veto_keywords_hit=veto_hits,
            high_keywords_hit=high_hits,
            announcements_checked=len(titles),
            announcement_titles=titles[:30],
            summary=parsed.summary,
            used_llm=True,
        )
