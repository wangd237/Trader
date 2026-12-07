"""Tests for Ticket 4: Stable announcement_id, two-layer announcement/LLM cache, and Fail-Closed."""
from __future__ import annotations

from contextlib import closing
from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagents.dataflows.vendors import ashare
from tradingagents.platform.announcement_store import AnnouncementStore
from tradingagents.platform.db import connect_db, migrate_db
from tradingagents.platform.paths import resolve_platform_paths
from tradingagents.quant.models import EventRiskLevel


@pytest.mark.unit
def test_load_announcements_returns_stable_announcement_id(monkeypatch):
    df = pd.DataFrame(
        [
            {
                "代码": "600519",
                "公告标题": "关于回购股份进展的公告",
                "公告时间": pd.Timestamp("2026-12-05 18:00:00"),
                "公告链接": "https://www.cninfo.com.cn/new/disclosure/detail?stockCode=600519&announcementId=1221987654&announcementTime=2026-12-05",
            },
            {
                "代码": "600519",
                "公告标题": "无ID链接的补充公告",
                "公告时间": pd.Timestamp("2026-12-04 17:30:00"),
                "公告链接": "https://www.cninfo.com.cn/custom/no-query-id",
            },
        ]
    )
    monkeypatch.setattr(ashare, "_announcement_frame", lambda *a, **k: df)

    items1 = ashare.load_announcements("600519.SH", "2026-12-01", "2026-12-07")
    items2 = ashare.load_announcements("600519.SH", "2026-12-01", "2026-12-07")

    assert len(items1) == 2
    assert items1[0]["announcement_id"] == "1221987654"
    assert len(items1[1]["announcement_id"]) == 16
    assert items1[1]["announcement_id"] == items2[1]["announcement_id"]


@pytest.mark.unit
def test_announcement_cache_dedup_and_llm_cache_reuse(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)
    store = AnnouncementStore(paths.db_path)

    anns = [
        {
            "announcement_id": "1001",
            "title": "关于签署重大日常经营合同的公告",
            "published_at": "2026-12-05 18:00:00",
            "published_date": "2026-12-05",
            "link": "https://cninfo.example/1001",
        },
        {
            "announcement_id": "1002",
            "title": "关于召开临时股东大会的通知",
            "published_at": "2026-12-06 18:00:00",
            "published_date": "2026-12-06",
            "link": "https://cninfo.example/1002",
        },
    ]

    llm_calls = 0

    class CountingLLM:
        def with_structured_output(self, schema):
            def _invoke(prompt):
                nonlocal llm_calls
                llm_calls += 1
                return {"event_risk_level": "LOW", "catalyst_score": 2, "summary": "重大合同利好"}

            return SimpleNamespace(invoke=_invoke)

    # First call: inserts 2 rows into announcement_cache and calls LLM once
    ev1 = store.screen_ticker_events(
        ticker="600519.SH",
        trade_date="2026-12-07",
        fetcher=lambda sym, s, e: anns,
        use_llm=True,
        llm=CountingLLM(),
        llm_model="deepseek-chat",
    )
    assert ev1.event_risk_level == EventRiskLevel.LOW
    assert ev1.catalyst_score == 2
    assert ev1.used_llm is True
    assert llm_calls == 1

    # Second call with same window (even in reversed order): deduplicates cache & reuses LLM cache (0 extra calls)
    ev2 = store.screen_ticker_events(
        ticker="600519.SH",
        trade_date="2026-12-07",
        fetcher=lambda sym, s, e: list(reversed(anns)),
        use_llm=True,
        llm=CountingLLM(),
        llm_model="deepseek-chat",
    )
    assert ev2.event_risk_level == EventRiskLevel.LOW
    assert ev2.catalyst_score == 2
    assert llm_calls == 1

    with closing(connect_db(paths.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM announcement_cache WHERE ticker = '600519.SH'").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM event_llm_cache WHERE ticker = '600519.SH'").fetchone()[0] == 1


@pytest.mark.unit
def test_fail_closed_never_falls_back_to_stale_announcement_cache(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)
    store = AnnouncementStore(paths.db_path)

    benign_anns = [
        {
            "announcement_id": "2001",
            "title": "关于董事会决议的公告",
            "published_at": "2026-12-05 18:00:00",
            "published_date": "2026-12-05",
            "link": "https://cninfo.example/2001",
        }
    ]
    # Warm cache first
    ev_warm = store.screen_ticker_events(
        ticker="600519.SH",
        trade_date="2026-12-07",
        fetcher=lambda sym, s, e: benign_anns,
        use_llm=False,
    )
    assert ev_warm.event_risk_level == EventRiskLevel.NONE

    # Now live CNINFO fetch fails -> MUST return UNAVAILABLE, NEVER fall back to cached NONE!
    def failing_fetcher(sym, s, e):
        raise RuntimeError("CNINFO 503 unavailable")

    ev_fail = store.screen_ticker_events(
        ticker="600519.SH",
        trade_date="2026-12-07",
        fetcher=failing_fetcher,
        use_llm=False,
    )
    assert ev_fail.event_risk_level == EventRiskLevel.UNAVAILABLE
    assert "CNINFO 503" in ev_fail.fail_closed_reason

    # LLM parse error on uncached window -> MUST return UNAVAILABLE
    class BrokenLLM:
        def invoke(self, prompt):
            return SimpleNamespace(content="not-json")

    ev_llm_fail = store.screen_ticker_events(
        ticker="600519.SH",
        trade_date="2026-12-07",
        fetcher=lambda sym, s, e: benign_anns,
        use_llm=True,
        llm=BrokenLLM(),
        llm_model="broken-model",
    )
    assert ev_llm_fail.event_risk_level == EventRiskLevel.UNAVAILABLE
    assert ev_llm_fail.fail_closed_reason != ""
