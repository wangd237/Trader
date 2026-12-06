"""Unit tests for announcement screening and Fail-Closed LLM event catalyst filter (Ticket 4)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tradingagents.quant.event_filter import assess_events
from tradingagents.quant.models import EventRiskLevel


@pytest.mark.unit
def test_deterministic_keywords_veto_and_high_and_cutoff():
    announcements = [
        {"title": "关于收到中国证监会立案调查通知书的公告", "published_date": "2026-09-25", "published_at": "2026-09-25 18:00:00"},
        {"title": "控股股东减持计划公告", "published_date": "2026-09-20", "published_at": "2026-09-20 19:00:00"},
        {"title": "未来公告不应该被读取", "published_date": "2026-10-01", "published_at": "2026-10-01 00:00:00"},
    ]
    res = assess_events(
        ticker="600519.SH",
        trade_date="2026-09-30",
        announcements=announcements,
        use_llm=False,
    )
    assert res.event_risk_level == EventRiskLevel.VETO
    assert "立案调查" in res.veto_keywords_hit
    assert "减持计划" in res.high_keywords_hit
    assert res.announcements_checked == 2
    assert "未来公告不应该被读取" not in res.announcement_titles

    # 仅命中 HIGH 关键词
    high_only = [
        {"title": "关于收到深交所问询函的公告", "published_date": "2026-09-28"},
    ]
    res_high = assess_events(
        ticker="000001.SZ",
        trade_date="2026-09-30",
        announcements=high_only,
        use_llm=False,
    )
    assert res_high.event_risk_level == EventRiskLevel.HIGH
    assert "问询函" in res_high.high_keywords_hit

    # 正常公告且不启 LLM -> NONE
    benign = [{"title": "关于召开2026年第三次临时股东大会的通知", "published_date": "2026-09-28"}]
    res_ok = assess_events(
        ticker="600519.SH",
        trade_date="2026-09-30",
        announcements=benign,
        use_llm=False,
    )
    assert res_ok.event_risk_level == EventRiskLevel.NONE
    assert res_ok.catalyst_score == 0


@pytest.mark.unit
def test_offline_no_fetcher_use_llm_false_returns_neutral_and_use_llm_true_fails_closed():
    neutral = assess_events(ticker="600519.SH", trade_date="2026-09-30", use_llm=False)
    assert neutral.event_risk_level == EventRiskLevel.NONE
    assert neutral.used_llm is False

    # use_llm=True 但既无 fetcher 又无 announcements/llm -> Fail-Closed UNAVAILABLE
    closed = assess_events(ticker="600519.SH", trade_date="2026-09-30", use_llm=True)
    assert closed.event_risk_level == EventRiskLevel.UNAVAILABLE
    assert closed.fail_closed_reason != ""


@pytest.mark.unit
def test_fetcher_exception_fails_closed_unavailable():
    def broken_fetcher(symbol: str, start: str, end: str):
        raise ConnectionError("CNINFO timeout")

    res = assess_events(
        ticker="600519.SH",
        trade_date="2026-09-30",
        fetcher=broken_fetcher,
        use_llm=True,
        llm=SimpleNamespace(invoke=lambda p: '{"event_risk_level":"NONE","catalyst_score":0,"summary":"ok"}'),
    )
    assert res.event_risk_level == EventRiskLevel.UNAVAILABLE
    assert "ConnectionError" in res.fail_closed_reason

    # 即使 use_llm=False，显式传入的 fetcher 故障也应 Fail-Closed
    res_no_llm = assess_events(
        ticker="600519.SH",
        trade_date="2026-09-30",
        fetcher=broken_fetcher,
        use_llm=False,
    )
    assert res_no_llm.event_risk_level == EventRiskLevel.UNAVAILABLE


@pytest.mark.unit
def test_llm_structured_success_failure_and_keyword_override():
    announcements = [
        {"title": "关于签署日常经营重大合同的公告", "published_date": "2026-09-29"},
    ]

    class FakeStructuredLLM:
        def invoke(self, prompt):
            return {"event_risk_level": "LOW", "catalyst_score": 2, "summary": "大额订单落地，积极催化"}

    class FakeLLM:
        def with_structured_output(self, schema):
            return FakeStructuredLLM()

    res = assess_events(
        ticker="600519.SH",
        trade_date="2026-09-30",
        announcements=announcements,
        use_llm=True,
        llm=FakeLLM(),
    )
    assert res.event_risk_level == EventRiskLevel.LOW
    assert res.catalyst_score == 2
    assert res.used_llm is True
    assert "大额订单" in res.summary

    # LLM 返回垃圾 JSON / 异常 -> 严格 Fail-Closed 返回 UNAVAILABLE
    class BrokenLLM:
        def with_structured_output(self, schema):
            raise NotImplementedError("no structured")

        def invoke(self, prompt):
            return SimpleNamespace(content="not valid json at all")

    res_bad = assess_events(
        ticker="600519.SH",
        trade_date="2026-09-30",
        announcements=announcements,
        use_llm=True,
        llm=BrokenLLM(),
    )
    assert res_bad.event_risk_level == EventRiskLevel.UNAVAILABLE
    assert res_bad.fail_closed_reason != ""

    # 即使 LLM 误判为 NONE，确定性 VETO 关键词也不允许被降级
    veto_ann = [{"title": "公司存在重大违法强制退市风险提示公告", "published_date": "2026-09-29"}]

    class OptimisticLLM:
        def invoke(self, prompt):
            return SimpleNamespace(content='{"event_risk_level": "NONE", "catalyst_score": 1, "summary": "looks fine"}')

    res_override = assess_events(
        ticker="600519.SH",
        trade_date="2026-09-30",
        announcements=veto_ann,
        use_llm=True,
        llm=OptimisticLLM(),
    )
    assert res_override.event_risk_level == EventRiskLevel.VETO
