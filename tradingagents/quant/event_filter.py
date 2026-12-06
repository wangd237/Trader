"""Deterministic CNINFO keyword screening + optional Fail-Closed LLM event catalyst filter."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from tradingagents.quant.models import EventAssessment, EventRiskLevel, StrategyConfig

VETO_KEYWORDS: tuple[str, ...] = (
    "立案调查",
    "退市风险",
    "实施退市",
    "终止上市",
    "财务造假",
    "重大违法",
    "停牌",
    "业绩预亏",
    "业绩修正",
)

HIGH_KEYWORDS: tuple[str, ...] = (
    "减持计划",
    "监管函",
    "问询函",
    "警示函",
    "仲裁",
    "诉讼",
    "质押平仓",
)

_SEVERITY_RANK: dict[EventRiskLevel, int] = {
    EventRiskLevel.NONE: 0,
    EventRiskLevel.LOW: 1,
    EventRiskLevel.MEDIUM: 2,
    EventRiskLevel.HIGH: 3,
    EventRiskLevel.VETO: 4,
    EventRiskLevel.UNAVAILABLE: 5,
}


class _LLMEventSchema(BaseModel):
    event_risk_level: Literal["NONE", "LOW", "MEDIUM", "HIGH", "VETO"]
    catalyst_score: int = Field(ge=-2, le=2)
    summary: str = Field(min_length=1)


def _match_veto_keyword(title: str, keyword: str) -> bool:
    if keyword not in title:
        return False
    if keyword == "停牌" and "不停牌" in title and title.count("停牌") == title.count("不停牌"):
        return False
    return not (keyword == "业绩修正" and ("上修" in title or "向上修正" in title))


def _scan_keywords(titles: list[str]) -> tuple[list[str], list[str]]:
    veto_hits: list[str] = []
    high_hits: list[str] = []
    for title in titles:
        for kw in VETO_KEYWORDS:
            if _match_veto_keyword(title, kw) and kw not in veto_hits:
                veto_hits.append(kw)
        for kw in HIGH_KEYWORDS:
            if kw in title and kw not in high_hits:
                high_hits.append(kw)
    return veto_hits, high_hits


def _parse_announcement_dt(item: dict[str, Any]) -> datetime | None:
    raw = item.get("published_at") or item.get("published_date") or item.get("公告时间")
    if not raw:
        return None
    text = str(raw).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:19] if len(text) > 10 else text, fmt)
        except ValueError:
            continue
    return None


def _filter_announcements_eod(
    announcements: list[dict[str, Any]],
    start_date: str,
    trade_date: str,
) -> list[dict[str, Any]]:
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_exclusive = datetime.strptime(trade_date, "%Y-%m-%d") + timedelta(days=1)
    kept: list[dict[str, Any]] = []
    for item in announcements:
        dt = _parse_announcement_dt(item)
        if dt is None:
            continue
        if start_dt <= dt < end_exclusive:
            kept.append(item)
    return kept


def _extract_json_payload(raw_response: Any) -> dict[str, Any]:
    if isinstance(raw_response, _LLMEventSchema):
        return raw_response.model_dump()
    if isinstance(raw_response, dict):
        return raw_response
    text = getattr(raw_response, "content", raw_response)
    if not isinstance(text, str):
        raise ValueError(f"Unsupported LLM response type: {type(raw_response).__name__}")
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM event assessment JSON must be an object")
    return parsed


def _invoke_single_llm_assessment(
    llm: Any,
    ticker: str,
    trade_date: str,
    titles: list[str],
) -> _LLMEventSchema:
    title_block = "\n".join(f"- {t}" for t in titles[:30])
    prompt = (
        f"You are an A-share event risk & catalyst reviewer for {ticker} as of EOD {trade_date}.\n"
        "Assess the following official CNINFO announcement titles strictly for downside risk "
        "(fraud/investigation/delisting/loss-warning/suspension/litigation/reduction) and "
        "positive catalysts (major contracts, earnings beat, buybacks).\n"
        "Respond ONLY with JSON matching keys: "
        '{"event_risk_level": "NONE|LOW|MEDIUM|HIGH|VETO", '
        '"catalyst_score": integer in [-2, 2], "summary": "concise Chinese or English summary"}.\n\n'
        f"Announcements:\n{title_block}"
    )
    structured = None
    if hasattr(llm, "with_structured_output"):
        try:
            structured = llm.with_structured_output(_LLMEventSchema)
        except (NotImplementedError, AttributeError):
            structured = None

    if structured is not None:
        raw = structured.invoke(prompt)
        if raw is None:
            raise ValueError("Structured LLM returned None")
        return _LLMEventSchema.model_validate(_extract_json_payload(raw))

    raw = llm.invoke(prompt) if hasattr(llm, "invoke") else llm(prompt)
    return _LLMEventSchema.model_validate(_extract_json_payload(raw))


def _fail_closed(
    ticker: str,
    trade_date: str,
    reason: str,
    *,
    used_llm: bool,
    veto_hits: list[str] | None = None,
    high_hits: list[str] | None = None,
    titles: list[str] | None = None,
) -> EventAssessment:
    return EventAssessment(
        ticker=ticker.strip().upper(),
        trade_date=trade_date,
        event_risk_level=EventRiskLevel.UNAVAILABLE,
        catalyst_score=0,
        veto_keywords_hit=veto_hits or [],
        high_keywords_hit=high_hits or [],
        announcements_checked=len(titles or []),
        announcement_titles=titles or [],
        summary=f"Fail-closed: {reason}",
        used_llm=used_llm,
        fail_closed_reason=reason,
    )


def assess_events(
    *,
    ticker: str,
    trade_date: str,
    announcements: list[dict[str, Any]] | None = None,
    fetcher: Callable[[str, str, str], list[dict[str, Any]]] | None = None,
    use_llm: bool = False,
    llm: Any = None,
    config: StrategyConfig | None = None,
) -> EventAssessment:
    """Assess A-share disclosures strictly <= trade_date 23:59:59; fail closed on errors."""
    cfg = config or StrategyConfig()
    norm_ticker = ticker.strip().upper()
    end_dt = datetime.strptime(trade_date, "%Y-%m-%d")
    start_date = (end_dt - timedelta(days=cfg.lookback_event_days - 1)).strftime("%Y-%m-%d")

    if announcements is None and fetcher is None:
        if use_llm:
            return _fail_closed(
                norm_ticker,
                trade_date,
                "Missing announcement list or fetcher while use_llm=True",
                used_llm=True,
            )
        return EventAssessment(
            ticker=norm_ticker,
            trade_date=trade_date,
            event_risk_level=EventRiskLevel.NONE,
            catalyst_score=0,
            summary="Announcement check skipped (no disclosures/fetcher provided in offline quant mode)",
            used_llm=False,
        )

    if announcements is None:
        try:
            fetched = fetcher(norm_ticker, start_date, trade_date)  # type: ignore[misc]
        except Exception as exc:
            return _fail_closed(
                norm_ticker,
                trade_date,
                f"Announcement fetcher failed: {type(exc).__name__}: {exc}",
                used_llm=use_llm,
            )
    else:
        fetched = announcements

    filtered = _filter_announcements_eod(fetched, start_date, trade_date)
    titles = [str(item.get("title") or item.get("公告标题") or "").strip() for item in filtered]
    titles = [t for t in titles if t]
    veto_hits, high_hits = _scan_keywords(titles)

    if veto_hits:
        kw_level = EventRiskLevel.VETO
        kw_score = -2
    elif high_hits:
        kw_level = EventRiskLevel.HIGH
        kw_score = -1
    else:
        kw_level = EventRiskLevel.NONE
        kw_score = 0

    if not use_llm:
        summary = (
            f"VETO keywords hit: {', '.join(veto_hits)}"
            if veto_hits
            else f"HIGH keywords hit: {', '.join(high_hits)}"
            if high_hits
            else f"Checked {len(titles)} disclosure(s); no risk keywords triggered"
        )
        return EventAssessment(
            ticker=norm_ticker,
            trade_date=trade_date,
            event_risk_level=kw_level,
            catalyst_score=kw_score,
            veto_keywords_hit=veto_hits,
            high_keywords_hit=high_hits,
            announcements_checked=len(titles),
            announcement_titles=titles,
            summary=summary,
            used_llm=False,
        )

    if llm is None:
        return _fail_closed(
            norm_ticker,
            trade_date,
            "LLM client is required when use_llm=True",
            used_llm=True,
            veto_hits=veto_hits,
            high_hits=high_hits,
            titles=titles,
        )

    if not titles:
        return EventAssessment(
            ticker=norm_ticker,
            trade_date=trade_date,
            event_risk_level=EventRiskLevel.NONE,
            catalyst_score=0,
            announcements_checked=0,
            announcement_titles=[],
            summary=f"No disclosures in lookback window ({start_date}..{trade_date})",
            used_llm=False,
        )

    try:
        llm_res = _invoke_single_llm_assessment(llm, norm_ticker, trade_date, titles)
    except Exception as exc:
        return _fail_closed(
            norm_ticker,
            trade_date,
            f"LLM event assessment failed: {type(exc).__name__}: {exc}",
            used_llm=True,
            veto_hits=veto_hits,
            high_hits=high_hits,
            titles=titles,
        )

    llm_level = EventRiskLevel(llm_res.event_risk_level)
    final_level = (
        kw_level if _SEVERITY_RANK[kw_level] >= _SEVERITY_RANK[llm_level] else llm_level
    )
    final_score = min(llm_res.catalyst_score, -1) if final_level == EventRiskLevel.VETO else llm_res.catalyst_score
    return EventAssessment(
        ticker=norm_ticker,
        trade_date=trade_date,
        event_risk_level=final_level,
        catalyst_score=final_score,
        veto_keywords_hit=veto_hits,
        high_keywords_hit=high_hits,
        announcements_checked=len(titles),
        announcement_titles=titles,
        summary=llm_res.summary,
        used_llm=True,
    )
