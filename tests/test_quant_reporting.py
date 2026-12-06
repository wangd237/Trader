"""Unit tests for TradeSignal and BacktestReport Markdown/HTML rendering (Ticket 6)."""
from __future__ import annotations

import pytest

from tradingagents.quant.models import (
    BacktestReport,
    EventAssessment,
    EventRiskLevel,
    MarketRegime,
    QuantSignalDraft,
    RiskCheckResult,
    TradeAction,
    TradeRecord,
    TradeSignal,
)
from tradingagents.report_html import render_backtest_html, render_report
from tradingagents.reporting import (
    render_backtest_report_markdown,
    render_trade_signal_markdown,
    write_backtest_report,
    write_report_tree,
)


def _sample_signal(*, action: TradeAction = TradeAction.BUY) -> TradeSignal:
    draft = QuantSignalDraft(
        ticker="600519.SH",
        trade_date="2026-09-30",
        stock_regime=MarketRegime.BULL_TREND,
        market_regime=MarketRegime.BULL_TREND,
        index_symbol="000300.SH",
        setup_type="PULLBACK" if action == TradeAction.BUY else "NONE",
        has_setup=(action == TradeAction.BUY),
        raw_open=1490.0,
        raw_high=1515.0,
        raw_low=1485.0,
        raw_close=1500.0,
        adj_factor=1.0,
        entry_ref=1500.0,
        entry_upper=1545.0,
        stop_loss=1440.0,
        stop_distance=60.0,
        stop_distance_valid=True,
        tp1=1620.0,
        tp2=1710.0,
        rr_ratio=2.0,
        atr14_raw=25.0,
        adx14=24.5,
        rsi14=56.2,
        ma20_hfq=1470.0,
        bias_ma20=0.0204,
        volume_ratio_20=0.85,
        avg_turnover_20d=2_500_000_000.0,
        rs20=0.042,
        rs60=0.088,
        available_bars=120,
        score=82.5,
    )
    event = EventAssessment(
        ticker="600519.SH",
        trade_date="2026-09-30",
        event_risk_level=EventRiskLevel.LOW if action == TradeAction.BUY else EventRiskLevel.UNAVAILABLE,
        catalyst_score=1 if action == TradeAction.BUY else 0,
        announcements_checked=2,
        announcement_titles=["关于回购进展公告", "<script>alert(1)</script>测试标题"],
        summary="稳健推进回购",
        used_llm=False,
        fail_closed_reason="" if action == TradeAction.BUY else "CNINFO timeout",
    )
    checks = [
        RiskCheckResult(rule="st_delist_check", passed=True, severity="INFO", detail="Not ST"),
        RiskCheckResult(
            rule="event_risk_check",
            passed=(action == TradeAction.BUY),
            severity="INFO" if action == TradeAction.BUY else "VETO",
            detail="LOW" if action == TradeAction.BUY else "UNAVAILABLE",
        ),
    ]
    return TradeSignal(
        ticker="600519.SH",
        trade_date="2026-09-30",
        action=action,
        setup_type=draft.setup_type,
        stock_regime=MarketRegime.BULL_TREND,
        market_regime=MarketRegime.BULL_TREND,
        index_symbol="000300.SH",
        entry_ref=1500.0,
        entry_upper=1545.0,
        stop_loss=1440.0,
        tp1=1620.0,
        tp2=1710.0,
        rr_ratio=2.0,
        suggested_shares=100 if action == TradeAction.BUY else 0,
        suggested_notional=150_000.0 if action == TradeAction.BUY else 0.0,
        position_pct=0.15 if action == TradeAction.BUY else 0.0,
        risk_amount=6000.0 if action == TradeAction.BUY else 0.0,
        event_assessment=event,
        risk_checks=checks,
        blocking_reasons=[] if action == TradeAction.BUY else ["event_risk_check: UNAVAILABLE"],
        warnings=["sample warning"],
        quant_draft=draft,
    )


@pytest.mark.unit
def test_trade_signal_markdown_and_html_render_and_escape(tmp_path):
    sig = _sample_signal(action=TradeAction.BUY)
    md_text = render_trade_signal_markdown(sig, settings={"version": "0.7.0", "use_llm": False})
    assert "600519.SH" in md_text
    assert "BUY" in md_text
    assert "1500.00" in md_text
    assert "1440.00" in md_text
    assert "1620.00" in md_text
    assert "st_delist_check" in md_text
    assert "稳健推进回购" in md_text

    state = {"trade_date": "2026-09-30", "trade_signal": sig}
    out_md = write_report_tree(state, "600519.SH", tmp_path, settings={"version": "0.7.0", "use_llm": False}, html=True)
    assert out_md.is_file()
    assert (tmp_path / "trade_signal.json").is_file()
    html_text = (tmp_path / "complete_report.html").read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html_text
    assert "default-src 'none'" in html_text
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text

    # 阻断信号渲染检查
    sig_no = _sample_signal(action=TradeAction.NO_TRADE)
    html_no = render_report("600519.SH", {"trade_date": "2026-09-30", "trade_signal": sig_no}, settings={})
    assert "NO_TRADE" in html_no
    assert "event_risk_check: UNAVAILABLE" in html_no


@pytest.mark.unit
def test_backtest_report_markdown_and_html_with_trades_and_zero_trades(tmp_path):
    rec = TradeRecord(
        ticker="600519.SH",
        signal_date="2026-01-10",
        entry_date="2026-01-11",
        exit_date="2026-01-20",
        shares_entered=200,
        shares_exited=200,
        entry_price=1501.5,
        exit_price=1620.0,
        gross_pnl=23700.0,
        net_pnl=23400.0,
        total_fees=300.0,
        return_pct=0.0779,
        r_multiple=1.95,
        holding_days=7,
        exit_reason="TP1_TP2",
        setup_type="PULLBACK",
        tp1_executed=True,
    )
    rep = BacktestReport(
        ticker="600519.SH",
        index_symbol="000300.SH",
        start_date="2026-01-01",
        end_date="2026-09-30",
        initial_capital=1_000_000.0,
        final_equity=1_023_400.0,
        total_return=0.0234,
        annualized_return=0.031,
        benchmark_return=0.012,
        excess_return=0.0114,
        max_drawdown=0.015,
        sharpe_ratio=1.25,
        total_trades=1,
        winning_trades=1,
        losing_trades=0,
        win_rate=1.0,
        avg_win=23400.0,
        avg_loss=None,
        payoff_ratio=None,
        profit_factor=None,
        expectancy=23400.0,
        total_fees=300.0,
        trading_days=180,
        low_sample_warning=True,
        survivorship_bias_warning=True,
        warnings=["low_sample_warning: total_trades < 15"],
        trades=[rec],
    )
    md = render_backtest_report_markdown(rep)
    assert "600519.SH" in md
    assert "TP1_TP2" in md
    assert "low_sample_warning" in md
    assert "N/A" in md

    html = render_backtest_html(rep)
    assert "Content-Security-Policy" in html
    assert "TP1_TP2" in html

    saved = write_backtest_report(rep, tmp_path / "bt", html=True)
    assert saved.is_file()
    assert (tmp_path / "bt" / "backtest_report.html").is_file()
    assert (tmp_path / "bt" / "backtest_report.json").is_file()
