"""Integration tests for Ticket 6B: scan, plans/swap, analysis/llm-event, estimate-stops, and backtest APIs."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tradingagents.platform.analysis_service import AnalysisService
from tradingagents.platform.db import migrate_db
from tradingagents.platform.scanner import EODScanner
from tradingagents.platform.web.app import create_app
from tradingagents.quant.models import MarketRegime, QuantSignalDraft


def _make_frames(n_days: int = 100, *, raw_close: float = 20.0, end_date: str = "2026-12-07"):
    dates = pd.bdate_range(end=end_date, periods=n_days)
    idx_close = 3500.0 * (1.001 ** np.arange(n_days))
    index_df = pd.DataFrame(
        {
            "Date": dates,
            "Open": idx_close * 0.998,
            "High": idx_close * 1.005,
            "Low": idx_close * 0.995,
            "Close": idx_close,
            "Volume": np.full(n_days, 1e9),
            "Amount": np.full(n_days, 3e11),
        }
    )
    closes = raw_close * (1.001 ** np.arange(n_days))
    vol = np.full(n_days, 5_000_000.0)
    stock_df = pd.DataFrame(
        {
            "Date": dates,
            "Open": closes * 0.995,
            "High": closes * 1.012,
            "Low": closes * 0.990,
            "Close": closes,
            "Volume": vol,
            "Amount": closes * vol,
            "HfqOpen": closes * 0.995,
            "HfqHigh": closes * 1.012,
            "HfqLow": closes * 0.990,
            "HfqClose": closes,
            "AdjFactor": np.ones(n_days),
        }
    )
    return stock_df, index_df


def _draft_buy(ticker: str, trade_date: str, score: float, price: float = 20.0) -> QuantSignalDraft:
    return QuantSignalDraft(
        ticker=ticker,
        trade_date=trade_date,
        stock_regime=MarketRegime.BULL_TREND,
        market_regime=MarketRegime.BULL_TREND,
        index_symbol="000300.SH",
        setup_type="PULLBACK",
        has_setup=True,
        raw_open=price,
        raw_high=price * 1.01,
        raw_low=price * 0.99,
        raw_close=price,
        prev_raw_close=price,
        adj_factor=1.0,
        entry_ref=price,
        entry_upper=round(price * 1.03, 2),
        stop_loss=round(price - 0.2, 2),
        stop_distance=0.2,
        stop_distance_valid=True,
        tp1=round(price + 1.0, 2),
        tp2=round(price + 1.75, 2),
        rr_ratio=2.0,
        atr14_hfq=0.5,
        atr14_raw=0.5,
        adx14=25.0,
        rsi14=55.0,
        bias_ma20=0.02,
        volume_ratio_20=1.2,
        avg_turnover_20d=120_000_000.0,
        rs20=0.05,
        rs60=0.08,
        available_bars=100,
        score=score,
    )


@pytest.mark.unit
def test_strategy_apis_scan_plans_swap_analysis_llm_estimate_and_backtest(tmp_path):
    stock_df, index_df = _make_frames()
    scores = {"600519.SH": 90.0, "300750.SZ": 80.0, "688981.SH": 70.0}
    prices = {"600519.SH": 20.0, "300750.SZ": 15.0, "688981.SH": 300.0}

    def scanner_factory(paths, use_llm: bool):
        return EODScanner(
            paths.db_path,
            cache_dir=paths.market_cache_dir,
            dual_ohlcv_loader=lambda sym, s, e, cache_dir=None: stock_df,
            index_ohlcv_loader=lambda idx, s, e, cache_dir=None: index_df,
            announcements_fetcher=lambda sym, s, e: [
                {
                    "announcement_id": f"{sym}-1",
                    "title": "关于签署日常经营重大合同的公告",
                    "published_at": "2026-12-06 18:00:00",
                    "published_date": "2026-12-06",
                    "link": "https://cninfo.example/1",
                }
            ],
            profile_loader=lambda sym: {"symbol": sym, "company_name": sym, "industry": "UNKNOWN", "is_st": False},
            quant_evaluator=lambda ind_df, index_df=None, *, ticker, index_symbol, trade_date=None, **kw: _draft_buy(
                ticker, trade_date or "2026-12-07", scores.get(ticker, 50.0), prices.get(ticker, 20.0)
            ),
        )

    class GoodLLM:
        def with_structured_output(self, schema):
            return SimpleNamespace(
                invoke=lambda p: {"event_risk_level": "LOW", "catalyst_score": 1, "summary": "合同利好"}
            )

    def analysis_factory(paths):
        return AnalysisService(
            paths.db_path,
            cache_dir=paths.market_cache_dir,
            dual_ohlcv_loader=lambda sym, s, e, cache_dir=None: stock_df,
            index_ohlcv_loader=lambda idx, s, e, cache_dir=None: index_df,
            announcements_fetcher=lambda sym, s, e: [
                {
                    "announcement_id": f"{sym}-1",
                    "title": "关于签署日常经营重大合同的公告",
                    "published_at": "2026-12-06 18:00:00",
                    "published_date": "2026-12-06",
                    "link": "https://cninfo.example/1",
                }
            ],
            profile_loader=lambda sym: {"symbol": sym, "company_name": sym, "industry": "白酒", "is_st": False},
            llm_provider=lambda: (GoodLLM(), "test-llm"),
        )

    app = create_app(
        data_dir=tmp_path / "platform",
        static_dir=tmp_path / "no_dist",
        scanner_factory=scanner_factory,
        analysis_service_factory=analysis_factory,
        backtest_data_loader=lambda sym, start, end, cache_dir=None: (stock_df, index_df),
    )

    with TestClient(app) as client:
        assert client.post(
            "/api/v1/account/init",
            json={
                "initial_cash": "25000.00",
                "trade_date": "2026-12-01",
                "portfolio_risk": {
                    "max_total_position_pct": 0.80,
                    "max_single_position_pct": 0.80,
                    "max_industry_pct": 0.80,
                    "max_portfolio_risk_pct": 0.20,
                },
            },
        ).status_code == 201
        for sym, ind in (("600519.SH", "白酒"), ("300750.SZ", "电池"), ("688981.SH", "半导体")):
            assert client.post("/api/v1/watchlist", json={"ticker": sym, "industry": ind}).status_code == 201

        # 1. Run scan (sync route)
        r_scan = client.post("/api/v1/scans/run", json={"trade_date": "2026-12-07", "use_llm": False})
        assert r_scan.status_code == 200, r_scan.text
        scan_body = r_scan.json()
        assert scan_body["status"] == "COMPLETED"
        scan_id = scan_body["id"]
        assert client.get("/api/v1/scans").status_code == 200
        assert client.get(f"/api/v1/scans/{scan_id}").json()["id"] == scan_id

        # 2. Plans & Swap (valid swap + rejected over-budget swap)
        plans = client.get("/api/v1/plans").json()
        by_ticker = {p["ticker"]: p for p in plans}
        assert by_ticker["600519.SH"]["status"] == "ACTIVE"
        assert by_ticker["300750.SZ"]["status"] == "BUDGET_BLOCKED"
        assert by_ticker["688981.SH"]["status"] == "BUDGET_BLOCKED"

        r_swap_ok = client.post(
            "/api/v1/plans/swap",
            json={
                "target_plan_id": by_ticker["300750.SZ"]["id"],
                "source_plan_id": by_ticker["600519.SH"]["id"],
            },
        )
        assert r_swap_ok.status_code == 200, r_swap_ok.text
        assert r_swap_ok.json()["activated"]["status"] == "ACTIVE"
        assert r_swap_ok.json()["cancelled"]["status"] == "CANCELLED"

        # 688981.SH @ 300 * 100 = 30000 > 25000 cash -> 409/422 with reason
        r_swap_fail = client.post(
            "/api/v1/plans/swap",
            json={
                "target_plan_id": by_ticker["688981.SH"]["id"],
                "source_plan_id": by_ticker["300750.SZ"]["id"],
            },
        )
        assert r_swap_fail.status_code in (409, 422)
        assert "insufficient" in r_swap_fail.json()["detail"].lower() or "max_" in r_swap_fail.json()["detail"].lower()

        # Cancel active plan
        r_cancel = client.post(
            f"/api/v1/plans/{by_ticker['300750.SZ']['id']}/cancel",
            json={"reason": "手工取消"},
        )
        assert r_cancel.status_code == 200
        assert r_cancel.json()["status"] == "CANCELLED"

        # 3. Stock analysis & manual LLM screening
        r_ana = client.get("/api/v1/analysis/600519.SH", params={"trade_date": "2026-12-07"})
        assert r_ana.status_code == 200, r_ana.text
        ana = r_ana.json()
        assert len(ana["candles"]) > 50
        assert len(ana["risk_checks"]) == 8
        assert len(ana["announcements"]) >= 1
        assert ana["capital_assumption"] == 100_000
        assert ana["bar_date"] == "2026-12-07"

        low_capital = client.get(
            "/api/v1/analysis/600519.SH",
            params={"trade_date": "2026-12-07", "capital": 1000},
        )
        assert low_capital.status_code == 200, low_capital.text
        assert low_capital.json()["capital_assumption"] == 1000
        sizing = next(
            c for c in low_capital.json()["risk_checks"]
            if c["rule"] == "position_sizing_check"
        )
        assert sizing["passed"] is False
        assert client.get(
            "/api/v1/analysis/600519.SH", params={"capital": 0}
        ).status_code == 422

        historical = client.get(
            "/api/v1/analysis/600519.SH", params={"trade_date": "2026-12-05"}
        )
        assert historical.status_code == 200, historical.text
        assert historical.json()["bar_date"] == "2026-12-04"
        assert historical.json()["latest_signal"]["trade_date"] == "2026-12-04"
        assert historical.json()["announcements"] == []

        r_llm = client.post("/api/v1/analysis/600519.SH/llm-event", json={"trade_date": "2026-12-07"})
        assert r_llm.status_code == 200, r_llm.text
        assert r_llm.json()["used_llm"] is True
        assert r_llm.json()["event_risk_level"] == "LOW"

        # 4. Estimate stops (success)
        r_est = client.post(
            "/api/v1/executions/estimate-stops",
            json={"ticker": "600519.SH", "trade_date": "2026-12-07", "entry_price": 22.0},
        )
        assert r_est.status_code == 200, r_est.text
        assert r_est.json()["stop_loss"] < 22.0 < r_est.json()["tp1"] < r_est.json()["tp2"]

        # 5. Backtest route (sync def)
        start_d = stock_df["Date"].iloc[-20].strftime("%Y-%m-%d")
        end_d = stock_df["Date"].iloc[-1].strftime("%Y-%m-%d")
        r_bt = client.post(
            "/api/v1/backtest/run",
            json={"ticker": "600519", "start_date": start_d, "end_date": end_d, "initial_capital": 100000.0},
        )
        assert r_bt.status_code == 200, r_bt.text
        assert r_bt.json()["ticker"] == "600519.SH"
        assert len(r_bt.json()["equity_curve"]) == 20


@pytest.mark.unit
def test_estimate_stops_returns_503_when_market_data_unavailable(tmp_path):
    def broken_analysis_factory(paths):
        return AnalysisService(
            paths.db_path,
            cache_dir=paths.market_cache_dir,
            dual_ohlcv_loader=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("AKShare offline")),
        )

    app = create_app(
        data_dir=tmp_path / "platform_503",
        static_dir=tmp_path / "no_dist",
        analysis_service_factory=broken_analysis_factory,
    )
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/executions/estimate-stops",
            json={"ticker": "600519.SH", "trade_date": "2026-12-07", "entry_price": 20.0},
        )
        assert r.status_code == 503
        assert "AKShare offline" in r.json()["detail"]


@pytest.mark.unit
def test_stock_analysis_uses_supplied_capital_and_latest_available_bar(tmp_path):
    stock_df, index_df = _make_frames()
    db_path = tmp_path / "analysis.db"
    migrate_db(db_path)
    service = AnalysisService(
        db_path,
        dual_ohlcv_loader=lambda *args, **kwargs: stock_df,
        index_ohlcv_loader=lambda *args, **kwargs: index_df,
        announcements_fetcher=lambda *args: [
            {
                "announcement_id": "future-announcement",
                "title": "未来公告",
                "published_at": "2026-12-06 18:00:00",
                "published_date": "2026-12-06",
            }
        ],
        profile_loader=lambda sym: {"company_name": "贵州茅台", "is_st": False},
    )

    result = service.get_stock_analysis("600519.SH", trade_date="2026-12-05", capital=1000)
    assert result["trade_date"] == "2026-12-05"
    assert result["bar_date"] == "2026-12-04"
    assert result["latest_signal"]["trade_date"] == "2026-12-04"
    assert result["capital_assumption"] == 1000
    assert result["announcements"] == []
    sizing = next(c for c in result["risk_checks"] if c["rule"] == "position_sizing_check")
    assert sizing["passed"] is False

    with pytest.raises(ValueError, match="capital must"):
        service.get_stock_analysis("600519.SH", capital=0)
