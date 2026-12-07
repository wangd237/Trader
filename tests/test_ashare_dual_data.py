"""Offline unit tests for A-share dual-track OHLCV, index, cache, and announcements (Ticket 2)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.vendors import ashare


def _make_tx_bars(
    dates: list[str],
    closes: list[float],
    volumes: list[float],
    amounts: list[float],
    *,
    scale: float = 1.0,
) -> pd.DataFrame:
    rows = []
    for d, c, v, a in zip(dates, closes, volumes, amounts, strict=True):
        p = c * scale
        rows.append({
            "date": d,
            "open": p * 0.99,
            "high": p * 1.02,
            "low": p * 0.98,
            "close": p,
            "volume": v,
            "amount": a,
        })
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_load_dual_ohlcv_aligns_raw_and_hfq_and_skips_sz000_check_on_hfq(monkeypatch):
    # sz000 股：raw close=10, volume=100_000 (lots -> 10_000_000 shares), amount=100_000_000
    # hfq close=120 (12x factor), while amount/volume remain raw!
    # If sz000 ratio check ran on hfq, 100_000_000 / 100_000 / 120 = 8.33 would crash.
    dates_raw = ["2026-09-28", "2026-09-29", "2026-09-30"]
    dates_hfq = ["2026-09-28", "2026-09-30"]  # 2026-09-29 missing in hfq -> inner align

    def fake_hist_tx(symbol, start_date, end_date, adjust="", timeout=15):
        if adjust == "":
            return _make_tx_bars(
                dates_raw, [10.0, 10.5, 11.0], [100_000, 100_000, 100_000], [100_000_000, 105_000_000, 110_000_000]
            )
        if adjust == "hfq":
            return _make_tx_bars(
                dates_hfq, [10.0, 11.0], [100_000, 100_000], [100_000_000, 110_000_000], scale=12.0
            )
        raise AssertionError(f"unexpected adjust={adjust}")

    monkeypatch.setattr(ashare, "_ak", lambda: SimpleNamespace(stock_zh_a_hist_tx=fake_hist_tx))

    df = ashare.load_dual_ohlcv("000001.SZ", "2026-09-28", "2026-09-30")
    assert list(df.columns) == [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Amount",
        "HfqOpen",
        "HfqHigh",
        "HfqLow",
        "HfqClose",
        "AdjFactor",
    ]
    assert len(df) == 2
    assert df["Date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-09-28", "2026-09-30"]
    # sz000 单位由手转为股
    assert df["Volume"].tolist() == [10_000_000, 10_000_000]
    assert df["Close"].tolist() == [10.0, 11.0]
    assert df["HfqClose"].tolist() == [120.0, 132.0]
    assert df["AdjFactor"].tolist() == pytest.approx([12.0, 12.0])


@pytest.mark.unit
@pytest.mark.parametrize("bad_hfq", [0.0, -5.0, float("nan")])
def test_load_dual_ohlcv_fails_fast_on_invalid_adj_factor(monkeypatch, bad_hfq):
    def fake_hist_tx(symbol, start_date, end_date, adjust="", timeout=15):
        c = 10.0 if adjust == "" else bad_hfq
        return pd.DataFrame([
            {"date": "2026-09-30", "open": 10.0, "high": 10.2, "low": 9.8, "close": c, "volume": 1_000_000, "amount": 10_000_000}
        ])

    monkeypatch.setattr(ashare, "_ak", lambda: SimpleNamespace(stock_zh_a_hist_tx=fake_hist_tx))

    with pytest.raises((ValueError, NoMarketDataError)):
        ashare.load_dual_ohlcv("600519.SH", "2026-09-01", "2026-09-30")


@pytest.mark.unit
def test_resolve_index_for_ashare_and_load_index_ohlcv(monkeypatch):
    assert ashare.resolve_index_for_ashare("600519.SH") == "000300.SH"
    assert ashare.resolve_index_for_ashare("000001.SZ") == "000300.SH"
    assert ashare.resolve_index_for_ashare("300750.SZ") == "399006.SZ"
    assert ashare.resolve_index_for_ashare("301269.SZ") == "399006.SZ"
    assert ashare.resolve_index_for_ashare("688981.SH") == "000688.SH"
    assert ashare.resolve_index_for_ashare("830799.BJ") == "000001.SH"

    with pytest.raises(ValueError):
        ashare.resolve_index_for_ashare("AAPL")

    # AKShare stock_zh_index_daily_tx returns date, open, close, high, low, amount (no volume column)
    raw_index = pd.DataFrame([
        {"date": "2026-09-29", "open": 3900.0, "close": 3920.0, "high": 3930.0, "low": 3890.0, "amount": 250000.0},
        {"date": "2026-09-30", "open": 3925.0, "close": 3950.0, "high": 3960.0, "low": 3915.0, "amount": 280000.0},
    ])
    monkeypatch.setattr(
        ashare, "_ak",
        lambda: SimpleNamespace(stock_zh_index_daily_tx=lambda **kwargs: raw_index),
    )

    idx_df = ashare.load_index_ohlcv("000300.SH", "2026-09-01", "2026-09-30")
    assert list(idx_df.columns) == ["Date", "Open", "High", "Low", "Close", "Volume", "Amount"]
    assert len(idx_df) == 2
    assert idx_df["Close"].tolist() == [3920.0, 3950.0]

    # 源故障必须抛错而非返回假数据
    def broken(**kwargs):
        raise ConnectionError("network down")

    monkeypatch.setattr(ashare, "_ak", lambda: SimpleNamespace(stock_zh_index_daily_tx=broken))
    with pytest.raises(VendorUnavailableError):
        ashare.load_index_ohlcv("000300.SH", "2026-09-01", "2026-09-30")


@pytest.mark.unit
def test_dual_and_index_local_cache_hit_and_invalidation(tmp_path, monkeypatch):
    calls = []

    def fake_hist_tx(symbol, start_date, end_date, adjust="", timeout=15):
        calls.append((symbol, adjust))
        scale = 1.0 if adjust == "" else 2.0
        return _make_tx_bars(
            ["2026-09-29", "2026-09-30"], [10.0, 11.0], [1_000_000, 1_200_000], [10_000_000, 13_200_000], scale=scale
        )

    monkeypatch.setattr(ashare, "_ak", lambda: SimpleNamespace(stock_zh_a_hist_tx=fake_hist_tx))
    monkeypatch.setattr(ashare.pd.Timestamp, "today", staticmethod(lambda: pd.Timestamp("2026-10-05 10:00:00")))

    # 1. 首次写入缓存
    df1 = ashare.load_dual_ohlcv("600519.SH", "2026-09-29", "2026-09-30", cache_dir=tmp_path)
    assert len(calls) == 2
    assert len(list(tmp_path.glob("*.csv"))) == 1
    assert len(list(tmp_path.glob("*.meta.json"))) == 1

    # 2. 命中历史缓存（不应再次请求 AKShare）
    monkeypatch.setattr(
        ashare, "_ak",
        lambda: SimpleNamespace(stock_zh_a_hist_tx=lambda **kw: (_ for _ in ()).throw(AssertionError("should hit cache"))),
    )
    df2 = ashare.load_dual_ohlcv("600519.SH", "2026-09-29", "2026-09-30", cache_dir=tmp_path)
    pd.testing.assert_frame_equal(df1, df2)

    # 3. 同一天实时缓存超过 TTL 后应失效重拉
    calls.clear()
    monkeypatch.setattr(ashare, "_ak", lambda: SimpleNamespace(stock_zh_a_hist_tx=fake_hist_tx))
    monkeypatch.setattr(ashare.pd.Timestamp, "today", staticmethod(lambda: pd.Timestamp("2026-09-30 14:00:00")))
    ashare.load_dual_ohlcv("600519.SH", "2026-09-29", "2026-09-30", cache_dir=tmp_path)
    assert len(calls) == 2

    # 过期时间设为 20 分钟后（> 900s），应触发重拉
    meta_path = next(tmp_path.glob("*.meta.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["cached_at"] = "2026-09-30 13:30:00"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    calls.clear()
    ashare.load_dual_ohlcv("600519.SH", "2026-09-29", "2026-09-30", cache_dir=tmp_path)
    assert len(calls) == 2

    # 4. 损坏的缓存文件应自动失效并重拉
    csv_path = next(tmp_path.glob("*.csv"))
    csv_path.write_text("bad,csv\n1,2\n", encoding="utf-8")
    calls.clear()
    df3 = ashare.load_dual_ohlcv("600519.SH", "2026-09-29", "2026-09-30", cache_dir=tmp_path)
    assert len(calls) == 2
    assert len(df3) == 2

    # 5. 大盘指数本地缓存命中
    idx_calls = []
    raw_idx = pd.DataFrame([
        {"date": "2026-09-29", "open": 3900.0, "close": 3920.0, "high": 3930.0, "low": 3890.0, "amount": 250000.0},
        {"date": "2026-09-30", "open": 3925.0, "close": 3950.0, "high": 3960.0, "low": 3915.0, "amount": 280000.0},
    ])
    monkeypatch.setattr(
        ashare, "_ak",
        lambda: SimpleNamespace(stock_zh_index_daily_tx=lambda **kw: idx_calls.append(1) or raw_idx),
    )
    monkeypatch.setattr(ashare.pd.Timestamp, "today", staticmethod(lambda: pd.Timestamp("2026-10-05 10:00:00")))
    idx1 = ashare.load_index_ohlcv("000300.SH", "2026-09-29", "2026-09-30", cache_dir=tmp_path)
    idx2 = ashare.load_index_ohlcv("000300.SH", "2026-09-29", "2026-09-30", cache_dir=tmp_path)
    assert len(idx_calls) == 1
    pd.testing.assert_frame_equal(idx1, idx2)


@pytest.mark.unit
def test_load_announcements_strict_cutoff_no_pdf_and_error_propagation(monkeypatch):
    df = pd.DataFrame([
        {
            "代码": "600519",
            "公告标题": "2026年第三季度报告",
            "公告时间": "2026-09-30 23:59:59",
            "公告链接": "http://example.com/1",
        },
        {
            "代码": "600519",
            "公告标题": "次日零点未来公告",
            "公告时间": "2026-10-01 00:00:00",
            "公告链接": "http://example.com/2",
        },
        {
            "代码": "600519",
            "公告标题": "早于窗口的旧公告",
            "公告时间": "2026-09-15 18:00:00",
            "公告链接": "http://example.com/0",
        },
    ])
    monkeypatch.setattr(
        ashare, "_ak",
        lambda: SimpleNamespace(stock_zh_a_disclosure_report_cninfo=lambda **kwargs: df),
    )
    monkeypatch.setattr(
        ashare, "_pdf_text_from_announcement",
        lambda link: (_ for _ in ()).throw(AssertionError("load_announcements must not fetch PDFs")),
    )

    items = ashare.load_announcements("600519.SH", "2026-09-16", "2026-09-30")
    assert len(items) == 1
    assert items[0]["title"] == "2026年第三季度报告"
    assert items[0]["published_date"] == "2026-09-30"

    # 空公告返回 []
    monkeypatch.setattr(
        ashare, "_ak",
        lambda: SimpleNamespace(stock_zh_a_disclosure_report_cninfo=lambda **kwargs: pd.DataFrame()),
    )
    assert ashare.load_announcements("600519.SH", "2026-09-16", "2026-09-30") == []

    # 源失败必须抛错供上层 Fail-Closed
    def fail_cninfo(**kwargs):
        raise TimeoutError("CNINFO timeout")

    monkeypatch.setattr(ashare, "_ak", lambda: SimpleNamespace(stock_zh_a_disclosure_report_cninfo=fail_cninfo))
    with pytest.raises(VendorUnavailableError):
        ashare.load_announcements("600519.SH", "2026-09-16", "2026-09-30")


@pytest.mark.unit
def test_load_security_profile_detects_st(monkeypatch):
    monkeypatch.setattr(ashare, "company_identity", lambda sym: {"company_name": "*ST康美", "industry": "医药"})
    prof = ashare.load_security_profile("600518.SH")
    assert prof["is_st"] is True
    assert prof["company_name"] == "*ST康美"

    monkeypatch.setattr(ashare, "company_identity", lambda sym: {"company_name": "贵州茅台", "industry": "白酒"})
    prof2 = ashare.load_security_profile("600519.SH")
    assert prof2["is_st"] is False


@pytest.mark.unit
def test_load_dual_ohlcv_fails_fast_on_missing_amount_or_invalid_ohlc(tmp_path, monkeypatch):
    dates = pd.to_datetime(["2026-01-05", "2026-01-06"])
    raw_no_amount = pd.DataFrame({
        "Date": dates,
        "Open": [10.0, 10.2],
        "High": [10.3, 10.5],
        "Low": [9.9, 10.1],
        "Close": [10.1, 10.4],
        "Volume": [1000.0, 1200.0],
    })
    hfq_ok = pd.DataFrame({
        "Date": dates,
        "Open": [20.0, 20.4],
        "High": [20.6, 21.0],
        "Low": [19.8, 20.2],
        "Close": [20.2, 20.8],
        "Volume": [1000.0, 1200.0],
    })
    monkeypatch.setattr(
        ashare,
        "_price_frame",
        lambda sym, s, e, adjust="", **kw: raw_no_amount if adjust == "" else hfq_ok,
    )
    with pytest.raises(ValueError, match="Amount"):
        ashare.load_dual_ohlcv("600519.SH", "2026-01-05", "2026-01-06", cache_dir=tmp_path)

    raw_bad_low = raw_no_amount.assign(Amount=[1e5, 1e5], Low=[0.0, 10.1])
    monkeypatch.setattr(
        ashare,
        "_price_frame",
        lambda sym, s, e, adjust="", **kw: raw_bad_low if adjust == "" else hfq_ok,
    )
    with pytest.raises(ValueError, match="Invalid OHLC"):
        ashare.load_dual_ohlcv("600519.SH", "2026-01-05", "2026-01-06", cache_dir=tmp_path)
