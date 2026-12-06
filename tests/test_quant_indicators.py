"""Unit tests for pure-Pandas causal quantitative indicators (Ticket 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradingagents.quant.indicators import compute_indicators


def _synthetic_dual_and_index(
    n_days: int = 160,
    *,
    adj_factor: float = 1.0,
    drop_slice: slice | None = None,
    split_at: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2026-01-05", periods=n_days)
    rng = np.random.default_rng(42)

    idx_rets = 0.0005 + rng.normal(0.0, 0.008, size=n_days)
    idx_close = 3800.0 * np.cumprod(1.0 + idx_rets)
    idx_open = idx_close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
    idx_high = np.maximum(idx_open, idx_close) * (1.0 + np.abs(rng.normal(0.0, 0.005, size=n_days)))
    idx_low = np.minimum(idx_open, idx_close) * (1.0 - np.abs(rng.normal(0.0, 0.005, size=n_days)))
    index_df = pd.DataFrame({
        "Date": dates,
        "Open": idx_open,
        "High": idx_high,
        "Low": idx_low,
        "Close": idx_close,
        "Volume": np.full(n_days, 1e9),
        "Amount": np.full(n_days, 3e11),
    })

    stk_rets = 0.0012 + rng.normal(0.0, 0.015, size=n_days)
    hfq_close = 100.0 * np.cumprod(1.0 + stk_rets)
    hfq_open = hfq_close * (1.0 + rng.normal(0.0, 0.005, size=n_days))
    hfq_high = np.maximum(hfq_open, hfq_close) * (1.0 + 0.01 + np.abs(rng.normal(0.0, 0.005, size=n_days)))
    hfq_low = np.minimum(hfq_open, hfq_close) * (1.0 - 0.01 - np.abs(rng.normal(0.0, 0.005, size=n_days)))

    factors = np.full(n_days, adj_factor, dtype=float)
    if split_at is not None:
        factors[split_at:] = adj_factor * 2.0

    raw_close = hfq_close / factors
    raw_open = hfq_open / factors
    raw_high = hfq_high / factors
    raw_low = hfq_low / factors
    volume = np.full(n_days, 5_000_000.0) + rng.uniform(0, 2_000_000.0, size=n_days)
    amount = raw_close * volume

    stock_df = pd.DataFrame({
        "Date": dates,
        "Open": raw_open,
        "High": raw_high,
        "Low": raw_low,
        "Close": raw_close,
        "Volume": volume,
        "Amount": amount,
        "HfqOpen": hfq_open,
        "HfqHigh": hfq_high,
        "HfqLow": hfq_low,
        "HfqClose": hfq_close,
        "AdjFactor": factors,
    })
    if drop_slice is not None:
        keep_mask = np.ones(n_days, dtype=bool)
        keep_mask[drop_slice] = False
        stock_df = stock_df.loc[keep_mask].reset_index(drop=True)
    return stock_df, index_df


@pytest.mark.unit
def test_compute_indicators_outputs_expected_columns_and_uses_hfq_not_raw():
    stock_df, index_df = _synthetic_dual_and_index(120, adj_factor=1.5, split_at=80)
    out = compute_indicators(stock_df, index_df)

    expected_cols = {
        "MA10", "MA20", "MA60", "MA20_slope_5d",
        "EMA10", "EMA20", "ATR14", "ADX14", "RSI14",
        "BOLL_MID", "BOLL_UPPER", "BOLL_LOWER",
        "VOL_MA5", "VOL_MA20", "VOLUME_RATIO_20", "AVG_TURNOVER_20D",
        "RS20", "RS60", "VOL_PCT_20D",
        "IndexClose", "IndexMA20", "IndexMA60", "IndexMA20_slope_5d", "IndexADX14",
    }
    assert expected_cols.issubset(out.columns)

    # 即使 raw 价格在 split_at=80 处因分红除权腰斩，MA20 仍严格基于平滑的 HfqClose 计算
    expected_ma20_last = stock_df["HfqClose"].iloc[-20:].mean()
    assert out["MA20"].iloc[-1] == pytest.approx(expected_ma20_last)
    # 20 日均成交额必须基于 raw Amount
    expected_turnover_last = stock_df["Amount"].iloc[-20:].mean()
    assert out["AVG_TURNOVER_20D"].iloc[-1] == pytest.approx(expected_turnover_last)
    # 布林带关系
    valid = out["BOLL_MID"].notna()
    assert (out.loc[valid, "BOLL_UPPER"] >= out.loc[valid, "BOLL_MID"]).all()
    assert (out.loc[valid, "BOLL_MID"] >= out.loc[valid, "BOLL_LOWER"]).all()
    # 波动率分位范围 [0, 1]
    vp = out["VOL_PCT_20D"].dropna()
    assert ((vp >= 0.0) & (vp <= 1.0)).all()


@pytest.mark.unit
@pytest.mark.parametrize("truncate_n", [1, 10, 35])
def test_no_lookahead_iron_law_with_suspension_gap(truncate_n):
    # 在第 70~75 个交易日模拟个股停牌缺口，大盘指数正常交易
    stock_df, index_df = _synthetic_dual_and_index(160, drop_slice=slice(70, 76))
    full_ind = compute_indicators(stock_df, index_df)

    cutoff_date = stock_df["Date"].iloc[-1 - truncate_n]
    trunc_stock = stock_df.iloc[:-truncate_n].reset_index(drop=True)
    trunc_index = index_df[index_df["Date"] <= cutoff_date].reset_index(drop=True)
    trunc_ind = compute_indicators(trunc_stock, trunc_index)

    hist_from_full = full_ind.iloc[: len(trunc_ind)].reset_index(drop=True)
    pd.testing.assert_frame_equal(hist_from_full, trunc_ind, rtol=0.0, atol=0.0)


@pytest.mark.unit
def test_rs20_aligns_calendar_across_suspension_gap_without_bfill():
    # 构造 30 个大盘交易日；个股在第 10..14 日停牌（5天缺口）
    dates = pd.bdate_range("2026-01-05", periods=30)
    idx_closes = np.linspace(1000.0, 1290.0, 30)  # 每天涨 10 点
    index_df = pd.DataFrame({
        "Date": dates,
        "Open": idx_closes,
        "High": idx_closes + 5,
        "Low": idx_closes - 5,
        "Close": idx_closes,
        "Volume": np.full(30, 1e9),
        "Amount": np.full(30, 1e11),
    })

    # 个股去掉第 10..14 天，剩 25 行
    keep = [i for i in range(30) if not (10 <= i <= 14)]
    stk_dates = dates[keep]
    stk_closes = np.linspace(10.0, 14.8, len(stk_dates))
    stock_df = pd.DataFrame({
        "Date": stk_dates,
        "Open": stk_closes,
        "High": stk_closes + 0.1,
        "Low": stk_closes - 0.1,
        "Close": stk_closes,
        "Volume": np.full(len(stk_dates), 1e6),
        "Amount": stk_closes * 1e6,
        "HfqOpen": stk_closes,
        "HfqHigh": stk_closes + 0.1,
        "HfqLow": stk_closes - 0.1,
        "HfqClose": stk_closes,
        "AdjFactor": np.ones(len(stk_dates)),
    })

    out = compute_indicators(stock_df, index_df)
    # 在第 24 行（最后一行），20 个个股交易日前对应的是 stock_df 第 4 行（date = dates[4]）
    # 大盘收益应严格按 [dates[4], dates[29]] 计算，而不是按 index_df 第 29-20=9 行计算！
    d_now = stk_dates[-1]
    d_prev20 = stk_dates[-21]
    idx_now = index_df.loc[index_df["Date"] == d_now, "Close"].iloc[0]
    idx_prev20 = index_df.loc[index_df["Date"] == d_prev20, "Close"].iloc[0]
    expected_rs20 = (stk_closes[-1] / stk_closes[-21] - 1.0) - (idx_now / idx_prev20 - 1.0)
    assert out["RS20"].iloc[-1] == pytest.approx(expected_rs20)
