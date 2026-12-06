"""Unit tests for regime classification and composite signal engine (Ticket 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradingagents.quant.models import MarketRegime, StrategyConfig
from tradingagents.quant.signal_engine import classify_regime, evaluate_quant_signal


def _make_trend_frames(
    n_days: int = 100,
    *,
    adj_factor: float = 2.0,
    daily_stock_ret: float = 0.004,
    daily_index_ret: float = 0.001,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2026-01-05", periods=n_days)
    idx_close = 3500.0 * ((1.0 + daily_index_ret) ** np.arange(n_days))
    index_df = pd.DataFrame({
        "Date": dates,
        "Open": idx_close * 0.998,
        "High": idx_close * 1.006,
        "Low": idx_close * 0.994,
        "Close": idx_close,
        "Volume": np.full(n_days, 1e9),
        "Amount": np.full(n_days, 3e11),
    })

    hfq_close = 20.0 * ((1.0 + daily_stock_ret) ** np.arange(n_days))
    hfq_open = hfq_close * 0.995
    hfq_high = hfq_close * 1.012
    hfq_low = hfq_close * 0.990
    raw_close = hfq_close / adj_factor
    volume = np.full(n_days, 5_000_000.0)
    stock_df = pd.DataFrame({
        "Date": dates,
        "Open": hfq_open / adj_factor,
        "High": hfq_high / adj_factor,
        "Low": hfq_low / adj_factor,
        "Close": raw_close,
        "Volume": volume,
        "Amount": raw_close * volume,
        "HfqOpen": hfq_open,
        "HfqHigh": hfq_high,
        "HfqLow": hfq_low,
        "HfqClose": hfq_close,
        "AdjFactor": np.full(n_days, adj_factor),
    })
    return stock_df, index_df


@pytest.mark.unit
def test_classify_regime_covers_all_three_states():
    assert classify_regime(110.0, 105.0, 100.0, 1.5, 22.0) == MarketRegime.BULL_TREND
    # Close < MA60 and MA20 < MA60 -> BEAR_TREND
    assert classify_regime(90.0, 95.0, 100.0, -0.5, 15.0) == MarketRegime.BEAR_TREND
    # Close < MA20 and slope < 0 and ADX >= 20 -> BEAR_TREND even if above MA60
    assert classify_regime(102.0, 105.0, 98.0, -0.8, 25.0) == MarketRegime.BEAR_TREND
    # Otherwise RANGE (including weak ADX or NaN warmup)
    assert classify_regime(110.0, 105.0, 100.0, 1.0, 14.0) == MarketRegime.RANGE
    assert classify_regime(110.0, 105.0, float("nan"), float("nan"), 20.0) == MarketRegime.RANGE


@pytest.mark.unit
def test_setup_a_pullback_trigger_and_hfq_to_raw_mapping():
    stock_df, index_df = _make_trend_frames(100, adj_factor=2.0, daily_stock_ret=0.005, daily_index_ret=0.001)
    # 构造末尾 5 天缩量回调，最后一天触及 EMA10 支撑区并收阳企稳
    n = len(stock_df)
    for k in range(n - 5, n - 1):
        stock_df.loc[k, "Volume"] = 2_500_000.0
        stock_df.loc[k, "HfqClose"] = stock_df.loc[k - 1, "HfqClose"] * 0.995
        stock_df.loc[k, "HfqOpen"] = stock_df.loc[k, "HfqClose"] * 1.003
        stock_df.loc[k, "HfqLow"] = stock_df.loc[k, "HfqClose"] * 0.995
        stock_df.loc[k, "HfqHigh"] = stock_df.loc[k, "HfqOpen"] * 1.002

    # 最后一天：先回踩到 EMA10 附近，再收阳线站稳 MA20 之上，量能依然保持缩量 (vol_ma5 < vol_ma20)
    last = n - 1
    ema10_approx = stock_df["HfqClose"].iloc[n - 15 : n - 1].ewm(span=10, adjust=False).mean().iloc[-1]
    stock_df.loc[last, "Volume"] = 2_800_000.0
    stock_df.loc[last, "HfqOpen"] = ema10_approx * 0.998
    stock_df.loc[last, "HfqLow"] = ema10_approx * 0.992
    stock_df.loc[last, "HfqClose"] = ema10_approx * 1.010
    stock_df.loc[last, "HfqHigh"] = ema10_approx * 1.012
    # 同步 raw 与 Amount
    for col in ("Open", "High", "Low", "Close"):
        stock_df[col] = stock_df[f"Hfq{col}"] / stock_df["AdjFactor"]
    stock_df["Amount"] = stock_df["Close"] * stock_df["Volume"]

    draft = evaluate_quant_signal(
        stock_df,
        index_df,
        ticker="600519.SH",
        index_symbol="000300.SH",
        config=StrategyConfig(),
    )
    assert draft.stock_regime == MarketRegime.BULL_TREND
    assert draft.market_regime == MarketRegime.BULL_TREND
    assert draft.has_setup is True
    assert draft.setup_type == "PULLBACK"
    assert draft.stop_distance_valid is True
    assert draft.entry_ref == pytest.approx(round(stock_df.loc[last, "Close"], 2))
    assert draft.stop_loss < draft.entry_ref < draft.tp1 < draft.tp2
    assert draft.rr_ratio == pytest.approx(2.0, abs=0.05)
    # 验证 0.01 元精确舍入
    assert round(draft.stop_loss, 2) == draft.stop_loss
    assert round(draft.tp1, 2) == draft.tp1
    assert round(draft.tp2, 2) == draft.tp2


@pytest.mark.unit
def test_setup_b_breakout_trigger_and_rsi_volume_gates():
    # 横盘震荡后最后一天放量突破 20 日新高
    stock_df, index_df = _make_trend_frames(100, adj_factor=1.0, daily_stock_ret=0.001, daily_index_ret=-0.0005)
    # 先在 80..98 构造窄幅震荡平台（避免 RSI14 > 78）
    base = float(stock_df.loc[79, "HfqClose"])
    for k in range(80, 99):
        osc = base * (1.0 + 0.01 * np.sin(k))
        stock_df.loc[k, "HfqOpen"] = osc * 0.998
        stock_df.loc[k, "HfqClose"] = osc
        stock_df.loc[k, "HfqHigh"] = osc * 1.005
        stock_df.loc[k, "HfqLow"] = osc * 0.995
        stock_df.loc[k, "Volume"] = 3_000_000.0

    # 第 99 天放量突破前 20 日收盘高点
    prev_20_high = float(stock_df["HfqClose"].iloc[79:99].max())
    stock_df.loc[99, "HfqOpen"] = prev_20_high * 0.998
    stock_df.loc[99, "HfqLow"] = prev_20_high * 0.996
    stock_df.loc[99, "HfqClose"] = prev_20_high * 1.028
    stock_df.loc[99, "HfqHigh"] = prev_20_high * 1.032
    stock_df.loc[99, "Volume"] = 8_000_000.0  # 量比 > 2.0
    for col in ("Open", "High", "Low", "Close"):
        stock_df[col] = stock_df[f"Hfq{col}"] / stock_df["AdjFactor"]
    stock_df["Amount"] = stock_df["Close"] * stock_df["Volume"]

    draft = evaluate_quant_signal(
        stock_df, index_df, ticker="300750.SZ", index_symbol="399006.SZ"
    )
    assert draft.has_setup is True
    assert draft.setup_type == "BREAKOUT"
    assert draft.volume_ratio_20 >= 1.5
    assert 50.0 <= draft.rsi14 <= 78.0
    assert draft.rs20 > 0.0

    # 若末日未放量（量比 < 1.5），应不触发 BREAKOUT
    low_vol_df = stock_df.copy()
    low_vol_df.loc[99, "Volume"] = 2_000_000.0
    low_vol_df["Amount"] = low_vol_df["Close"] * low_vol_df["Volume"]
    draft_no_vol = evaluate_quant_signal(
        low_vol_df, index_df, ticker="300750.SZ", index_symbol="399006.SZ"
    )
    assert draft_no_vol.setup_type != "BREAKOUT"


@pytest.mark.unit
def test_stop_distance_out_of_bounds_marked_invalid():
    # 极端高波动导致 2*ATR > 8% 止损上界 -> stop_distance_valid 必须为 False
    stock_df, index_df = _make_trend_frames(100, adj_factor=1.0, daily_stock_ret=0.002)
    # 日内振幅约 5.6% (ATR14 ~ 5%, 2*ATR ~ 10% > 8%), 同时 10 日低点位于 -14% 下方
    for k in range(80, 100):
        c = float(stock_df.loc[k, "HfqClose"])
        low_mult = 0.85 if k == 91 else 0.972
        stock_df.loc[k, "HfqHigh"] = c * 1.028
        stock_df.loc[k, "HfqLow"] = c * low_mult
        stock_df.loc[k, "High"] = c * 1.028
        stock_df.loc[k, "Low"] = c * low_mult
    draft = evaluate_quant_signal(stock_df, index_df, ticker="600519.SH", index_symbol="000300.SH")
    assert draft.stop_distance_valid is False
    assert "max stop bound" in draft.stop_invalid_reason

    # 极窄止损（swing_low 紧贴收盘价 -> stop_dist < 1.0 * ATR）同样应判为无效
    tight_stock, tight_idx = _make_trend_frames(100, adj_factor=2.0, daily_stock_ret=0.004)
    # 前 10 天波动正常（有真实 ATR），但最后 10 天 low 都紧贴最后一天的 close
    last_close = float(tight_stock.loc[99, "HfqClose"])
    for k in range(80, 90):
        c = float(tight_stock.loc[k, "HfqClose"])
        tight_stock.loc[k, "HfqHigh"] = c * 1.02
        tight_stock.loc[k, "HfqLow"] = c * 0.98
    for k in range(90, 100):
        tight_stock.loc[k, "HfqClose"] = last_close
        tight_stock.loc[k, "HfqOpen"] = last_close
        tight_stock.loc[k, "HfqHigh"] = last_close * 1.001
        tight_stock.loc[k, "HfqLow"] = last_close * 0.999
    for col in ("Open", "High", "Low", "Close"):
        tight_stock[col] = tight_stock[f"Hfq{col}"] / tight_stock["AdjFactor"]
    draft_tight = evaluate_quant_signal(tight_stock, tight_idx, ticker="600519.SH", index_symbol="000300.SH")
    assert draft_tight.stop_distance_valid is False
    assert "ATR" in draft_tight.stop_invalid_reason


@pytest.mark.unit
def test_evaluate_quant_signal_cutoff_at_trade_date_ignores_future():
    stock_df, index_df = _make_trend_frames(100, adj_factor=2.0)
    cutoff = stock_df["Date"].iloc[85].strftime("%Y-%m-%d")

    draft_full = evaluate_quant_signal(
        stock_df, index_df, ticker="600519.SH", index_symbol="000300.SH", trade_date=cutoff
    )
    # 篡改 cutoff 之后的所有未来行，结果必须完全一致
    mutated_stock = stock_df.copy()
    mutated_stock.loc[86:, "HfqClose"] *= 5.0
    mutated_stock.loc[86:, "Close"] *= 5.0
    draft_mutated = evaluate_quant_signal(
        mutated_stock, index_df, ticker="600519.SH", index_symbol="000300.SH", trade_date=cutoff
    )
    assert draft_full.model_dump() == draft_mutated.model_dump()
