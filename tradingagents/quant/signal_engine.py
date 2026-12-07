"""Deterministic market regime classifier and composite A-share entry signal engine."""
from __future__ import annotations

import math

import pandas as pd

from tradingagents.quant.ashare_rules import (
    calc_adj_factor,
    calc_limit_prices,
    hfq_to_raw,
    is_limit_down,
    is_limit_up,
    is_one_word_limit_down,
    is_one_word_limit_up,
    round_price,
)
from tradingagents.quant.indicators import INDICATOR_COLUMNS, compute_indicators
from tradingagents.quant.models import MarketRegime, QuantSignalDraft, StrategyConfig


def _is_valid(val: float | None) -> bool:
    return val is not None and not pd.isna(val) and math.isfinite(float(val))


def _opt_float(val) -> float | None:
    if val is None or pd.isna(val):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def classify_regime(
    close: float | None,
    ma20: float | None,
    ma60: float | None,
    ma20_slope_5d: float | None,
    adx14: float | None,
) -> MarketRegime:
    """Classify trend state into BULL_TREND, BEAR_TREND, or RANGE without lookahead."""
    if _is_valid(close) and _is_valid(ma20) and _is_valid(ma60) and _is_valid(ma20_slope_5d) and _is_valid(adx14):
        if float(close) > float(ma20) > float(ma60) and float(ma20_slope_5d) > 0 and float(adx14) >= 18.0:
            return MarketRegime.BULL_TREND
        if float(close) < float(ma60) and float(ma20) < float(ma60):
            return MarketRegime.BEAR_TREND
    if (
        _is_valid(close)
        and _is_valid(ma20)
        and _is_valid(ma20_slope_5d)
        and _is_valid(adx14)
        and float(close) < float(ma20)
        and float(ma20_slope_5d) < 0
        and float(adx14) >= 20.0
    ):
        return MarketRegime.BEAR_TREND
    return MarketRegime.RANGE


def _detect_pullback_setup(row: pd.Series, stock_regime: MarketRegime) -> tuple[bool, list[str]]:
    if stock_regime != MarketRegime.BULL_TREND:
        return False, []
    hfq_open = _opt_float(row["HfqOpen"])
    hfq_high = _opt_float(row["HfqHigh"])
    hfq_low = _opt_float(row["HfqLow"])
    hfq_close = _opt_float(row["HfqClose"])
    ema10 = _opt_float(row["EMA10"])
    ma20 = _opt_float(row["MA20"])
    vol_ma5 = _opt_float(row["VOL_MA5"])
    vol_ma20 = _opt_float(row["VOL_MA20"])
    rs20 = _opt_float(row["RS20"])

    if any(v is None for v in (hfq_open, hfq_high, hfq_low, hfq_close, ema10, ma20, vol_ma5, vol_ma20, rs20)):
        return False, []

    in_support_zone = hfq_low <= ema10 * 1.015 and hfq_close >= ma20 * 0.99
    bar_range = hfq_high - hfq_low
    lower_wick = min(hfq_open, hfq_close) - hfq_low
    stabilized = hfq_close > hfq_open or (
        bar_range > 0 and lower_wick >= 0.4 * bar_range and hfq_close >= hfq_low + 0.5 * bar_range
    )
    shrinking_vol = vol_ma5 < vol_ma20
    strong_rs = rs20 > 0.0

    if in_support_zone and stabilized and shrinking_vol and strong_rs:
        return True, [
            "Setup A (Trend Pullback): BULL_TREND pullback to EMA10/MA20 support",
            f"Volume contraction (VolMA5 < VolMA20) with positive RS20 ({rs20:+.2%})",
        ]
    return False, []


def _detect_breakout_setup(row: pd.Series, stock_regime: MarketRegime) -> tuple[bool, list[str]]:
    if stock_regime not in (MarketRegime.BULL_TREND, MarketRegime.RANGE):
        return False, []
    hfq_close = _opt_float(row["HfqClose"])
    ma20 = _opt_float(row["MA20"])
    prev_high_20 = _opt_float(row["HIGH_CLOSE_20D_PREV"])
    vol_ratio = _opt_float(row["VOLUME_RATIO_20"])
    rsi14 = _opt_float(row["RSI14"])
    rs20 = _opt_float(row["RS20"])

    if any(v is None for v in (hfq_close, ma20, prev_high_20, vol_ratio, rsi14, rs20)):
        return False, []

    upper_range = hfq_close >= ma20
    broke_20d = hfq_close > prev_high_20
    volume_confirmed = vol_ratio >= 1.5
    rsi_ok = 50.0 <= rsi14 <= 78.0
    strong_rs = rs20 > 0.0

    if upper_range and broke_20d and volume_confirmed and rsi_ok and strong_rs:
        return True, [
            f"Setup B (Volume Breakout): broke 20d high close with {vol_ratio:.2f}x volume",
            f"RSI14={rsi14:.1f} in [50, 78] and RS20={rs20:+.2%}",
        ]
    return False, []


def _compute_composite_score(
    *,
    stock_regime: MarketRegime,
    has_setup: bool,
    rs20: float | None,
    rs60: float | None,
    vol_ratio: float | None,
    rr_ratio: float | None,
) -> float:
    score = 0.0
    if stock_regime == MarketRegime.BULL_TREND:
        score += 30.0
    elif stock_regime == MarketRegime.RANGE:
        score += 15.0
    if has_setup:
        score += 25.0
    if rs20 is not None and rs20 > 0:
        score += min(20.0, 10.0 + rs20 * 100.0)
    if rs60 is not None and rs60 > 0:
        score += 10.0
    if vol_ratio is not None and vol_ratio >= 1.2:
        score += min(5.0, (vol_ratio - 1.0) * 5.0)
    if rr_ratio is not None and rr_ratio >= 1.5:
        score += min(10.0, rr_ratio * 4.0)
    return round(max(0.0, min(100.0, score)), 2)


def _resolve_evaluated_frame(
    data: pd.DataFrame,
    index_df: pd.DataFrame | None,
    trade_date: str | None,
) -> pd.DataFrame:
    has_indicators = set(INDICATOR_COLUMNS).issubset(data.columns)
    if has_indicators and index_df is None:
        df = data
    else:
        if index_df is None:
            raise ValueError("index_df is required when indicator columns are not precomputed")
        stock_cut = data
        idx_cut = index_df
        if trade_date is not None:
            cutoff = pd.Timestamp(trade_date).normalize()
            stock_dates = pd.to_datetime(stock_cut["Date"]).dt.normalize()
            idx_dates = pd.to_datetime(idx_cut["Date"]).dt.normalize()
            stock_cut = stock_cut[stock_dates <= cutoff]
            idx_cut = idx_cut[idx_dates <= cutoff]
        df = compute_indicators(stock_cut, idx_cut)

    if trade_date is not None and (not has_indicators or index_df is not None):
        return df
    if trade_date is not None:
        cutoff = pd.Timestamp(trade_date).normalize()
        dates = pd.to_datetime(df["Date"]).dt.normalize()
        df = df[dates <= cutoff]
    if df.empty:
        raise ValueError(f"No rows available on or before {trade_date}")
    return df


def evaluate_quant_signal(
    data: pd.DataFrame,
    index_df: pd.DataFrame | None = None,
    *,
    ticker: str,
    index_symbol: str,
    trade_date: str | None = None,
    row_idx: int | None = None,
    config: StrategyConfig | None = None,
    is_st: bool = False,
) -> QuantSignalDraft:
    """Evaluate causal indicators, market/stock regime, Setup A/B, and raw price levels."""
    cfg = config or StrategyConfig()

    if row_idx is not None:
        if not set(INDICATOR_COLUMNS).issubset(data.columns):
            raise ValueError("row_idx requires a precomputed indicators DataFrame")
        if row_idx < 0 or row_idx >= len(data):
            raise IndexError(f"row_idx {row_idx} out of bounds for len={len(data)}")
        df = data
        idx = row_idx
    else:
        df = _resolve_evaluated_frame(data, index_df, trade_date)
        idx = len(df) - 1

    row = df.iloc[idx]
    row_date = pd.Timestamp(row["Date"]).strftime("%Y-%m-%d")
    available_bars = idx + 1

    raw_open = float(row["Open"])
    raw_high = float(row["High"])
    raw_low = float(row["Low"])
    raw_close = float(row["Close"])
    hfq_close = float(row["HfqClose"])
    adj_factor = calc_adj_factor(hfq_close, raw_close)

    prev_raw_close = float(df.iloc[idx - 1]["Close"]) if idx > 0 else None
    limit_up = limit_down = None
    hit_up = hit_down = one_up = one_down = False
    if prev_raw_close is not None and prev_raw_close > 0:
        limit_up, limit_down = calc_limit_prices(ticker, prev_raw_close, row_date, is_st=is_st)
        hit_up = is_limit_up(raw_close, limit_up)
        hit_down = is_limit_down(raw_close, limit_down)
        one_up = is_one_word_limit_up(raw_open, raw_high, raw_low, raw_close, limit_up)
        one_down = is_one_word_limit_down(raw_open, raw_high, raw_low, raw_close, limit_down)

    stock_regime = classify_regime(
        _opt_float(row["HfqClose"]),
        _opt_float(row["MA20"]),
        _opt_float(row["MA60"]),
        _opt_float(row["MA20_slope_5d"]),
        _opt_float(row["ADX14"]),
    )
    market_regime = classify_regime(
        _opt_float(row["IndexClose"]),
        _opt_float(row["IndexMA20"]),
        _opt_float(row["IndexMA60"]),
        _opt_float(row["IndexMA20_slope_5d"]),
        _opt_float(row["IndexADX14"]),
    )

    pullback_ok, pullback_reasons = _detect_pullback_setup(row, stock_regime)
    breakout_ok, breakout_reasons = _detect_breakout_setup(row, stock_regime)

    reasons: list[str] = []
    if pullback_ok:
        setup_type = "PULLBACK"
        has_setup = True
        reasons.extend(pullback_reasons)
    elif breakout_ok:
        setup_type = "BREAKOUT"
        has_setup = True
        reasons.extend(breakout_reasons)
    else:
        setup_type = "NONE"
        has_setup = False
        reasons.append(f"No long setup triggered (stock_regime={stock_regime}, market_regime={market_regime})")

    if index_df is not None and not index_df.empty and "Date" in index_df.columns:
        idx_dates = pd.to_datetime(index_df["Date"])
        if trade_date is not None:
            idx_dates = idx_dates[idx_dates <= pd.Timestamp(trade_date)]
        if not idx_dates.empty:
            idx_latest_str = pd.Timestamp(idx_dates.max()).strftime("%Y-%m-%d")
            if row_date < idx_latest_str:
                reasons.append(
                    f"stale_bar_warning: latest stock bar {row_date} lags benchmark bar {idx_latest_str} (possible suspension)"
                )

    entry_ref = round_price(raw_close)
    next_limit_up, _ = calc_limit_prices(ticker, entry_ref, row_date, is_st=is_st)
    entry_upper = min(round_price(entry_ref * (1.0 + cfg.entry_upper_pct)), next_limit_up)

    atr14_hfq = _opt_float(row["ATR14"])
    atr14_raw = (atr14_hfq / adj_factor) if atr14_hfq is not None else None
    swing_low_hfq = _opt_float(row["SWING_LOW_10D"])

    if atr14_hfq is None or atr14_raw is None or atr14_raw <= 0 or swing_low_hfq is None:
        stop_loss = round_price(entry_ref * (1.0 - cfg.max_stop_pct))
        stop_dist = round(entry_ref - stop_loss, 4)
        stop_distance_valid = False
        stop_invalid_reason = "ATR14 unavailable (insufficient history)"
    else:
        stop_hfq = max(swing_low_hfq, hfq_close - cfg.atr_stop_mult * atr14_hfq)
        stop_loss = hfq_to_raw(stop_hfq, adj_factor)
        stop_dist = round(entry_ref - stop_loss, 4)
        min_bound = cfg.min_stop_atr_mult * atr14_raw
        max_bound = min(cfg.max_stop_atr_mult * atr14_raw, cfg.max_stop_pct * entry_ref)
        if stop_dist <= 0:
            stop_distance_valid = False
            stop_invalid_reason = f"non-positive stop distance ({stop_dist:.2f})"
        elif stop_dist < min_bound - 1e-6:
            stop_distance_valid = False
            stop_invalid_reason = (
                f"stop distance {stop_dist:.2f} < {cfg.min_stop_atr_mult:.1f}*ATR ({min_bound:.2f})"
            )
        elif stop_dist > max_bound + 1e-6:
            stop_distance_valid = False
            stop_invalid_reason = (
                f"stop distance {stop_dist:.2f} > max stop bound ({max_bound:.2f})"
            )
        else:
            stop_distance_valid = True
            stop_invalid_reason = ""

    if stop_dist > 0:
        tp1 = round_price(entry_ref + cfg.tp1_r_mult * stop_dist)
        tp2 = round_price(entry_ref + cfg.tp2_r_mult * stop_dist)
        rr_ratio = round((tp1 - entry_ref) / stop_dist, 4)
    else:
        tp1 = round_price(entry_ref * 1.05)
        tp2 = round_price(entry_ref * 1.10)
        rr_ratio = 0.0

    ma20_hfq = _opt_float(row["MA20"])
    bias_ma20 = (hfq_close / ma20_hfq - 1.0) if (ma20_hfq is not None and ma20_hfq > 0) else None
    rs20 = _opt_float(row["RS20"])
    rs60 = _opt_float(row["RS60"])
    vol_ratio = _opt_float(row["VOLUME_RATIO_20"])

    score = _compute_composite_score(
        stock_regime=stock_regime,
        has_setup=has_setup,
        rs20=rs20,
        rs60=rs60,
        vol_ratio=vol_ratio,
        rr_ratio=rr_ratio,
    )

    return QuantSignalDraft(
        ticker=ticker.strip().upper(),
        trade_date=row_date,
        stock_regime=stock_regime,
        market_regime=market_regime,
        index_symbol=index_symbol,
        setup_type=setup_type,
        has_setup=has_setup,
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        prev_raw_close=prev_raw_close,
        adj_factor=adj_factor,
        limit_up=limit_up,
        limit_down=limit_down,
        is_limit_up=hit_up,
        is_limit_down=hit_down,
        is_one_word_limit_up=one_up,
        is_one_word_limit_down=one_down,
        entry_ref=entry_ref,
        entry_upper=entry_upper,
        stop_loss=stop_loss,
        stop_distance=stop_dist,
        stop_distance_valid=stop_distance_valid,
        stop_invalid_reason=stop_invalid_reason,
        tp1=tp1,
        tp2=tp2,
        rr_ratio=rr_ratio,
        atr14_hfq=atr14_hfq,
        atr14_raw=atr14_raw,
        adx14=_opt_float(row["ADX14"]),
        rsi14=_opt_float(row["RSI14"]),
        ma10_hfq=_opt_float(row["MA10"]),
        ma20_hfq=ma20_hfq,
        ma60_hfq=_opt_float(row["MA60"]),
        ema10_hfq=_opt_float(row["EMA10"]),
        ema20_hfq=_opt_float(row["EMA20"]),
        bias_ma20=bias_ma20,
        volume_ratio_20=vol_ratio,
        avg_turnover_20d=_opt_float(row["AVG_TURNOVER_20D"]),
        rs20=rs20,
        rs60=rs60,
        volatility_pct_20=_opt_float(row["VOL_PCT_20D"]),
        available_bars=available_bars,
        score=score,
        reasons=reasons,
    )
