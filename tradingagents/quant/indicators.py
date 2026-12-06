"""Pure-Pandas/NumPy causal technical indicator engine (zero lookahead bias)."""
from __future__ import annotations

import numpy as np
import pandas as pd

_STOCK_REQUIRED_COLS = {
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
}
_INDEX_REQUIRED_COLS = {"Date", "Open", "High", "Low", "Close"}

INDICATOR_COLUMNS = (
    "MA10",
    "MA20",
    "MA60",
    "MA20_slope_5d",
    "EMA10",
    "EMA20",
    "ATR14",
    "ADX14",
    "RSI14",
    "BOLL_MID",
    "BOLL_UPPER",
    "BOLL_LOWER",
    "VOL_MA5",
    "VOL_MA20",
    "VOLUME_RATIO_20",
    "AVG_TURNOVER_20D",
    "RS20",
    "RS60",
    "VOL_PCT_20D",
    "SWING_LOW_10D",
    "HIGH_CLOSE_20D_PREV",
    "IndexClose",
    "IndexMA20",
    "IndexMA60",
    "IndexMA20_slope_5d",
    "IndexADX14",
)


def _normalize_date_frame(df: pd.DataFrame, required: set[str], name: str) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError(f"{name} cannot be empty")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    if getattr(out["Date"].dt, "tz", None) is not None:
        out["Date"] = out["Date"].dt.tz_localize(None)
    out["Date"] = out["Date"].dt.normalize()
    out = out.dropna(subset=["Date"]).sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    if out.empty:
        raise ValueError(f"{name} has no valid dated rows")
    return out.reset_index(drop=True)


def _compute_atr_and_adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series]:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
        dtype="float64",
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
        dtype="float64",
    )
    plus_dm_s = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    minus_dm_s = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    safe_atr = atr.where(atr > 0)
    plus_di = 100.0 * plus_dm_s / safe_atr
    minus_di = 100.0 * minus_dm_s / safe_atr
    di_sum = plus_di + minus_di
    dx = np.where(di_sum > 0, 100.0 * (plus_di - minus_di).abs() / di_sum, 0.0)
    dx_series = pd.Series(dx, index=high.index, dtype="float64").where(atr.notna())
    adx = dx_series.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return atr, adx


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    rsi = pd.Series(np.nan, index=close.index, dtype="float64")
    valid = avg_gain.notna() & avg_loss.notna()
    both_zero = valid & (avg_gain == 0) & (avg_loss == 0)
    zero_loss = valid & (avg_loss == 0) & (avg_gain > 0)
    normal = valid & (avg_loss > 0)

    rsi.loc[both_zero] = 50.0
    rsi.loc[zero_loss] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - 100.0 / (1.0 + rs)
    return rsi


def _rolling_percentile_rank(
    series: pd.Series, window: int = 120, min_periods: int = 20
) -> pd.Series:
    def _pct_rank(arr: np.ndarray) -> float:
        cur = arr[-1]
        if np.isnan(cur):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if len(valid) < min_periods:
            return np.nan
        return float(np.mean(valid <= cur))

    return series.rolling(window=window, min_periods=min_periods).apply(_pct_rank, raw=True)


def compute_index_indicators(index_df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal trend features (MA20, MA60, 5d slope, ADX14) on benchmark index bars."""
    idx = _normalize_date_frame(index_df, _INDEX_REQUIRED_COLS, "index_df")
    close = idx["Close"].astype("float64")
    high = idx["High"].astype("float64")
    low = idx["Low"].astype("float64")

    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=60).mean()
    _, adx14 = _compute_atr_and_adx(high, low, close, period=14)

    return pd.DataFrame(
        {
            "Date": idx["Date"],
            "IndexClose": close,
            "IndexMA20": ma20,
            "IndexMA60": ma60,
            "IndexMA20_slope_5d": ma20 - ma20.shift(5),
            "IndexADX14": adx14,
        }
    )


def compute_indicators(stock_df: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal stock (hfq) and market benchmark indicators with zero lookahead."""
    out = _normalize_date_frame(stock_df, _STOCK_REQUIRED_COLS, "stock_df")
    idx_feats = compute_index_indicators(index_df)

    hfq_high = out["HfqHigh"].astype("float64")
    hfq_low = out["HfqLow"].astype("float64")
    hfq_close = out["HfqClose"].astype("float64")
    volume = out["Volume"].astype("float64")
    amount = out["Amount"].astype("float64")

    out["MA10"] = hfq_close.rolling(10, min_periods=10).mean()
    out["MA20"] = hfq_close.rolling(20, min_periods=20).mean()
    out["MA60"] = hfq_close.rolling(60, min_periods=60).mean()
    out["MA20_slope_5d"] = out["MA20"] - out["MA20"].shift(5)
    out["EMA10"] = hfq_close.ewm(span=10, adjust=False, min_periods=10).mean()
    out["EMA20"] = hfq_close.ewm(span=20, adjust=False, min_periods=20).mean()

    atr14, adx14 = _compute_atr_and_adx(hfq_high, hfq_low, hfq_close, period=14)
    out["ATR14"] = atr14
    out["ADX14"] = adx14
    out["RSI14"] = _compute_rsi(hfq_close, period=14)

    std20 = hfq_close.rolling(20, min_periods=20).std(ddof=0)
    out["BOLL_MID"] = out["MA20"]
    out["BOLL_UPPER"] = out["MA20"] + 2.0 * std20
    out["BOLL_LOWER"] = out["MA20"] - 2.0 * std20

    out["VOL_MA5"] = volume.rolling(5, min_periods=5).mean()
    out["VOL_MA20"] = volume.rolling(20, min_periods=20).mean()
    out["VOLUME_RATIO_20"] = volume / out["VOL_MA20"].where(out["VOL_MA20"] > 0)
    out["AVG_TURNOVER_20D"] = amount.rolling(20, min_periods=20).mean()

    ret1 = hfq_close.pct_change()
    vol20 = ret1.rolling(20, min_periods=20).std(ddof=0) * np.sqrt(242.0)
    out["VOL_PCT_20D"] = _rolling_percentile_rank(vol20, window=120, min_periods=20)

    out["SWING_LOW_10D"] = hfq_low.rolling(10, min_periods=1).min()
    out["HIGH_CLOSE_20D_PREV"] = hfq_close.shift(1).rolling(20, min_periods=20).max()

    # Align index causally via backward asof lookup (never bfill across suspension gaps).
    aligned_idx = pd.merge_asof(
        out[["Date"]],
        idx_feats.sort_values("Date"),
        on="Date",
        direction="backward",
    )
    for col in ("IndexClose", "IndexMA20", "IndexMA60", "IndexMA20_slope_5d", "IndexADX14"):
        out[col] = aligned_idx[col].to_numpy()

    idx_close = out["IndexClose"]
    idx_20 = idx_close.shift(20).where(idx_close.shift(20) > 0)
    idx_60 = idx_close.shift(60).where(idx_close.shift(60) > 0)
    stk_20 = hfq_close.shift(20).where(hfq_close.shift(20) > 0)
    stk_60 = hfq_close.shift(60).where(hfq_close.shift(60) > 0)

    out["RS20"] = (hfq_close / stk_20 - 1.0) - (idx_close / idx_20 - 1.0)
    out["RS60"] = (hfq_close / stk_60 - 1.0) - (idx_close / idx_60 - 1.0)

    return out
