"""A-share data adapters backed by AKShare; no changes to Agent contracts."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import date as calendar_date, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.quant.ashare_rules import BoardType, classify_board, is_st_name

logger = logging.getLogger(__name__)

_A_SHARE = re.compile(r"^(\d{6})\.(SH|SS|SZ|BJ)$", re.IGNORECASE)
_STATEMENTS = {
    "balance": "资产负债表",
    "cashflow": "现金流量表",
    "income": "利润表",
}
_INDEX_BY_BOARD = {
    BoardType.MAIN: "000300.SH",
    BoardType.CHINEXT: "399006.SZ",
    BoardType.STAR: "000688.SH",
    BoardType.BSE: "000001.SH",
}
_LIVE_CACHE_TTL_SECONDS = 900
_DUAL_COLUMNS = [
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
_INDEX_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "Amount"]


def _ak():
    try:
        import akshare
    except ImportError as exc:
        raise VendorUnavailableError("AKShare is not installed; install trader[ashare]") from exc
    return akshare


def _call(name: str, **kwargs):
    """Convert vendor HTTP failures to the existing non-fabricating fallback sentinel."""
    try:
        return getattr(_ak(), name)(**kwargs)
    except (NoMarketDataError, VendorUnavailableError):
        raise
    except Exception as exc:
        raise VendorUnavailableError(f"AKShare {name} unavailable: {type(exc).__name__}: {exc}") from exc


def _code(symbol: str) -> tuple[str, str]:
    match = _A_SHARE.fullmatch(symbol.strip())
    if not match:
        raise ValueError(f"Not an A-share ticker: {symbol!r}")
    code, suffix = match.groups()
    exchange = "sh" if suffix.upper() in {"SH", "SS"} else suffix.lower()
    return code, exchange


def _unavailable(df: pd.DataFrame, symbol: str, detail: str):
    if df is None or df.empty:
        raise NoMarketDataError(symbol, symbol, detail)
    return df


def get_stock_data(symbol: str, start_date: str, end_date: str) -> str:
    """Existing contract: return source-labelled CSV with inclusive analysis dates."""
    df = _price_frame(symbol, start_date, end_date).set_index("Date")
    return (
        f"# Stock data for {symbol} from {start_date} to {end_date}\n"
        f"# Source: Tencent via AKShare; unadjusted, volume in shares\n"
        f"# Total records: {len(df)}\n\n{df.to_csv()}"
    )


def _statement(symbol: str, freq: str, curr_date: str, kind: str) -> str:
    code, exchange = _code(symbol)
    if not curr_date:
        raise ValueError("Financial statements require analysis date")
    if freq not in {"quarterly", "annual"}:
        raise ValueError(f"Unsupported statement frequency: {freq}")
    df = _call("stock_financial_report_sina",
        stock=f"{exchange}{code}", symbol=_STATEMENTS[kind]
    )
    _unavailable(df, symbol, f"No {_STATEMENTS[kind]} rows")
    for col in ("报告日", "公告日期"):
        if col not in df.columns:
            raise ValueError(f"Missing disclosure time column {col}")
    df = df.copy()
    df["_report"] = pd.to_datetime(df["报告日"].astype(str), errors="coerce")
    df["_published"] = pd.to_datetime(df["公告日期"].astype(str), errors="coerce")
    cutoff = pd.Timestamp(curr_date)
    df = df[df["_published"].notna() & df["_published"].le(cutoff)]
    if freq == "annual":
        df = df[df["_report"].dt.month.eq(12) & df["_report"].dt.day.eq(31)]
    df = df.sort_values("_report", ascending=False).head(4)
    _unavailable(df, symbol, f"No {_STATEMENTS[kind]} disclosed by {curr_date}")
    df = df.drop(columns=["_report", "_published"])
    return (
        f"# {symbol} {_STATEMENTS[kind]} (source: Sina Finance via AKShare)\n"
        f"# Only disclosed on or before {curr_date}; currency/units as returned by source\n\n"
        + df.to_csv(index=False)
    )


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    return _statement(ticker, freq, curr_date, "balance")


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    return _statement(ticker, freq, curr_date, "cashflow")


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    return _statement(ticker, freq, curr_date, "income")


def is_ashare(symbol: str) -> bool:
    return isinstance(symbol, str) and _A_SHARE.fullmatch(symbol.strip()) is not None


def _validate_window(start_date: str, end_date: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    try:
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid date window: {start_date!r}..{end_date!r}") from exc
    if pd.isna(start_ts) or pd.isna(end_ts) or start_ts > end_ts:
        raise ValueError(f"Invalid date window: {start_date} > {end_date}")
    return start_ts.normalize(), end_ts.normalize()


def _price_frame(
    symbol: str,
    start_date: str,
    end_date: str,
    *,
    adjust: str = "",
    drop_invalid_close: bool = True,
) -> pd.DataFrame:
    """Historical A-share OHLCV, one canonical dataframe for all downstream consumers."""
    code, exchange = _code(symbol)
    start_ts, end_ts = _validate_window(start_date, end_date)
    df = _call("stock_zh_a_hist_tx",
        symbol=f"{exchange}{code}",
        start_date=start_date.replace("-", ""),
        end_date=end_date.replace("-", ""),
        adjust=adjust,
        timeout=15,
    )
    _unavailable(df, symbol, f"No A-share OHLCV for {start_date}..{end_date}")
    needed = ("date", "open", "high", "low", "close", "volume")
    if any(column not in df.columns for column in needed):
        raise ValueError("AKShare Tencent OHLCV missing required columns")
    df = df.copy()
    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Tencent AKShare may leave sz000 volume in lots (100 shares).
    # Only validate implied price on unadjusted (raw) bars; adjusted prices change scale.
    if adjust == "" and exchange == "sz" and code.startswith("000") and "amount" in df.columns:
        valid = df["volume"].gt(0) & df["close"].gt(0) & df["amount"].gt(0)
        if valid.any():
            ratio = (
                df.loc[valid, "amount"] / df.loc[valid, "volume"] / df.loc[valid, "close"]
            ).median()
            if 50 <= ratio <= 150:
                df["volume"] *= 100
            elif not 0.5 <= ratio <= 1.5:
                raise ValueError(f"Unexpected Tencent volume unit ratio: {ratio:.3f}")
    df = df.rename(columns={
        "date": "Date", "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume", "amount": "Amount",
    })
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].dt.tz is not None:
        df["Date"] = df["Date"].dt.tz_localize(None)
    df["Date"] = df["Date"].dt.normalize()
    subset = ["Date", "Close"] if drop_invalid_close else ["Date"]
    df = df.dropna(subset=subset).sort_values("Date")
    df = df[(df["Date"] >= start_ts) & (df["Date"] <= end_ts)]
    _unavailable(df, symbol, "No usable A-share OHLCV rows in requested window")
    return df.reset_index(drop=True)


def load_ohlcv(symbol: str, as_of_date: str, *, history_days: int = 550) -> pd.DataFrame:
    """Stockstats-ready data for indicators/snapshots, cut off at analysis date."""
    end = pd.Timestamp(as_of_date)
    start = (end - pd.Timedelta(days=history_days)).strftime("%Y-%m-%d")
    return _price_frame(symbol, start, as_of_date)


def get_indicators(
    symbol: str, indicator: str, curr_date: str, look_back_days: int = 30
) -> str:
    """Compute current and trailing indicator values using the same A-share OHLCV."""
    from stockstats import wrap

    df = load_ohlcv(symbol, curr_date)
    supported = {
        "close_50_sma", "close_200_sma", "close_10_ema", "macd", "macds",
        "macdh", "rsi", "boll", "boll_ub", "boll_lb", "atr", "vwma", "mfi",
    }
    if indicator not in supported:
        raise ValueError(f"Unsupported indicator: {indicator}")
    stats = wrap(df.copy())
    values = stats[indicator]
    dates = pd.to_datetime(df["Date"])
    cutoff = pd.Timestamp(curr_date) - pd.Timedelta(days=look_back_days)
    lines = [
        f"## {indicator} from {cutoff.date()} to {curr_date}",
        "Source: Tencent via AKShare, calculated locally with stockstats",
    ]
    for date, value in zip(dates, values, strict=True):
        if cutoff <= date <= pd.Timestamp(curr_date):
            rendered = "N/A" if pd.isna(value) else f"{float(value):.6g}"
            lines.append(f"{date.date()}: {rendered}")
    return "\n".join(lines)


def company_identity(symbol: str) -> dict[str, str]:
    """Find current identity; official CNINFO name is the backup for Eastmoney failures."""
    code, _ = _code(symbol)
    try:
        df = _call("stock_individual_info_em", symbol=code, timeout=15)
        if df is not None and not df.empty and {"item", "value"}.issubset(df.columns):
            pairs = dict(zip(df["item"], df["value"], strict=True))
            identity = {}
            for source, target in (("股票简称", "company_name"), ("行业", "industry")):
                value = pairs.get(source)
                if pd.notna(value) and str(value).strip():
                    identity[target] = str(value).strip()
            if identity.get("company_name"):
                return identity
    except (NoMarketDataError, VendorUnavailableError, KeyError, ValueError):
        pass

    # Fallback uses the same official announcement index validated in Stage A.
    today = calendar_date.today()
    df = _call(
        "stock_zh_a_disclosure_report_cninfo",
        symbol=code,
        start_date=(today - timedelta(days=365)).strftime("%Y%m%d"),
        end_date=today.strftime("%Y%m%d"),
    )
    if df is None or df.empty or not {"代码", "简称"}.issubset(df.columns):
        raise NoMarketDataError(symbol, symbol, "No verified company identity from CNINFO")
    rows = df[df["代码"].astype(str).eq(code)]
    if rows.empty:
        raise NoMarketDataError(symbol, symbol, "Company code missing from CNINFO")
    name = rows.iloc[0]["简称"]
    if pd.isna(name) or not str(name).strip():
        raise NoMarketDataError(symbol, symbol, "Empty company name in CNINFO")
    return {"company_name": str(name).strip()}


def _dividend_disclosure_evidence(ticker: str, curr_date: str) -> str:
    """Supply dated primary-source dividend evidence, never an estimated payout."""
    end = pd.Timestamp(curr_date)
    start = (end - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    try:
        announcements = _announcement_frame(ticker, start, curr_date)
    except (VendorUnavailableError, NoMarketDataError, ValueError) as exc:
        return f"Cash dividend disclosure: DATA_UNAVAILABLE ({type(exc).__name__})"
    if announcements.empty:
        return "Cash dividend disclosure: DATA_UNAVAILABLE (no dated announcement)"

    titles = announcements["公告标题"].fillna("").astype(str)
    subset = announcements[
        titles.str.contains("权益分派|利润分配|分红派息", regex=True, na=False)
    ].copy()
    if subset.empty:
        return "Cash dividend disclosure: DATA_UNAVAILABLE (no matching announcement)"

    # Prefer the actual implementation over earlier proposals and board resolutions.
    subset["_priority"] = subset["公告标题"].astype(str).str.contains(
        "实施", regex=False
    ).astype(int)
    subset = subset.sort_values(
        ["_priority", "公告时间"], ascending=[False, False]
    )
    row = subset.iloc[0]
    title = str(row["公告标题"])
    day = str(row["公告时间"].date())
    source = str(row["公告链接"])
    try:
        body = _pdf_text_from_announcement(source)
    except Exception as exc:
        return (
            f"Dividend announcement: {day} {title}; source: {source}. "
            f"PDF numbers: DATA_UNAVAILABLE ({type(exc).__name__})."
        )
    # Include a tightly bounded excerpt near the actual dividend term,
    # rather than a long PDF that hides the cash distribution facts in noise.
    markers = ("每10股", "每 10 股", "每股派", "现金股利", "派发现金", "分配方案")
    location = next((body.find(x) for x in markers if x in body), -1)
    if location < 0:
        return (
            f"Dividend announcement: {day} {title}; source: {source}. "
            "PDF extracted but dividend amount not verified."
        )
    excerpt = body[max(0, location - 220) : location + 1100]
    return (
        f"## Official cash dividend evidence (as of {curr_date})\n"
        f"Announcement: {title}\nPublished: {day}\nSource: {source}\n"
        f"Official PDF excerpt: {excerpt}\n"
        "Use only explicitly disclosed figures; units are crucial (per-share vs per-10-shares)."
    )


def get_fundamentals(ticker: str, curr_date: str) -> str:
    """Historical fundamentals grounded in disclosed income and balance-sheet data."""
    sections = []
    try:
        identity = company_identity(ticker)
        if identity.get("company_name"):
            sections.append(f"Company (current name): {identity['company_name']}")
    except Exception:
        sections.append("Company profile: DATA_UNAVAILABLE")
    for kind in ("income", "balance"):
        sections.append(_statement(ticker, "quarterly", curr_date, kind))
    sections.append(_dividend_disclosure_evidence(ticker, curr_date))
    sections.append(
        "Valuation ratios / market capitalization: DATA_UNAVAILABLE; do not estimate. "
        "Historical disclosure cutoff is applied to all statement rows."
    )
    return "\n\n".join(sections)


def _announcement_frame(
    ticker: str, start_date: str, end_date: str, category: str = ""
) -> pd.DataFrame:
    code, _ = _code(ticker)
    df = _call("stock_zh_a_disclosure_report_cninfo",
        symbol=code, start_date=start_date.replace("-", ""),
        end_date=end_date.replace("-", ""), category=category,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    required = {"代码", "公告标题", "公告时间", "公告链接"}
    if not required.issubset(df.columns):
        raise ValueError("CNINFO announcement response missing required fields")
    out = df.copy()
    out["公告时间"] = pd.to_datetime(out["公告时间"], errors="coerce")
    if getattr(out["公告时间"].dt, "tz", None) is not None:
        out["公告时间"] = out["公告时间"].dt.tz_localize(None)
    out = out[out["公告时间"].between(
        pd.Timestamp(start_date), pd.Timestamp(end_date) + pd.Timedelta(days=1),
        inclusive="left",
    )]
    return out.sort_values("公告时间", ascending=False)


def _pdf_text_from_announcement(link: str, *, max_pages: int = 8) -> str:
    """Download the official linked PDF only; fail closed if link cannot be resolved."""
    from io import BytesIO
    from urllib.parse import parse_qs, urlparse

    import requests
    from pypdf import PdfReader

    query = parse_qs(urlparse(link).query)
    identifier = query.get("announcementId", [""])[0]
    day = query.get("announcementTime", [""])[0][:10]
    if not (identifier.isdigit() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", day)):
        raise ValueError("Announcement has no verifiable PDF identifier/date")
    url = f"https://static.cninfo.com.cn/finalpage/{day}/{identifier}.PDF"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    data = response.content
    if not data.startswith(b"%PDF-") or len(data) > 15_000_000:
        raise ValueError("Announcement document is not a supported PDF")
    reader = PdfReader(BytesIO(data))
    return "\n".join(
        (page.extract_text() or "") for page in reader.pages[:max_pages]
    )[:9000].strip()


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    """Company disclosures as dated A-share news evidence, with limited PDF extraction."""
    df = _announcement_frame(ticker, start_date, end_date)
    if df.empty:
        return f"NO_NEWS_AVAILABLE: no company announcements for {ticker} in this window"
    lines = [f"# Official CNINFO announcements for {ticker} ({start_date}..{end_date})"]
    for i, (_, row) in enumerate(df.head(12).iterrows()):
        link = str(row["公告链接"])
        lines.append(
            f"\n## {row['公告时间'].date()}: {row['公告标题']}\nSource: {link}"
        )
        if i < 3:
            try:
                body = _pdf_text_from_announcement(link)
                lines.append(
                    f"PDF extract: {body}" if len(body) >= 50
                    else "PDF text unavailable (scanned or empty document)"
                )
            except Exception as exc:
                lines.append(f"PDF text DATA_UNAVAILABLE ({type(exc).__name__})")
    return "\n".join(lines)


def get_insider_transactions(ticker: str, curr_date: str = None) -> str:
    """Conservative optional response until shareholder transaction data is verified."""
    _code(ticker)
    return (
        "DATA_UNAVAILABLE: independently verified A-share insider-trading series "
        "has not been connected; do not infer insider activity from missing data."
    )


def get_closes(ticker: str, start_date: str, end_date: str) -> pd.Series:
    df = _price_frame(ticker, start_date, end_date)
    return df.set_index("Date")["Close"]


def _cache_paths(cache_dir: str | Path, kind: str, symbol: str, start: str, end: str) -> tuple[Path, Path]:
    safe_sym = safe_ticker_component(symbol.strip().upper())
    stem = f"{kind}_{safe_sym}_{start}_{end}"
    root = Path(cache_dir)
    return root / f"{stem}.csv", root / f"{stem}.meta.json"


def _cache_is_fresh(
    meta: dict[str, Any],
    *,
    symbol: str,
    start: str,
    end: str,
    cache_ttl_seconds: int | None,
) -> bool:
    if (
        meta.get("symbol") != symbol.strip().upper()
        or meta.get("start") != start
        or meta.get("end") != end
    ):
        return False
    try:
        cached_at = pd.Timestamp(meta["cached_at"])
        now = pd.Timestamp.today()
        req_end = pd.Timestamp(end)
    except Exception:
        return False
    if pd.isna(cached_at) or pd.isna(now) or pd.isna(req_end):
        return False
    if cache_ttl_seconds is not None:
        return (now - cached_at).total_seconds() <= cache_ttl_seconds
    if req_end.normalize() >= now.normalize():
        return (
            cached_at.date() == now.date()
            and 0 <= (now - cached_at).total_seconds() <= _LIVE_CACHE_TTL_SECONDS
        )
    # Historical windows must have been cached after end_date to guarantee finalized closes.
    return cached_at.normalize() > req_end.normalize()


def _coerce_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize()
    for col in columns:
        if col != "Date":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def _read_cached_frame(
    cache_dir: str | Path | None,
    *,
    kind: str,
    symbol: str,
    start: str,
    end: str,
    expected_columns: list[str],
    cache_ttl_seconds: int | None = None,
    validate_adj: bool = False,
) -> pd.DataFrame | None:
    if cache_dir is None:
        return None
    csv_path, meta_path = _cache_paths(cache_dir, kind, symbol, start, end)
    if not csv_path.is_file() or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or not _cache_is_fresh(
            meta, symbol=symbol, start=start, end=end, cache_ttl_seconds=cache_ttl_seconds
        ):
            return None
        df = pd.read_csv(csv_path)
        if list(df.columns) != expected_columns or df.empty:
            return None
        df = _coerce_numeric_columns(df, expected_columns)
        if df["Date"].isna().any() or df["Close"].isna().any() or (df["Close"] <= 0).any():
            return None
        if validate_adj:
            invalid = (
                df["HfqClose"].isna()
                | (df["HfqClose"] <= 0)
                | df["AdjFactor"].isna()
                | ~np.isfinite(df["AdjFactor"])
                | (df["AdjFactor"] <= 0)
            )
            if invalid.any():
                return None
        return df.reset_index(drop=True)
    except Exception as exc:
        logger.warning("Ignoring unreadable %s cache for %s: %s", kind, symbol, exc)
        return None


def _write_cached_frame(
    cache_dir: str | Path | None,
    *,
    kind: str,
    symbol: str,
    start: str,
    end: str,
    df: pd.DataFrame,
) -> None:
    if cache_dir is None:
        return
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path = _cache_paths(root, kind, symbol, start, end)
    meta = {
        "symbol": symbol.strip().upper(),
        "start": start,
        "end": end,
        "cached_at": pd.Timestamp.today().strftime("%Y-%m-%d %H:%M:%S"),
        "rows": len(df),
    }
    replace_file(csv_path, lambda tmp: df.to_csv(tmp, index=False))
    replace_file(
        meta_path,
        lambda tmp: Path(tmp).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"),
    )


def load_dual_ohlcv(
    symbol: str,
    start: str,
    end: str,
    cache_dir: str | Path | None = None,
    *,
    cache_ttl_seconds: int | None = None,
) -> pd.DataFrame:
    """Load date-aligned raw + hfq OHLCV and compute positive AdjFactor (fail-fast)."""
    classify_board(symbol)
    _validate_window(start, end)
    cached = _read_cached_frame(
        cache_dir,
        kind="dual",
        symbol=symbol,
        start=start,
        end=end,
        expected_columns=_DUAL_COLUMNS,
        cache_ttl_seconds=cache_ttl_seconds,
        validate_adj=True,
    )
    if cached is not None:
        return cached

    raw_df = _price_frame(symbol, start, end, adjust="", drop_invalid_close=False)
    hfq_df = _price_frame(symbol, start, end, adjust="hfq", drop_invalid_close=False)

    if "Amount" not in raw_df.columns:
        raise ValueError(f"Missing required 'Amount' column in raw OHLCV for {symbol}")

    raw_sub = raw_df[["Date", "Open", "High", "Low", "Close", "Volume", "Amount"]].drop_duplicates(
        subset=["Date"], keep="last"
    )
    hfq_sub = (
        hfq_df[["Date", "Open", "High", "Low", "Close"]]
        .drop_duplicates(subset=["Date"], keep="last")
        .rename(
            columns={
                "Open": "HfqOpen",
                "High": "HfqHigh",
                "Low": "HfqLow",
                "Close": "HfqClose",
            }
        )
    )
    merged = pd.merge(raw_sub, hfq_sub, on="Date", how="inner").sort_values("Date").reset_index(drop=True)
    if merged.empty:
        raise NoMarketDataError(symbol, symbol, f"No aligned dual OHLCV rows for {start}..{end}")

    merged["AdjFactor"] = merged["HfqClose"] / merged["Close"]
    merged = _coerce_numeric_columns(merged[_DUAL_COLUMNS], _DUAL_COLUMNS)

    price_cols = ("Open", "High", "Low", "Close", "HfqOpen", "HfqHigh", "HfqLow", "HfqClose")
    invalid_prices = (
        merged["AdjFactor"].isna()
        | ~np.isfinite(merged["AdjFactor"])
        | (merged["AdjFactor"] <= 0)
        | merged["Amount"].isna()
        | ~np.isfinite(merged["Amount"])
        | (merged["Amount"] < 0)
    )
    for col in price_cols:
        invalid_prices = invalid_prices | merged[col].isna() | ~np.isfinite(merged[col]) | (merged[col] <= 0)
    if invalid_prices.any():
        raise ValueError(f"Invalid OHLC, Amount, or adjustment factor in dual OHLCV for {symbol}")

    _write_cached_frame(cache_dir, kind="dual", symbol=symbol, start=start, end=end, df=merged)
    return merged


def resolve_index_for_ashare(symbol: str) -> str:
    """Resolve the matching A-share benchmark index for a stock symbol."""
    return _INDEX_BY_BOARD[classify_board(symbol)]


def load_index_ohlcv(
    index_symbol: str,
    start: str,
    end: str,
    cache_dir: str | Path | None = None,
    *,
    cache_ttl_seconds: int | None = None,
) -> pd.DataFrame:
    """Load daily OHLCV for an A-share benchmark index (fail-fast on vendor outage)."""
    code, exchange = _code(index_symbol)
    start_ts, end_ts = _validate_window(start, end)
    cached = _read_cached_frame(
        cache_dir,
        kind="index",
        symbol=index_symbol,
        start=start,
        end=end,
        expected_columns=_INDEX_COLUMNS,
        cache_ttl_seconds=cache_ttl_seconds,
    )
    if cached is not None:
        return cached

    df = _call(
        "stock_zh_index_daily_tx",
        symbol=f"{exchange}{code}",
        start_date=start.replace("-", ""),
        end_date=end.replace("-", ""),
    )
    _unavailable(df, index_symbol, f"No index OHLCV for {start}..{end}")
    needed = {"date", "open", "high", "low", "close"}
    if not needed.issubset(df.columns):
        raise ValueError("AKShare index OHLCV missing required columns")

    out = df.copy()
    out = out.rename(
        columns={
            "date": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
            "amount": "Amount",
        }
    )
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    if "Amount" not in out.columns:
        out["Amount"] = 0.0

    out = _coerce_numeric_columns(out[_INDEX_COLUMNS], _INDEX_COLUMNS)
    out = out.dropna(subset=["Date", "Close"]).sort_values("Date")
    out = out[(out["Date"] >= start_ts) & (out["Date"] <= end_ts)].reset_index(drop=True)
    _unavailable(out, index_symbol, f"No usable index OHLCV rows for {start}..{end}")

    _write_cached_frame(cache_dir, kind="index", symbol=index_symbol, start=start, end=end, df=out)
    return out


def extract_announcement_id(ticker: str, published_at: str, title: str, link: str) -> str:
    """Derive a stable announcement_id from CNINFO link query or deterministic sha256 fallback."""
    if link:
        query = parse_qs(urlparse(link).query)
        ann_id = query.get("announcementId", [""])[0].strip()
        if ann_id:
            return ann_id
    payload = f"{ticker.strip().upper()}|{published_at.strip()}|{title.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_announcements(symbol: str, start: str, end: str) -> list[dict[str, str]]:
    """Load lightweight CNINFO announcement titles strictly <= end 23:59:59 without PDFs."""
    code, _ = _code(symbol)
    _validate_window(start, end)
    df = _announcement_frame(symbol, start, end)
    if df.empty:
        return []
    norm_ticker = symbol.strip().upper()
    items: list[dict[str, str]] = []
    for _, row in df.iterrows():
        ts = row["公告时间"]
        if pd.isna(ts):
            continue
        title = str(row["公告标题"]).strip()
        published_at = ts.strftime("%Y-%m-%d %H:%M:%S")
        link = str(row["公告链接"]).strip()
        items.append(
            {
                "announcement_id": extract_announcement_id(norm_ticker, published_at, title, link),
                "ticker": norm_ticker,
                "code": code,
                "title": title,
                "published_at": published_at,
                "published_date": ts.strftime("%Y-%m-%d"),
                "link": link,
            }
        )
    return items


def load_security_profile(symbol: str) -> dict[str, Any]:
    """Load current company short name and ST/*ST/delisting flag (live mode helper)."""
    _code(symbol)
    identity = company_identity(symbol)
    name = identity.get("company_name", "")
    return {
        "symbol": symbol.strip().upper(),
        "company_name": name,
        "industry": identity.get("industry", ""),
        "is_st": is_st_name(name),
    }
