"""
Macro & US signal market data loader for HAA + LAA pension strategy.
- US ETF OHLCV via existing HybridMarketDataProvider / FinanceDataReader.
- US Unemployment Rate (UNRATE) via FRED public CSV endpoint (no API key required)
  with optional manual fallback when unreachable.
"""
from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

logger = logging.getLogger(__name__)

FRED_UNRATE_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE"


def fetch_unrate_series(timeout: float = 8.0) -> Optional[pd.Series]:
    """
    Fetch monthly US unemployment rate (`UNRATE`) from FRED public CSV.
    Returns a float Series indexed by DatetimeIndex, sorted ascending.
    """
    try:
        resp = requests.get(
            FRED_UNRATE_CSV_URL,
            headers={"user-agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        if df.empty or df.shape[1] < 2:
            return None
        date_col = df.columns[0]
        val_col = df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[date_col, val_col]).sort_values(date_col)
        if df.empty:
            return None
        return pd.Series(df[val_col].values, index=pd.DatetimeIndex(df[date_col]), name="UNRATE")
    except Exception as exc:
        logger.warning("Failed to fetch FRED UNRATE series: %s", exc)
        return None


def fetch_us_signal_histories(
    data_provider: Any,
    tickers: List[str],
    lookback_days: int = 450,
    max_workers: int = 4,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """
    Fetch daily OHLCV DataFrames for US signal tickers using `data_provider.get_ohlcv`.
    Returns `(histories_by_ticker, errors_by_ticker)`.
    """
    histories: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}
    unique_tickers = list(dict.fromkeys([t.strip().upper() for t in tickers if t and t.strip()]))

    def _load_one(ticker: str) -> Tuple[str, Optional[pd.DataFrame], str]:
        try:
            df = data_provider.get_ohlcv(ticker, market="US", lookback_days=lookback_days)
            if df is None or df.empty:
                return ticker, None, "데이터 없음"
            return ticker, df, ""
        except Exception as exc:
            return ticker, None, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=min(max_workers, max(len(unique_tickers), 1))) as pool:
        futures = [pool.submit(_load_one, t) for t in unique_tickers]
        for fut in as_completed(futures):
            ticker, df, err = fut.result()
            if df is not None:
                histories[ticker] = df
            else:
                errors[ticker] = err
    return histories, errors


def extract_close_series(df: pd.DataFrame) -> pd.Series:
    """Extract sorted float closing price Series indexed by DatetimeIndex."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    work = df.copy()
    close_col = None
    for cand in ("close", "Close", "CLOSE", "adj_close", "Adj Close"):
        if cand in work.columns:
            close_col = cand
            break
    if close_col is None:
        return pd.Series(dtype=float)

    if isinstance(work.index, pd.DatetimeIndex):
        dt_index = work.index
    elif "date" in work.columns:
        dt_index = pd.to_datetime(work["date"], errors="coerce")
    elif "Date" in work.columns:
        dt_index = pd.to_datetime(work["Date"], errors="coerce")
    else:
        return pd.Series(dtype=float)

    series = pd.Series(pd.to_numeric(work[close_col], errors="coerce").values, index=dt_index)
    series = series.dropna()
    series = series[~series.index.isna()].sort_index()
    return series
