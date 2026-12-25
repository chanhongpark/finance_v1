"""
Hybrid Market Data Provider: FinanceDataReader-first + KIS real-time stitching.

Design goals:
1. Stage 1 (Universe Screening): 0 KIS API calls! Uses FinanceDataReader in parallel
   with incremental local cache (`data/shared/ohlcv/`).
2. Stage 2 (Final Candidates & Open Lots): Fetches live quote from KIS API only for
   the small set of candidate/held symbols (with short TTL cache) and stitches today's
   candle onto the cached OHLCV DataFrame during active sessions (or post-close lag).
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from core.data.cache_store import SharedMarketCache, has_overlap_price_divergence
from core.indicators import normalize_ohlcv
from core.market_calendar import (
    US_EASTERN,
    is_market_regular_session_open,
    last_closed_session,
    market_now,
    regular_session_elapsed_minutes,
)

logger = logging.getLogger(__name__)


def _backfill_yahoo_tail_close(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    """
    Work around a Yahoo Finance `/v8/finance/chart` quirk where the latest closed US daily bar
    has `open/high/low/volume` populated while `indicators.quote[0].close[-1]` is `null` (`NaN`),
    even though `meta.regularMarketPrice` already holds the official closing price for that date.
    """
    if df is None or df.empty or "Close" not in df.columns or not pd.isna(df["Close"].iloc[-1]):
        return df
    last_idx = df.index[-1]
    last_ts = pd.to_datetime(last_idx if isinstance(df.index, pd.DatetimeIndex) else df.iloc[-1].get("Date"), errors="coerce")
    if pd.isna(last_ts):
        return df
    try:
        import requests

        yahoo_sym = str(symbol or "").strip().upper().replace(".", "-")
        resp = requests.get(
            f"https://query2.finance.yahoo.com/v8/finance/chart/{yahoo_sym}?range=5d&interval=1d",
            headers={"user-agent": "Mozilla/5.0"},
            timeout=5.0,
        )
        resp.raise_for_status()
        results = (resp.json().get("chart") or {}).get("result") or []
        if not results:
            return df
        meta = results[0].get("meta") or {}
        price = float(meta.get("regularMarketPrice") or 0.0)
        mkt_ts = meta.get("regularMarketTime")
        if price <= 0 or mkt_ts is None:
            return df
        meta_date_et = datetime.fromtimestamp(int(mkt_ts), tz=timezone.utc).astimezone(US_EASTERN).date()
        if meta_date_et != last_ts.date():
            return df
        out = df.copy()
        out.loc[last_idx, "Close"] = price
        return out
    except Exception as exc:
        logger.debug("Yahoo meta close backfill failed for %s: %s", symbol, exc)
        return df


def _default_fdr_reader(symbol: str, start: str, end: str) -> pd.DataFrame:
    import FinanceDataReader as fdr

    req_end = end
    # FinanceDataReader routes non-KRX (US) symbols to Yahoo Finance, whose `end` date is exclusive.
    # Request end + 1 day so the inclusive `end` closing bar is returned (caller still caps <= end).
    sym = str(symbol or "").strip()
    is_us_like = not (sym.isdigit() and len(sym) == 6)
    if end and is_us_like:
        try:
            req_end = (date.fromisoformat(str(end)[:10]) + timedelta(days=1)).strftime("%Y-%m-%d")
        except ValueError:
            req_end = end
    df = fdr.DataReader(symbol, start, req_end)
    if is_us_like:
        df = _backfill_yahoo_tail_close(sym, df)
    return df


_FDR_KRX_CACHE_URL = (
    "https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/refs/heads/master/data/listing/krx/{day}.csv"
)
_KRX_MARKET_IDS: Dict[str, Optional[str]] = {"KRX": None, "KOSPI": "STK", "KOSDAQ": "KSQ", "KONEX": "KNX"}


def _fdr_krx_cache_listing(market: str, today: Optional[date] = None, max_back_days: int = 10) -> pd.DataFrame:
    """
    Read the most recent available KRX listing CSV from FinanceDataReader's GitHub cache.

    `fdr.StockListing("KRX")` only requests the CSV for KRX's current business date; that file
    is published some time after the session, so the call 404s until then. Walk back day by day.
    """
    mkt = market.upper()
    if mkt not in _KRX_MARKET_IDS:
        raise ValueError(f"Unsupported KRX market: {market}")
    mkt_id = _KRX_MARKET_IDS[mkt]
    start = today or market_now("KR").date()
    last_exc: Optional[Exception] = None
    for offset in range(max_back_days + 1):
        day = start - timedelta(days=offset)
        if day.weekday() >= 5:
            continue
        try:
            df = pd.read_csv(
                _FDR_KRX_CACHE_URL.format(day=day.strftime("%Y-%m-%d")),
                dtype={"Code": str, "MarketId": str},
            )
        except Exception as exc:
            last_exc = exc
            continue
        if mkt_id is not None and "MarketId" in df.columns:
            df = df[df["MarketId"] == mkt_id].reset_index(drop=True)
        logger.info("Loaded %s listing from FDR cache snapshot %s", mkt, day)
        return df
    raise RuntimeError(f"No FDR KRX listing snapshot in the last {max_back_days} days") from last_exc


def _default_fdr_listing(market: str) -> pd.DataFrame:
    import FinanceDataReader as fdr
    try:
        return fdr.StockListing(market)
    except Exception as exc:
        if market.upper() not in _KRX_MARKET_IDS:
            raise
        logger.info("fdr.StockListing(%s) failed (%s); falling back to previous FDR cache snapshot", market, exc)
        return _fdr_krx_cache_listing(market)


_COMMON_US_NAMES: Dict[str, str] = {
    "TQQQ": "ProShares UltraPro QQQ",
    "SOXL": "Direxion Daily Semiconductor Bull 3X",
    "SQQQ": "ProShares UltraPro Short QQQ",
    "SOXS": "Direxion Daily Semiconductor Bear 3X",
    "UPRO": "ProShares UltraPro S&P500",
    "TMF": "Direxion Daily 20+ Yr Treasury Bull 3X",
    "QLD": "ProShares Ultra QQQ",
    "SSO": "ProShares Ultra S&P500",
    "QQQ": "Invesco QQQ Trust",
    "SPY": "SPDR S&P 500 ETF",
    "VOO": "Vanguard S&P 500 ETF",
    "VTI": "Vanguard Total Stock Market ETF",
    "SCHD": "Schwab US Dividend Equity ETF",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "TSLA": "Tesla",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet",
    "META": "Meta Platforms",
}


class HybridMarketDataProvider:
    """
    Minimizes KIS API usage by serving historical OHLCV & listings from
    FinanceDataReader + incremental cache, reserving KIS for live quotes.
    """

    def __init__(
        self,
        cache: Optional[SharedMarketCache] = None,
        kis_client: Optional[Any] = None,
        fdr_reader: Optional[Callable[[str, str, str], pd.DataFrame]] = None,
        fdr_listing_fn: Optional[Callable[[str], pd.DataFrame]] = None,
        quote_ttl_seconds: float = 30.0,
        quote_failure_backoff_seconds: float = 120.0,
        max_workers: int = 8,
        holiday_recheck_seconds: float = 4 * 3600.0,
        post_close_recheck_seconds: float = 15 * 60.0,
        split_divergence_threshold: float = 0.01,
        fundamental_provider: Optional[Any] = None,
    ) -> None:
        self.cache = cache or SharedMarketCache()
        self.kis_client = kis_client
        # Optional 3증 fundamentals source (e.g. NaverFundamentalProvider) used by Fujimoto 1:2:6 screening
        self.fundamental_provider = fundamental_provider
        self._fdr_reader = fdr_reader or _default_fdr_reader
        self._fdr_listing_fn = fdr_listing_fn or _default_fdr_listing
        self.quote_ttl_seconds = quote_ttl_seconds
        self.quote_failure_backoff_seconds = quote_failure_backoff_seconds
        self._quote_lock = threading.Lock()
        self._quote_failures: Dict[Tuple[str, str], float] = {}
        self._inflight_quotes: Dict[Tuple[str, str], threading.Event] = {}
        self.max_workers = max_workers
        self.holiday_recheck_seconds = holiday_recheck_seconds
        self.post_close_recheck_seconds = post_close_recheck_seconds
        self.split_divergence_threshold = split_divergence_threshold
        self._quote_cache: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
        self._symbol_names: Dict[Tuple[str, str], str] = {
            ("US", sym): name for sym, name in _COMMON_US_NAMES.items()
        }
        self._missing_names: set[Tuple[str, str]] = set()
        self._kr_names_loaded: bool = False

    def get_krx_listing(self) -> List[Dict[str, Any]]:
        """Return cached KRX symbol listing (0 KIS API calls)."""
        cached = self.cache.load_listing("KRX")
        if cached is not None:
            return cached
        try:
            df = self._fdr_listing_fn("KRX")
            records: List[Dict[str, Any]] = []
            for _, row in df.iterrows():
                code = str(row.get("Code", row.get("Symbol", ""))).strip()
                name = str(row.get("Name", "")).strip()
                mkt = str(row.get("Market", "")).strip()
                if code and name:
                    records.append({"symbol": code, "name": name, "market_group": mkt})
            if records:
                self.cache.save_listing(records, "KRX")
                return records
        except Exception as exc:
            logger.warning("Failed to fetch KRX listing via FinanceDataReader: %s", exc)
        # Fall back to an expired local listing rather than losing all symbol names
        return self.cache.load_listing("KRX", max_age_seconds=float("inf")) or []

    def get_krx_etf_listing(self) -> List[Dict[str, Any]]:
        """Return cached KRX ETF listing (0 KIS API calls)."""
        cached = self.cache.load_listing("KRX_ETF")
        if cached is not None:
            return cached
        try:
            df = self._fdr_listing_fn("ETF/KR")
            records: List[Dict[str, Any]] = []
            for _, row in df.iterrows():
                code = str(row.get("Symbol", row.get("Code", ""))).strip()
                name = str(row.get("Name", "")).strip()
                if code and name:
                    records.append({"symbol": code, "name": name, "market_group": "ETF"})
            if records:
                self.cache.save_listing(records, "KRX_ETF")
                return records
        except Exception as exc:
            logger.warning("Failed to fetch KRX ETF listing via FinanceDataReader: %s", exc)
        return self.cache.load_listing("KRX_ETF", max_age_seconds=float("inf")) or []

    @staticmethod
    def _normalize_symbol(symbol: str, market: str) -> str:
        sym = str(symbol).strip().upper()
        if market.upper() == "KR" and sym.isdigit() and len(sym) < 6:
            return sym.zfill(6)
        return sym

    def _fetch_kr_name_from_naver(self, norm_sym: str) -> str:
        """Fallback lookup via Naver mobile stock API (works reliably from overseas IPs / Streamlit Cloud)."""
        try:
            import requests

            resp = requests.get(
                f"https://m.stock.naver.com/api/stock/{norm_sym}/basic",
                timeout=3.0,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if resp.status_code == 200:
                data = resp.json()
                name = str(data.get("stockName", "")).strip()
                if name:
                    return name
        except Exception as exc:
            logger.debug("Naver stock name lookup failed for %s: %s", norm_sym, exc)
        return ""

    def _fetch_us_name_from_yahoo(self, norm_sym: str) -> str:
        """Fallback lookup for US ticker display names via Yahoo Finance chart metadata."""
        try:
            import requests

            yahoo_sym = str(norm_sym or "").strip().upper().replace(".", "-")
            resp = requests.get(
                f"https://query2.finance.yahoo.com/v8/finance/chart/{yahoo_sym}?range=1d&interval=1d",
                timeout=3.0,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if resp.status_code == 200:
                results = (resp.json().get("chart") or {}).get("result") or []
                if results:
                    meta = results[0].get("meta") or {}
                    name = str(meta.get("longName") or meta.get("shortName") or "").strip()
                    if name:
                        return name
        except Exception as exc:
            logger.debug("Yahoo stock name lookup failed for %s: %s", norm_sym, exc)
        return ""

    def register_symbol_names(self, market: str, names: Dict[str, str]) -> None:
        """Seed or update in-memory symbol -> name mappings (e.g. from KIS holdings)."""
        mkt = market.upper()
        for sym, name in names.items():
            s = self._normalize_symbol(sym, mkt)
            n = str(name).strip()
            if s and n:
                self._symbol_names[(mkt, s)] = n
                self._missing_names.discard((mkt, s))

    def _ensure_kr_names_loaded(self) -> None:
        if self._kr_names_loaded:
            return
        self._kr_names_loaded = True
        for rec in self.get_krx_listing():
            code = self._normalize_symbol(rec["symbol"], "KR")
            self._symbol_names[("KR", code)] = str(rec["name"]).strip()
        for rec in self.get_krx_etf_listing():
            code = self._normalize_symbol(rec["symbol"], "KR")
            self._symbol_names.setdefault(("KR", code), str(rec["name"]).strip())

    def get_symbol_name(self, symbol: str, market: str = "KR") -> str:
        """Resolve display name for a KR/US symbol using cached listings + Naver/Yahoo fallback."""
        mkt = market.upper()
        sym = self._normalize_symbol(symbol, mkt)
        if not sym:
            return ""
        if mkt == "KR":
            self._ensure_kr_names_loaded()
        cached = self._symbol_names.get((mkt, sym))
        if cached:
            return cached
        if (mkt, sym) not in self._missing_names and self._fdr_listing_fn is _default_fdr_listing:
            if mkt == "KR":
                naver_name = self._fetch_kr_name_from_naver(sym)
                if naver_name:
                    self._symbol_names[(mkt, sym)] = naver_name
                    return naver_name
                self._missing_names.add((mkt, sym))
            elif mkt == "US":
                yahoo_name = self._fetch_us_name_from_yahoo(sym)
                if yahoo_name:
                    self._symbol_names[(mkt, sym)] = yahoo_name
                    return yahoo_name
                self._missing_names.add((mkt, sym))
        return ""

    def format_symbol_display(self, symbol: str, market: str = "KR") -> str:
        """Format symbol with its human-readable name (e.g. '삼성전자 (005930)')."""
        mkt = market.upper()
        sym = self._normalize_symbol(symbol, mkt)
        name = self.get_symbol_name(sym, mkt)
        if not name or name.upper() == sym:
            return sym
        if mkt == "KR":
            return f"{name} ({sym})"
        return f"{sym} ({name})"

    @staticmethod
    def _parse_ymd(val: Any) -> Optional[date]:
        if not val:
            return None
        try:
            return datetime.strptime(str(val)[:10], "%Y-%m-%d").date()
        except ValueError:
            return None

    def get_daily_ohlcv(
        self,
        symbol: str,
        market: str = "KR",
        lookback_days: int = 420,
        as_of: Optional[date] = None,
        include_live_quote: bool = False,
        now: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Fetch daily OHLCV using incremental local cache + FinanceDataReader.

        - Normalizes KR symbols to 6 digits so cache keys never fragment.
        - Fetches only completed sessions up to `last_closed_session(market)` (or explicit `as_of`),
          preventing incomplete intraday bars from being frozen in disk cache.
        - Backfills older history when a caller requests a wider `lookback_days` than cached.
        - Detects stock splits / adjusted-price revisions on overlapping bars (>= 1% close diff)
          and re-fetches full history to keep series consistent.
        - Records sidecar `checked_at` metadata to avoid repeated FDR calls on unscheduled holidays.
        - Slices returned DataFrame to the requested `lookback_days` window.
        - Stitches KIS live quote only during the market's regular trading session (using market local date),
          unless `as_of` is explicitly supplied.
        """
        mkt = market.upper()
        fetch_sym = self._normalize_symbol(symbol, mkt)
        local_now = market_now(mkt, dt=now)
        target_end = as_of if as_of is not None else last_closed_session(mkt, dt=now)
        start_dt = target_end - timedelta(days=lookback_days)
        target_end_str = target_end.strftime("%Y-%m-%d")
        start_dt_str = start_dt.strftime("%Y-%m-%d")
        now_epoch = now.timestamp() if now is not None else time.time()

        cached_df = self.cache.load_ohlcv(mkt, fetch_sym)
        meta = self.cache.load_ohlcv_meta(mkt, fetch_sym)

        need_head = False
        need_tail = False
        first_cached_dt: Optional[date] = None
        last_cached_dt: Optional[date] = None
        fetched_from_dt = self._parse_ymd(meta.get("fetched_from"))

        # Shorter recheck cooldown right after close on a trading day (for FDR closing-bar publication lag)
        is_post_close_window = (
            as_of is None
            and target_end == local_now.date()
            and local_now.hour < 19
        )
        effective_recheck_seconds = (
            self.post_close_recheck_seconds if is_post_close_window else self.holiday_recheck_seconds
        )

        if cached_df is None or cached_df.empty:
            need_head = True
            need_tail = True
        else:
            first_cached_dt = self._parse_ymd(cached_df["date"].iloc[0])
            last_cached_dt = self._parse_ymd(cached_df["date"].iloc[-1])

            # Check if caller asks for earlier history than what is cached (with 7-day holiday buffer)
            if first_cached_dt is None or (
                first_cached_dt > start_dt + timedelta(days=7)
                and (fetched_from_dt is None or fetched_from_dt > start_dt)
            ):
                need_head = True

            # Check if newer completed sessions are missing
            if last_cached_dt is None or last_cached_dt < target_end:
                if (
                    as_of is None
                    and meta.get("checked_target_date") == target_end_str
                    and (mkt != "US" or meta.get("us_end_fix") == 2)
                    and (now_epoch - float(meta.get("checked_at", 0.0) or 0.0)) < effective_recheck_seconds
                ):
                    need_tail = False
                else:
                    need_tail = True

        def _fetch_fdr_capped(f_start: date, f_end: date) -> pd.DataFrame:
            raw = self._fdr_reader(
                fetch_sym,
                f_start.strftime("%Y-%m-%d"),
                f_end.strftime("%Y-%m-%d"),
            )
            if raw is None or raw.empty:
                return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
            norm = normalize_ohlcv(raw)
            if norm.empty:
                return norm
            # Never persist incomplete intraday bars beyond target_end
            end_cap = f_end.strftime("%Y-%m-%d")
            return norm[norm["date"] <= end_cap].reset_index(drop=True)

        df = cached_df
        if need_head or need_tail:
            fdr_succeeded = False
            split_detected = False
            incoming: Optional[pd.DataFrame] = None
            full_refetch_df: Optional[pd.DataFrame] = None
            refetch_start: Optional[date] = None
            is_full_fetch = cached_df is None or cached_df.empty or need_head

            try:
                if is_full_fetch:
                    incoming = _fetch_fdr_capped(start_dt, target_end)
                    fdr_succeeded = True
                else:
                    assert last_cached_dt is not None
                    inc_start = max(start_dt, last_cached_dt - timedelta(days=2))
                    incoming = _fetch_fdr_capped(inc_start, target_end)
                    if not incoming.empty and has_overlap_price_divergence(
                        cached_df, incoming, threshold=self.split_divergence_threshold
                    ):
                        split_detected = True
                        logger.warning(
                            "Price divergence (possible split/revision) detected for %s (%s); refetching full history",
                            fetch_sym,
                            mkt,
                        )
                        refetch_start = min(start_dt, first_cached_dt) if first_cached_dt else start_dt
                        full_refetch_df = _fetch_fdr_capped(refetch_start, target_end)
                    fdr_succeeded = True
            except Exception as exc:
                logger.warning("FinanceDataReader failed for %s (%s): %s", fetch_sym, mkt, exc)

            if not fdr_succeeded and split_detected:
                # Never return stale pre-split cache when a split was already detected
                # (live-quote stitching would mix pre-split history with post-split price).
                return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

            if fdr_succeeded:
                try:
                    should_update_meta = True
                    if is_full_fetch:
                        if incoming is not None and not incoming.empty:
                            if (
                                cached_df is not None
                                and not cached_df.empty
                                and not has_overlap_price_divergence(
                                    cached_df, incoming, threshold=self.split_divergence_threshold
                                )
                            ):
                                df = self.cache.merge_and_save_ohlcv(mkt, fetch_sym, cached_df, incoming)
                            else:
                                df = self.cache.save_ohlcv(mkt, fetch_sym, incoming)
                            effective_from = min(start_dt, fetched_from_dt) if fetched_from_dt else start_dt
                            meta["fetched_from"] = effective_from.strftime("%Y-%m-%d")
                    elif split_detected:
                        # Only replace cache if full refetch actually returned data; otherwise leave
                        # existing cache & meta untouched and return empty so callers skip this tick safely.
                        if full_refetch_df is not None and not full_refetch_df.empty:
                            df = self.cache.save_ohlcv(mkt, fetch_sym, full_refetch_df)
                            if refetch_start is not None:
                                meta["fetched_from"] = refetch_start.strftime("%Y-%m-%d")
                        else:
                            logger.warning(
                                "Full refetch after split detection returned empty for %s (%s); skipping symbol this run",
                                fetch_sym,
                                mkt,
                            )
                            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
                    elif incoming is not None and not incoming.empty:
                        df = self.cache.merge_and_save_ohlcv(mkt, fetch_sym, cached_df, incoming)

                    if should_update_meta and df is not None and not df.empty:
                        meta["checked_at"] = now_epoch
                        meta["checked_target_date"] = target_end_str
                        if mkt == "US":
                            meta["us_end_fix"] = 2
                        self.cache.save_ohlcv_meta(mkt, fetch_sym, meta)
                except Exception as exc:
                    logger.warning("OHLCV cache write failed for %s (%s): %s", fetch_sym, mkt, exc)
                    if split_detected:
                        if full_refetch_df is not None and not full_refetch_df.empty:
                            df = full_refetch_df
                        else:
                            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
                    elif incoming is not None and not incoming.empty:
                        df = normalize_ohlcv(
                            pd.concat([cached_df, incoming], ignore_index=True)
                            if (cached_df is not None and not cached_df.empty and not is_full_fetch)
                            else incoming
                        )

        if df is None or df.empty:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

        # Slice strictly to [start_dt, target_end] while keeping full history on disk
        df = df[(df["date"] >= start_dt_str) & (df["date"] <= target_end_str)].reset_index(drop=True)

        if include_live_quote:
            if as_of is not None:
                stitch_day, require_vol, mode = as_of.strftime("%Y-%m-%d"), False, "intraday"
            else:
                # Pass the caller's `now` (None for live callers) so the plan is evaluated at stitch time,
                # after the FDR fetch/cache write, not at the function's start (`local_now`).
                stitch_day, require_vol, mode = self.resolve_live_stitch_plan(df, market=mkt, now=now)
            if stitch_day is not None:
                live_quote = self.get_live_quote(fetch_sym, market=mkt)
                if live_quote and self.quote_passes_volume_rule(live_quote, require_vol, mode):
                    df = self.stitch_live_quote(df, live_quote, today_str=stitch_day)

        return df

    def get_batch_daily_ohlcv(
        self,
        symbols: Sequence[str],
        market: str = "KR",
        lookback_days: int = 420,
        as_of: Optional[date] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Stage 1 high-speed parallel OHLCV loader using FinanceDataReader + incremental cache.
        Makes 0 KIS API calls.
        """
        results: Dict[str, pd.DataFrame] = {}
        unique_symbols = list(dict.fromkeys(symbols))
        if not unique_symbols:
            return results

        total = len(unique_symbols)
        completed = 0
        workers = min(self.max_workers, total)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(
                    self.get_daily_ohlcv,
                    sym,
                    market,
                    lookback_days,
                    as_of,
                    False,
                ): sym
                for sym in unique_symbols
            }
            for fut in as_completed(future_map):
                sym = future_map[fut]
                try:
                    df = fut.result()
                    if not df.empty:
                        results[sym] = df
                except Exception as exc:
                    logger.warning("Batch OHLCV failed for %s: %s", sym, exc)
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total)
        return results

    def get_live_quote(
        self,
        symbol: str,
        market: str = "KR",
        *,
        max_wait_seconds: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Stage 2 live quote lookup via KIS API with short TTL cache.
        When `max_wait_seconds` is set, single-flight waiting for an in-flight fetch is capped at that duration.
        """
        if self.kis_client is None:
            return None
        mkt = market.upper()
        norm_sym = self._normalize_symbol(symbol, mkt)
        key = (mkt, norm_sym)
        now = time.monotonic()
        wait_event: Optional[threading.Event] = None
        own_event: Optional[threading.Event] = None
        with self._quote_lock:
            if key in self._quote_cache:
                ts, cached_quote = self._quote_cache[key]
                if (now - ts) < self.quote_ttl_seconds:
                    return dict(cached_quote)

            # Back off after a failure (e.g. KIS read timeout) so one slow symbol does not stall
            # every 1-minute dashboard refresh; callers fall back to their last known price.
            failed_at = self._quote_failures.get(key)
            if failed_at is not None and (now - failed_at) < self.quote_failure_backoff_seconds:
                return None

            # Single-flight deduplication: if another thread is already fetching this symbol, wait for it
            wait_event = self._inflight_quotes.get(key)
            if wait_event is None:
                own_event = threading.Event()
                self._inflight_quotes[key] = own_event

        if wait_event is not None:
            q_to = float(getattr(self.kis_client, "quote_timeout", 5.0) or 5.0)
            t_to = float(getattr(self.kis_client, "timeout", 10.0) or 10.0)
            wait_timeout = max(15.0, q_to * 3.0 + t_to + 5.0)
            if max_wait_seconds is not None:
                wait_timeout = min(wait_timeout, max(0.0, float(max_wait_seconds)))
            if wait_timeout > 0:
                wait_event.wait(timeout=wait_timeout)
            after_wait = time.monotonic()
            with self._quote_lock:
                if key in self._quote_cache:
                    ts, cached_quote = self._quote_cache[key]
                    if (after_wait - ts) < self.quote_ttl_seconds:
                        return dict(cached_quote)
            return None

        try:
            try:
                quote = self.kis_client.get_current_price(norm_sym, market=mkt)
            except Exception as exc:
                logger.warning("KIS live quote failed for %s (%s): %s", norm_sym, mkt, exc)
                quote = None
            done_now = time.monotonic()
            with self._quote_lock:
                if quote:
                    self._quote_cache[key] = (done_now, dict(quote))
                    self._quote_failures.pop(key, None)
                else:
                    self._quote_failures[key] = done_now
            return quote
        finally:
            if own_event is not None:
                with self._quote_lock:
                    if self._inflight_quotes.get(key) is own_event:
                        self._inflight_quotes.pop(key, None)
                own_event.set()

    @staticmethod
    def _resolve_live_stitch_date(
        df: Optional[pd.DataFrame],
        market: str = "KR",
        *,
        as_of: Optional[date] = None,
        now: Optional[datetime] = None,
    ) -> Tuple[Optional[str], bool]:
        """
        Return `(stitch_day, require_positive_volume)`:
        - `stitch_day`: YYYY-MM-DD session date to stitch, or None if stitching should be skipped.
        - `require_positive_volume`: True on post-close gap fills AND once >= 5 minutes have elapsed
          in the regular session, so halted/untraded stocks (volume == 0) do not get a flat synthetic
          candle while quotes in the opening 5 minutes (before first print) are still accepted.
        """
        if as_of is not None:
            return as_of.strftime("%Y-%m-%d"), False

        mkt = market.upper()
        local_today = market_now(mkt, dt=now).date()
        local_today_str = local_today.strftime("%Y-%m-%d")

        if is_market_regular_session_open(mkt, dt=now):
            session = regular_session_elapsed_minutes(mkt, dt=now)
            elapsed = session[0] if session is not None else 0.0
            return local_today_str, (elapsed >= 5.0)

        # Post-close gap fill: today was a real trading day and regular session has closed,
        # but cached FDR data doesn't have today's bar yet -> KIS quote has today's closing price.
        if last_closed_session(mkt, dt=now) == local_today:
            work = normalize_ohlcv(df) if (df is not None and not df.empty) else None
            last_bar_date = str(work["date"].iloc[-1]) if (work is not None and not work.empty) else ""
            if last_bar_date < local_today_str:
                return local_today_str, True

        return None, False

    def resolve_live_stitch_plan(
        self,
        df: Optional[pd.DataFrame],
        market: str = "KR",
        *,
        now: Optional[datetime] = None,
    ) -> Tuple[Optional[str], bool, str]:
        """
        Public helper returning `(stitch_day, require_positive_volume, mode)` where `mode` is
        `"intraday"`, `"post_close"`, or `""` when no live stitch applies.
        Evaluates against a single `market_now` timestamp so boundary transitions (e.g. 15:30)
        cannot produce a mismatched date and mode.
        """
        mkt = market.upper()
        effective_now = market_now(mkt, dt=now)
        stitch_day, require_vol = self._resolve_live_stitch_date(df, market=mkt, now=effective_now)
        if stitch_day is None:
            return None, False, ""
        mode = "intraday" if is_market_regular_session_open(mkt, dt=effective_now) else "post_close"
        return stitch_day, require_vol, mode

    @staticmethod
    def quote_passes_volume_rule(
        live_quote: Dict[str, Any],
        require_vol: bool,
        mode: str,
        *,
        allow_missing_volume: bool = False,
    ) -> bool:
        """
        Single source of truth for the live-stitch volume guard across all paths
        (`get_daily_ohlcv`, `stitch_live_quote_if_applicable`, `stitch_live_quote_on_demand`, and UI popups):
        - When `require_vol` is False (e.g. first 5 minutes of regular session): always passes.
        - On `post_close` gap fills: strictly requires `volume > 0` (a missing key counts as 0).
        - On `intraday` (>= 5 min elapsed): requires `volume > 0` so halted stocks get no flat synthetic
          candle. A missing `"volume"` key counts as 0 unless the caller opts in with
          `allow_missing_volume=True` (dashboard price-only fallback, where volume is genuinely unknown).
        """
        if not require_vol:
            return True
        vol = float(live_quote.get("volume", 0.0) or 0.0)
        if mode == "post_close":
            return vol > 0
        if allow_missing_volume and "volume" not in live_quote:
            return True
        return vol > 0

    def stitch_live_quote_if_applicable(
        self,
        df: pd.DataFrame,
        live_quote: Dict[str, Any],
        market: str = "KR",
        *,
        as_of: Optional[date] = None,
        now: Optional[datetime] = None,
        allow_missing_volume: bool = False,
    ) -> pd.DataFrame:
        """
        Stitch a KIS live quote onto `df` ONLY when it represents a valid session candle.
        Never adds a fake candle on pre-market, weekends, or market holidays.
        Uses `quote_passes_volume_rule` for consistent volume enforcement across all paths;
        `allow_missing_volume=True` lets a price-only quote (no `"volume"` key) stitch intraday.
        """
        if not live_quote or float(live_quote.get("price", 0.0) or 0.0) <= 0:
            return df
        if as_of is not None:
            stitch_day, require_vol, mode = as_of.strftime("%Y-%m-%d"), False, "intraday"
        else:
            stitch_day, require_vol, mode = self.resolve_live_stitch_plan(df, market=market, now=now)
        if stitch_day is None:
            return df
        if not self.quote_passes_volume_rule(
            live_quote, require_vol, mode, allow_missing_volume=allow_missing_volume
        ):
            return df
        return self.stitch_live_quote(df, live_quote, today_str=stitch_day)

    def stitch_live_quote_on_demand(
        self,
        df: pd.DataFrame,
        symbol: str,
        market: str = "KR",
        *,
        now: Optional[datetime] = None,
        max_wait_seconds: float = 2.0,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Public single-decision helper: resolves the session stitch plan once, fetches a live quote
        only when applicable, and stitches today's full OHLCV candle using that same resolved date.
        Enforces `quote_passes_volume_rule` (volume > 0 on post-close gap fills and once >= 5 minutes
        have elapsed in the regular session; opening 5 minutes before first print are allowed).

        Note: `max_wait_seconds` caps single-flight waiting for another thread's in-flight request;
        an actual HTTP call initiated by this thread still uses `kis_client.quote_timeout`.
        Returns `(result_df, stitch_mode)` where `stitch_mode` is `"intraday"`, `"post_close"`,
        `"rejected_zero_vol"`, or `""` (not stitched).
        """
        if self.kis_client is None or df is None or df.empty:
            return df, ""
        stitch_day, require_vol, mode = self.resolve_live_stitch_plan(df, market=market, now=now)
        if stitch_day is None:
            return df, ""
        quote = self.get_live_quote(symbol, market=market, max_wait_seconds=max_wait_seconds)
        if not quote or float(quote.get("price", 0.0) or 0.0) <= 0:
            return df, ""
        if not self.quote_passes_volume_rule(quote, require_vol, mode):
            return df, "rejected_zero_vol"
        return self.stitch_live_quote(df, quote, today_str=stitch_day), mode

    @staticmethod
    def stitch_live_quote(
        df: pd.DataFrame,
        live_quote: Dict[str, Any],
        today_str: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Merge today's real-time KIS quote onto the end of a historical OHLCV DataFrame.
        """
        work = normalize_ohlcv(df)
        price = float(live_quote.get("price", 0.0) or 0.0)
        if price <= 0:
            return work

        day = today_str or date.today().strftime("%Y-%m-%d")
        open_p = float(live_quote.get("open", price) or price)
        high_p = max(float(live_quote.get("high", price) or price), price)
        low_p = min(float(live_quote.get("low", price) or price), price)
        vol = float(live_quote.get("volume", 0.0) or 0.0)

        if not work.empty and str(work["date"].iloc[-1]) == day:
            idx = work.index[-1]
            work.loc[idx, "close"] = price
            work.loc[idx, "high"] = max(float(work.loc[idx, "high"]), high_p)
            work.loc[idx, "low"] = min(float(work.loc[idx, "low"]), low_p)
            if vol > 0:
                work.loc[idx, "volume"] = max(float(work.loc[idx, "volume"]), vol)
        else:
            new_row = pd.DataFrame(
                [{"date": day, "open": open_p, "high": high_p, "low": low_p, "close": price, "volume": vol}]
            )
            work = pd.concat([work, new_row], ignore_index=True)

        return work.reset_index(drop=True)
