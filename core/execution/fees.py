"""
Estimated brokerage commission & securities transaction tax (audit H-1).

KR securities transaction tax (매도 시 부과, 손익과 무관) by market segment and year:
- 2026~ : KOSPI 0.05% 거래세 + 0.15% 농어촌특별세 = 0.20% · KOSDAQ / K-OTC 0.20% · KONEX 0.10%
- 2025  : KOSPI 0.00% + 0.15% = 0.15% · KOSDAQ 0.15% · KONEX 0.10%
- ETF / ETN: 증권거래세 면제 (0%)
Unknown segments fall back to the KOSPI/KOSDAQ rate (conservative). Tax is truncated to whole KRW.
"""
from __future__ import annotations

import math
import time
from datetime import date
from typing import Any, Callable, Dict, Optional, Tuple

KR_FEE_RATE = 0.00015      # 0.015% KIS online KR commission (estimate)
US_FEE_RATE = 0.0025       # 0.25% KIS standard US commission (estimate)
US_SELL_TAX_RATE = 0.0

# year -> segment -> rate
_KR_SELL_TAX_TABLE: Dict[int, Dict[str, float]] = {
    2025: {"KOSPI": 0.0015, "KOSDAQ": 0.0015, "KOTC": 0.0015, "KONEX": 0.0010},
    2026: {"KOSPI": 0.0020, "KOSDAQ": 0.0020, "KOTC": 0.0020, "KONEX": 0.0010},
}
_TAX_EXEMPT_SEGMENTS = {"ETF", "ETN"}

SegmentResolver = Callable[[str], str]


def normalize_kr_segment(raw: Any) -> str:
    s = str(raw or "").strip().upper().replace(" ", "")
    if not s:
        return "UNKNOWN"
    if s in _TAX_EXEMPT_SEGMENTS:
        return s
    if "KONEX" in s:
        return "KONEX"
    if "KOSDAQ" in s:
        return "KOSDAQ"
    if "KOSPI" in s or s == "STK":
        return "KOSPI"
    if "OTC" in s:
        return "KOTC"
    return "UNKNOWN"


def kr_sell_tax_rate(segment: str, on_date: Optional[date] = None) -> float:
    seg = normalize_kr_segment(segment)
    if seg in _TAX_EXEMPT_SEGMENTS:
        return 0.0
    year = (on_date or date.today()).year
    years = sorted(_KR_SELL_TAX_TABLE)
    applicable = [y for y in years if y <= year]
    table = _KR_SELL_TAX_TABLE[applicable[-1] if applicable else years[0]]
    return table.get(seg, table["KOSPI"])


_SEGMENT_MAP_TTL_SECONDS = 3600.0
_segment_map_state: Dict[str, Any] = {"loaded_at": 0.0, "map": {}}


def _cached_listing_segments() -> Dict[str, str]:
    """symbol -> segment from the locally cached FinanceDataReader listings (no network, refreshed hourly)."""
    now = time.monotonic()
    if _segment_map_state["map"] and (now - _segment_map_state["loaded_at"]) < _SEGMENT_MAP_TTL_SECONDS:
        return _segment_map_state["map"]

    from core.data.cache_store import SharedMarketCache

    cache = SharedMarketCache()
    mapping: Dict[str, str] = {}
    for listing_key in ("KRX", "KRX_ETF"):
        try:
            rows = cache.load_listing(listing_key, max_age_seconds=float("inf")) or []
        except Exception:
            rows = []
        for r in rows:
            sym = str(r.get("symbol", "")).strip()
            if sym:
                mapping[sym] = normalize_kr_segment(r.get("market_group", "ETF" if listing_key == "KRX_ETF" else ""))
    _segment_map_state["map"] = mapping
    _segment_map_state["loaded_at"] = now
    return mapping


def default_kr_segment_resolver(symbol: str) -> str:
    sym = str(symbol or "").strip()
    if sym.isdigit() and len(sym) < 6:
        sym = sym.zfill(6)
    return _cached_listing_segments().get(sym, "UNKNOWN")


def estimate_fee_and_tax(
    market: str,
    is_sell: bool,
    qty: int,
    price: float,
    *,
    symbol: str = "",
    trade_date: Optional[date] = None,
    segment_resolver: Optional[SegmentResolver] = None,
    broker_fee: Optional[float] = None,
    broker_tax: Optional[float] = None,
) -> Tuple[float, float]:
    """Return (fee, tax). Broker-reported values (when present) take precedence over estimates."""
    if broker_fee is not None or broker_tax is not None:
        return round(float(broker_fee or 0.0), 4), round(float(broker_tax or 0.0), 4)

    gross = max(0, int(qty)) * float(price)
    if market.upper() == "KR":
        fee = round(gross * KR_FEE_RATE, 2)
        tax = 0.0
        if is_sell:
            resolver = segment_resolver or default_kr_segment_resolver
            try:
                segment = resolver(symbol) if symbol else "UNKNOWN"
            except Exception:
                segment = "UNKNOWN"
            tax = float(math.floor(gross * kr_sell_tax_rate(segment, trade_date)))
        return fee, tax

    fee = round(gross * US_FEE_RATE, 4)
    tax = round(gross * US_SELL_TAX_RATE, 4) if is_sell else 0.0
    return fee, tax
