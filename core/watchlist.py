"""
Watchlist management & on-demand 10-trading-day recommendation replay (KR & US, excluding US Infinite Buying).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from core.algorithms import Algorithm
from core.indicators import normalize_ohlcv

EXCLUDED_ALGO_IDS = frozenset({"us_infinite_buying"})
WATCHLIST_REPLAY_DAYS = 10
WATCHLIST_LOOKBACK_DAYS = 450


@dataclass
class DailyRecommendationPoint:
    date: str
    close: float
    has_signal: bool
    action: str = ""
    score: float = 0.0
    price: float = 0.0
    reason_text: str = ""
    conditions: List[Dict[str, Any]] = field(default_factory=list)


def normalize_market(market: str) -> str:
    return str(market or "").strip().upper()


def normalize_symbol(symbol: str, market: str) -> str:
    s = str(symbol or "").strip()
    if normalize_market(market) == "US":
        return s.upper()
    return s


def make_watch_id(market: str, symbol: str, algo_id: str) -> str:
    mkt = normalize_market(market)
    sym = normalize_symbol(symbol, mkt)
    return f"{mkt}:{sym}:{str(algo_id or '').strip()}"


def is_watchlist_supported(algo_id: str) -> bool:
    aid = str(algo_id or "").strip()
    return bool(aid) and aid not in EXCLUDED_ALGO_IDS


def load_watchlist_items(sheet: Any, use_cache: bool = True) -> List[Dict[str, Any]]:
    raw = sheet.load_watchlist(use_cache=use_cache)
    items: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for row in raw:
        algo_id = str(row.get("algo_id", "") or "").strip()
        mkt = normalize_market(str(row.get("market", "") or ""))
        sym = normalize_symbol(str(row.get("symbol", "") or ""), mkt)
        if not sym or not mkt or not is_watchlist_supported(algo_id):
            continue
        wid = str(row.get("watch_id", "") or "").strip() or make_watch_id(mkt, sym, algo_id)
        if wid in seen:
            continue
        seen.add(wid)
        added_price = row.get("added_price", "")
        try:
            added_price_val: Any = round(float(added_price), 4) if str(added_price).strip() != "" else ""
        except (TypeError, ValueError):
            added_price_val = ""
        items.append(
            {
                "watch_id": wid,
                "symbol": sym,
                "market": mkt,
                "algo_id": algo_id,
                "added_at": str(row.get("added_at", "") or "").strip(),
                "added_price": added_price_val,
                "memo": str(row.get("memo", "") or "").strip(),
            }
        )
    return items


def is_watchlisted(items: List[Dict[str, Any]], market: str, symbol: str, algo_id: str) -> bool:
    wid = make_watch_id(market, symbol, algo_id)
    return any(str(item.get("watch_id", "")) == wid for item in items)


def toggle_watchlist_item(
    sheet: Any,
    symbol: str,
    market: str,
    algo_id: str,
    added_price: Optional[float] = None,
    memo: str = "",
) -> Tuple[bool, str]:
    """
    Add or remove a watchlist item in the personal Watchlist sheet tab.
    Returns (is_now_added, watch_id). Raises ValueError for unsupported algorithms.
    """
    if not is_watchlist_supported(algo_id):
        raise ValueError(f"관심종목에서 지원하지 않는 알고리즘입니다: {algo_id}")

    mkt = normalize_market(market)
    sym = normalize_symbol(symbol, mkt)
    wid = make_watch_id(mkt, sym, algo_id)

    current = load_watchlist_items(sheet, use_cache=False)
    if any(item["watch_id"] == wid for item in current):
        remaining = [item for item in current if item["watch_id"] != wid]
        sheet.save_watchlist(remaining)
        return False, wid

    price_str = ""
    if added_price is not None:
        try:
            p = float(added_price)
            if p > 0:
                price_str = str(round(p, 4))
        except (TypeError, ValueError):
            price_str = ""

    item = {
        "watch_id": wid,
        "symbol": sym,
        "market": mkt,
        "algo_id": str(algo_id).strip(),
        "added_at": datetime.now().strftime("%Y-%m-%d"),
        "added_price": price_str,
        "memo": str(memo or "").strip(),
    }
    sheet.upsert_watchlist_item(item)
    return True, wid


def _format_date(val: Any) -> str:
    if isinstance(val, pd.Timestamp):
        return val.strftime("%Y-%m-%d")
    s = str(val or "").strip()
    if len(s) >= 10:
        return s[:10]
    return s


def replay_last_n_days(
    algo: Algorithm,
    symbol: str,
    data: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
    n_days: int = WATCHLIST_REPLAY_DAYS,
) -> List[DailyRecommendationPoint]:
    """
    On-demand replay of `algo.evaluate_entry` across the last `n_days` trading days.
    Returns points sorted oldest -> newest.
    """
    if data is None or data.empty or not is_watchlist_supported(algo.id):
        return []
    norm = normalize_ohlcv(data)
    if norm.empty:
        return []

    total = len(norm)
    count = max(1, min(int(n_days), total))
    start_idx = total - count
    points: List[DailyRecommendationPoint] = []

    for idx in range(start_idx, total):
        slice_df = norm.iloc[: idx + 1]
        row = slice_df.iloc[-1]
        date_val = row["date"] if "date" in slice_df.columns else slice_df.index[-1]
        date_str = _format_date(date_val)
        close_px = float(row["close"])

        try:
            sig = algo.evaluate_entry(symbol, slice_df, params=params, extra=None)
        except Exception:
            sig = None

        if sig is not None:
            conds = [c.to_dict() for c in (sig.conditions or [])]
            points.append(
                DailyRecommendationPoint(
                    date=date_str,
                    close=close_px,
                    has_signal=True,
                    action=sig.action.value,
                    score=float(sig.score or 0.0),
                    price=float(sig.price or 0.0),
                    reason_text=str(sig.reason_text or ""),
                    conditions=conds,
                )
            )
        else:
            points.append(
                DailyRecommendationPoint(
                    date=date_str,
                    close=close_px,
                    has_signal=False,
                )
            )

    return points


def summarize_change(points: List[DailyRecommendationPoint]) -> Dict[str, Any]:
    """Summarize the latest day vs. previous day recommendation change and 10-day sparkline."""
    if not points:
        return {
            "label": "데이터 부족",
            "tone": "neutral",
            "latest_score": None,
            "prev_score": None,
            "score_delta": None,
            "latest_close": None,
            "prev_close": None,
            "close_pct": None,
            "added_conditions": [],
            "dropped_conditions": [],
            "spark": "",
            "signal_days": 0,
        }

    latest = points[-1]
    prev = points[-2] if len(points) >= 2 else None
    spark = "".join("🟩" if p.has_signal else "⬜" for p in points)
    signal_days = sum(1 for p in points if p.has_signal)

    close_pct = None
    if prev is not None and prev.close > 0:
        close_pct = (latest.close - prev.close) / prev.close * 100.0

    score_delta = None
    if latest.has_signal and prev is not None and prev.has_signal:
        score_delta = latest.score - prev.score

    if latest.has_signal and (prev is None or not prev.has_signal):
        label, tone = "신규 매수", "buy"
    elif latest.has_signal and prev is not None and prev.has_signal:
        if score_delta is not None and score_delta > 0.01:
            label, tone = f"매수 유지 (점수 +{score_delta:.0f})", "buy"
        elif score_delta is not None and score_delta < -0.01:
            label, tone = f"매수 유지 (점수 {score_delta:.0f})", "warn"
        else:
            label, tone = "매수 유지", "info"
    elif not latest.has_signal and prev is not None and prev.has_signal:
        label, tone = "시그널 이탈", "danger"
    else:
        label, tone = "대기 중", "neutral"

    latest_passed = {c["name"] for c in latest.conditions if c.get("passed")}
    prev_passed = {c["name"] for c in (prev.conditions if prev else []) if c.get("passed")}
    added_conditions = sorted(latest_passed - prev_passed)
    dropped_conditions = sorted(prev_passed - latest_passed)

    return {
        "label": label,
        "tone": tone,
        "latest_score": latest.score if latest.has_signal else None,
        "prev_score": prev.score if (prev is not None and prev.has_signal) else None,
        "score_delta": score_delta,
        "latest_close": latest.close,
        "prev_close": prev.close if prev is not None else None,
        "close_pct": close_pct,
        "added_conditions": added_conditions,
        "dropped_conditions": dropped_conditions,
        "spark": spark,
        "signal_days": signal_days,
    }
