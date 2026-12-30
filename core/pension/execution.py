"""Order execution helpers for pension savings (연금저축) rebalancing."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _normalize_order_no(order_no: Any) -> str:
    return str(order_no or "").strip().lstrip("0")


@dataclass
class FillPollResult:
    order_no: str
    symbol: str
    name: str
    ord_qty: int
    filled_qty: int = 0
    unfilled_qty: int = 0
    avg_price: float = 0.0
    is_filled: bool = False
    error: str = ""


def wait_for_sell_fills(
    kis_client: Any,
    sell_orders: List[Dict[str, Any]],
    timeout_sec: float = 60.0,
    poll_interval_sec: float = 2.0,
    on_progress: Optional[Callable[[int, int, float, Dict[str, FillPollResult]], None]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> Tuple[bool, Dict[str, FillPollResult]]:
    """
    Poll KIS execution inquiry (`inquire_ccnl`) until all submitted SELL orders are filled
    or `timeout_sec` elapses.

    Returns `(all_filled, results_by_order_no)`.
    """
    results: Dict[str, FillPollResult] = {}
    missing_order_no = False
    for idx, order in enumerate(sell_orders):
        ord_no = str(order.get("order_no", "")).strip()
        ord_qty = int(order.get("qty", 0) or 0)
        symbol = str(order.get("symbol", "")).strip()
        name = str(order.get("name", "")).strip() or symbol
        if not ord_no:
            missing_order_no = True
            key = f"MISSING_{idx}_{symbol}"
            results[key] = FillPollResult(
                order_no="",
                symbol=symbol,
                name=name,
                ord_qty=ord_qty,
                filled_qty=0,
                unfilled_qty=ord_qty,
                is_filled=False,
                error="주문번호(order_no) 누락으로 체결 확인 불가",
            )
            logger.warning("SELL order for %s is missing order_no; refusing to confirm fill", symbol)
            continue
        results[ord_no] = FillPollResult(
            order_no=ord_no,
            symbol=symbol,
            name=name,
            ord_qty=ord_qty,
            filled_qty=0,
            unfilled_qty=ord_qty,
            is_filled=(ord_qty <= 0),
        )

    if missing_order_no:
        return False, results

    if not results:
        return True, results

    start_ts = clock_fn()
    deadline = start_ts + max(0.0, float(timeout_sec))
    interval = max(0.1, float(poll_interval_sec))
    total = len(results)

    while True:
        for ord_no, status in results.items():
            if status.is_filled:
                continue
            target_norm = _normalize_order_no(ord_no)
            try:
                rows = kis_client.inquire_ccnl(
                    order_no=ord_no,
                    market="KR",
                    lookback_days=1,
                    symbol=status.symbol,
                )
                matched = next(
                    (r for r in rows if _normalize_order_no(r.get("order_no", "")) == target_norm),
                    None,
                )
                if matched is not None:
                    ord_qty = int(matched.get("ord_qty", status.ord_qty) or status.ord_qty)
                    filled_qty = int(matched.get("filled_qty", 0) or 0)
                    unfilled_qty = int(matched.get("unfilled_qty", max(0, ord_qty - filled_qty)) or 0)
                    avg_price = float(matched.get("avg_price", 0) or 0)
                    status.ord_qty = ord_qty
                    status.filled_qty = filled_qty
                    status.unfilled_qty = unfilled_qty
                    status.avg_price = avg_price
                    status.is_filled = (filled_qty >= ord_qty and unfilled_qty == 0 and ord_qty > 0)
                    status.error = ""
            except Exception as exc:
                status.error = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed to poll SELL execution for %s (%s): %s", status.symbol, ord_no, exc)

        filled_count = sum(1 for s in results.values() if s.is_filled)
        now_ts = clock_fn()
        if on_progress is not None:
            on_progress(filled_count, total, max(0.0, now_ts - start_ts), results)

        if filled_count == total:
            return True, results

        remaining = deadline - now_ts
        if remaining <= 0:
            return False, results
        sleep_fn(min(interval, remaining))
