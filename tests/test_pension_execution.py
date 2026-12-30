"""Unit tests for pension SELL-fill polling before BUY execution."""
from __future__ import annotations

from typing import Any, Dict, List

from core.pension.execution import wait_for_sell_fills


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: List[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.now += sec


class _FakeKIS:
    def __init__(self, responses: Dict[str, List[Any]]) -> None:
        self.responses = responses
        self.calls: Dict[str, int] = {}

    def inquire_ccnl(
        self,
        order_no: str = "",
        market: str = "KR",
        lookback_days: int = 5,
        symbol: str = "",
    ) -> List[Dict[str, Any]]:
        idx = self.calls.get(order_no, 0)
        self.calls[order_no] = idx + 1
        seq = self.responses.get(order_no, [])
        item = seq[min(idx, len(seq) - 1)] if seq else []
        if isinstance(item, Exception):
            raise item
        return item


def test_wait_for_sell_fills_immediate_with_leading_zero_normalization() -> None:
    clock = _FakeClock()
    kis = _FakeKIS({
        "00012345": [
            [{"order_no": "12345", "ord_qty": 10, "filled_qty": 10, "unfilled_qty": 0, "avg_price": 15250.0}]
        ]
    })
    ok, results = wait_for_sell_fills(
        kis,
        [{"order_no": "00012345", "symbol": "360750", "name": "TIGER 미국S&P500", "qty": 10}],
        timeout_sec=30,
        poll_interval_sec=2,
        sleep_fn=clock.sleep,
        clock_fn=clock.time,
    )
    assert ok is True
    assert clock.sleeps == []
    res = results["00012345"]
    assert res.is_filled is True
    assert res.filled_qty == 10
    assert res.avg_price == 15250.0


def test_wait_for_sell_fills_polls_until_complete() -> None:
    clock = _FakeClock()
    progress_calls = []
    kis = _FakeKIS({
        "ORD1": [
            [{"order_no": "ORD1", "ord_qty": 5, "filled_qty": 0, "unfilled_qty": 5, "avg_price": 0.0}],
            [{"order_no": "ORD1", "ord_qty": 5, "filled_qty": 2, "unfilled_qty": 3, "avg_price": 10000.0}],
            [{"order_no": "ORD1", "ord_qty": 5, "filled_qty": 5, "unfilled_qty": 0, "avg_price": 10050.0}],
        ],
        "ORD2": [
            [{"order_no": "ORD2", "ord_qty": 3, "filled_qty": 3, "unfilled_qty": 0, "avg_price": 20000.0}],
        ],
    })
    ok, results = wait_for_sell_fills(
        kis,
        [
            {"order_no": "ORD1", "symbol": "360750", "name": "S&P500", "qty": 5},
            {"order_no": "ORD2", "symbol": "305080", "name": "미국채10년", "qty": 3},
        ],
        timeout_sec=10,
        poll_interval_sec=2,
        on_progress=lambda done, total, elapsed, _: progress_calls.append((done, total, elapsed)),
        sleep_fn=clock.sleep,
        clock_fn=clock.time,
    )
    assert ok is True
    assert clock.sleeps == [2, 2]
    assert kis.calls["ORD2"] == 1  # Already filled order is not polled again
    assert results["ORD1"].avg_price == 10050.0
    assert progress_calls == [(1, 2, 0.0), (1, 2, 2.0), (2, 2, 4.0)]


def test_wait_for_sell_fills_times_out_when_unfilled() -> None:
    clock = _FakeClock()
    kis = _FakeKIS({
        "ORD1": [
            [{"order_no": "ORD1", "ord_qty": 10, "filled_qty": 4, "unfilled_qty": 6, "avg_price": 10000.0}]
        ]
    })
    ok, results = wait_for_sell_fills(
        kis,
        [{"order_no": "ORD1", "symbol": "360750", "name": "S&P500", "qty": 10}],
        timeout_sec=5,
        poll_interval_sec=2,
        sleep_fn=clock.sleep,
        clock_fn=clock.time,
    )
    assert ok is False
    assert clock.sleeps == [2, 2, 1]
    assert results["ORD1"].is_filled is False
    assert results["ORD1"].filled_qty == 4
    assert results["ORD1"].unfilled_qty == 6


def test_wait_for_sell_fills_recovers_from_transient_error() -> None:
    clock = _FakeClock()
    kis = _FakeKIS({
        "ORD1": [
            RuntimeError("temporary network issue"),
            [{"order_no": "ORD1", "ord_qty": 2, "filled_qty": 2, "unfilled_qty": 0, "avg_price": 12000.0}],
        ]
    })
    ok, results = wait_for_sell_fills(
        kis,
        [{"order_no": "ORD1", "symbol": "360750", "name": "S&P500", "qty": 2}],
        timeout_sec=10,
        poll_interval_sec=2,
        sleep_fn=clock.sleep,
        clock_fn=clock.time,
    )
    assert ok is True
    assert results["ORD1"].error == ""
    assert results["ORD1"].filled_qty == 2


def test_wait_for_sell_fills_empty_list() -> None:
    ok, results = wait_for_sell_fills(_FakeKIS({}), [])
    assert ok is True
    assert results == {}


def test_wait_for_sell_fills_missing_order_no_returns_false() -> None:
    kis = _FakeKIS({
        "ORD1": [
            [{"order_no": "ORD1", "ord_qty": 2, "filled_qty": 2, "unfilled_qty": 0, "avg_price": 12000.0}]
        ]
    })
    ok, results = wait_for_sell_fills(
        kis,
        [
            {"order_no": "", "symbol": "360750", "name": "S&P500", "qty": 2},
            {"order_no": "ORD1", "symbol": "305080", "name": "미국채10년", "qty": 2},
        ],
    )
    assert ok is False
    assert kis.calls == {}
    missing = [r for r in results.values() if not r.order_no]
    assert len(missing) == 1
    assert missing[0].is_filled is False
    assert "order_no" in missing[0].error

