"""Tests for Watchlist sheet tab, 10-trading-day replay engine, and Watchlist Streamlit page."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest

from core.algorithms import Algorithm, Condition, Market, PriceType, Signal, SignalAction, USInfiniteBuyingAlgorithm
from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
from core.kis.client import MockKISClient
from core.notifier.telegram import TelegramNotifier
from core.sheets.schema import SCHEMA_VERSION, SHEET_SCHEMAS
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager
from core.watchlist import (
    DailyRecommendationPoint,
    is_watchlist_supported,
    is_watchlisted,
    load_watchlist_items,
    make_watch_id,
    replay_last_n_days,
    summarize_change,
    toggle_watchlist_item,
)


def _make_ctx(tmp_path: Path) -> UserContext:
    return UserContext(
        user_id="wl_tester",
        credentials=UserCredentials(is_mock=True),
        sheet_id="sheet_wl",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data",
    )


def _make_df(n: int = 20, start: float = 100.0) -> pd.DataFrame:
    dates = pd.date_range("2026-11-01", periods=n, freq="B")
    return pd.DataFrame(
        [
            {
                "date": d.strftime("%Y-%m-%d"),
                "open": start + i,
                "high": start + i + 1,
                "low": start + i - 1,
                "close": start + i,
                "volume": 1000 + i * 10,
            }
            for i, d in enumerate(dates)
        ]
    )


class _DummyAlgo(Algorithm):
    id = "dummy_entry_algo"
    version = "1.0.0"
    name = "Dummy"
    description = "Dummy test algorithm"
    market = Market.KR

    def evaluate_entry(
        self,
        symbol: str,
        data: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Signal]:
        close = float(data["close"].iloc[-1])
        if close >= 115.0:
            return Signal(
                action=SignalAction.BUY,
                algo_id=self.id,
                algo_version=self.version,
                symbol=symbol,
                market=self.market,
                price_type=PriceType.LIMIT,
                price=close,
                score=70.0 + (close - 115.0),
                reason_text=f"종가 {close:.0f} 돌파",
                conditions=[
                    Condition("돌파", close, 115.0, ">=", True, "돌파"),
                    Condition("추세", close, 117.0, ">=", close >= 117.0, "추세"),
                ],
            )
        return None

    def evaluate_exit(self, lot, data, params=None, extra=None):
        return None


def test_watchlist_schema_and_sheet_crud(tmp_path: Path) -> None:
    assert "Watchlist" in SHEET_SCHEMAS
    assert SCHEMA_VERSION == "1.2.0"

    sheet = UserSheetManager(_make_ctx(tmp_path), InMemorySheetBackend("sheet_wl"))
    sheet.ensure_schema()
    assert load_watchlist_items(sheet) == []

    # Add KR and US items
    added_kr, wid_kr = toggle_watchlist_item(sheet, "005930", "KR", "kr_cup_and_handle", added_price=75000.0)
    added_us, wid_us = toggle_watchlist_item(sheet, "nvda", "US", "us_fujimoto_126", added_price=140.25)
    assert added_kr is True and wid_kr == "KR:005930:kr_cup_and_handle"
    assert added_us is True and wid_us == "US:NVDA:us_fujimoto_126"

    items = load_watchlist_items(sheet, use_cache=False)
    assert len(items) == 2
    assert is_watchlisted(items, "KR", "005930", "kr_cup_and_handle")
    assert is_watchlisted(items, "US", "NVDA", "us_fujimoto_126")
    assert make_watch_id("us", "nvda", "us_fujimoto_126") == wid_us

    # Toggle off KR
    added_kr_again, _ = toggle_watchlist_item(sheet, "005930", "KR", "kr_cup_and_handle")
    assert added_kr_again is False
    assert len(load_watchlist_items(sheet, use_cache=False)) == 1

    # Remove US directly
    sheet.remove_watchlist_item(wid_us)
    assert load_watchlist_items(sheet, use_cache=False) == []


def test_watchlist_excludes_us_infinite_buying(tmp_path: Path) -> None:
    sheet = UserSheetManager(_make_ctx(tmp_path), InMemorySheetBackend("sheet_wl"))
    sheet.ensure_schema()

    assert is_watchlist_supported("us_infinite_buying") is False
    assert is_watchlist_supported("kr_cup_and_handle") is True
    assert is_watchlist_supported("us_cup_and_handle") is True

    with pytest.raises(ValueError):
        toggle_watchlist_item(sheet, "TQQQ", "US", "us_infinite_buying")

    assert replay_last_n_days(USInfiniteBuyingAlgorithm(), "TQQQ", _make_df(20), n_days=10) == []


def test_replay_last_n_days_returns_10_days_and_change_summary() -> None:
    df = _make_df(20, start=100.0)  # closes 100..119
    points = replay_last_n_days(_DummyAlgo(), "005930", df, n_days=10)

    assert len(points) == 10
    assert points[0].close == pytest.approx(110.0)
    assert points[-1].close == pytest.approx(119.0)
    assert [p.has_signal for p in points] == [False] * 5 + [True] * 5

    sm = summarize_change(points)
    assert sm["label"] == "매수 유지 (점수 +1)"
    assert sm["signal_days"] == 5
    assert sm["spark"] == "⬜⬜⬜⬜⬜🟩🟩🟩🟩🟩"
    assert sm["score_delta"] == pytest.approx(1.0)
    assert sm["added_conditions"] == []
    assert sm["dropped_conditions"] == []


def test_summarize_change_states_and_condition_diff() -> None:
    p_off = DailyRecommendationPoint("2026-11-10", 100.0, False)
    p_on1 = DailyRecommendationPoint(
        "2026-11-11",
        102.0,
        True,
        action="BUY",
        score=80.0,
        price=102.0,
        conditions=[{"name": "A", "passed": True}, {"name": "B", "passed": False}],
    )
    p_on2 = DailyRecommendationPoint(
        "2026-11-12",
        101.0,
        True,
        action="BUY",
        score=75.0,
        price=101.0,
        conditions=[{"name": "A", "passed": False}, {"name": "B", "passed": True}],
    )

    assert summarize_change([p_off, p_on1])["label"] == "신규 매수"
    assert summarize_change([p_on1, p_on2])["label"] == "매수 유지 (점수 -5)"
    assert summarize_change([p_on1, p_on2])["added_conditions"] == ["B"]
    assert summarize_change([p_on1, p_on2])["dropped_conditions"] == ["A"]
    assert summarize_change([p_on1, p_off])["label"] == "시그널 이탈"
    assert summarize_change([p_off, p_off])["label"] == "대기 중"


class _FakeProvider:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df

    def get_daily_ohlcv(self, symbol, market="US", lookback_days=450, include_live_quote=False):
        return self.df.copy()

    def get_symbol_name(self, symbol, market="KR"):
        return {"005930": "삼성전자", "NVDA": "NVIDIA"}.get(symbol, symbol)

    def format_symbol_display(self, symbol, market="KR"):
        name = self.get_symbol_name(symbol, market)
        return f"{name} ({symbol})" if name != symbol else symbol


def test_watchlist_page_renders_empty_and_populated(tmp_path: Path) -> None:
    import importlib
    from streamlit.testing.v1 import AppTest
    from ui.auth import AppServices

    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.ensure_schema()
    services = AppServices(
        ctx=ctx,
        sheet=sheet,
        kis=MockKISClient(ctx),
        data_provider=_FakeProvider(_make_df(30, start=100.0)),
        notifier=TelegramNotifier(ctx, dry_run=True),
    )

    def _run():
        import importlib
        import streamlit as st

        mod = importlib.import_module("ui.pages.6_watchlist")
        mod.render_watchlist(st.session_state["_svc"])

    # Empty state
    at = AppTest.from_function(_run, default_timeout=30)
    at.session_state["_svc"] = services
    at.run()
    assert not at.exception
    assert any("등록된 관심종목이 없습니다" in i.value for i in at.info)

    # Populated KR + US state
    toggle_watchlist_item(sheet, "005930", "KR", "kr_cup_and_handle", added_price=120.0)
    toggle_watchlist_item(sheet, "NVDA", "US", "us_fujimoto_126", added_price=120.0)

    at2 = AppTest.from_function(_run, default_timeout=30)
    at2.session_state["_svc"] = services
    at2.run()
    assert not at2.exception
    # Summary table renders with "상세" and "삭제" columns; inline selectbox is replaced by popup dialog
    assert len(at2.dataframe) == 1
    cols = list(at2.dataframe[0].value.columns)
    assert "상세" in cols and "삭제" in cols
    assert not any(s.label == "상세 조회 종목 선택" for s in at2.selectbox)

    # Opening a row via session_state pops open the detail dialog with charts, buy button & remove button
    at2.session_state["watchlist_detail_open"] = "US:NVDA:us_fujimoto_126"
    at2.run()
    assert not at2.exception
    assert any(b.label == "🗑️ 관심종목 해제" for b in at2.button)
    buy_btns = [b for b in at2.button if b.label == "🟢 매수 진행"]
    assert len(buy_btns) == 1

    # Clicking "🟢 매수 진행" expands the inline buy form inside the same detail popup (no second dialog)
    buy_btns[0].click().run()
    assert not at2.exception
    assert any("바로 매수 주문" in m.value for m in at2.markdown)
    assert any(b.label == "확인 후 주문 실행" for b in at2.button)
    assert any(b.label == "매수 닫기" for b in at2.button)

    # Clicking "취소" hides the inline buy form while keeping the detail popup open
    cancel_btns = [b for b in at2.button if b.label == "취소"]
    assert len(cancel_btns) == 1
    cancel_btns[0].click().run()
    assert not at2.exception
    assert not any("바로 매수 주문" in m.value for m in at2.markdown)
    assert any(b.label == "🟢 매수 진행" for b in at2.button)

    # Re-open inline buy, change qty, and click "확인 후 주문 실행" -> actually executes the buy order
    buy_btns2 = [b for b in at2.button if b.label == "🟢 매수 진행"]
    buy_btns2[0].click().run()
    assert not at2.exception
    qty_inputs = [n for n in at2.number_input if n.label == "주문 수량 (주)"]
    assert len(qty_inputs) == 1
    qty_inputs[0].set_value(2).run()
    assert not at2.exception
    confirm_btns = [b for b in at2.button if b.label == "확인 후 주문 실행"]
    assert len(confirm_btns) == 1
    confirm_btns[0].click().run()
    assert not at2.exception
    placed = services.kis.placed_orders
    assert len(placed) == 1
    assert placed[0]["symbol"] == "NVDA"
    assert int(placed[0]["qty"]) == 2
    assert placed[0]["side"] == "BUY"

    # Triggering per-row delete removes the item from the sheet
    at2.session_state["watchlist_delete_wid"] = "KR:005930:kr_cup_and_handle"
    at2.run()
    assert not at2.exception
    remaining = load_watchlist_items(sheet, use_cache=False)
    assert [it["watch_id"] for it in remaining] == ["US:NVDA:us_fujimoto_126"]


def test_screening_detail_popup_toggles_watchlist(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.ensure_schema()
    item = {
        "symbol": "AAPL",
        "bars": 120,
        "last_date": "2026-12-21",
        "last_close": 210.5,
        "live": False,
        "algos": [
            {
                "algo_id": "us_cup_and_handle",
                "algo_name": "컵앤핸들",
                "verdict": "NO_SIGNAL",
                "conditions": [],
                "notes": [],
            },
            {
                "algo_id": "us_infinite_buying",
                "algo_name": "무한매수",
                "verdict": "NO_SIGNAL",
                "conditions": [],
                "notes": [],
            },
        ],
    }

    def _run():
        import streamlit as st
        from ui.components.screening_report import _render_symbol_detail

        _render_symbol_detail(
            st.session_state["_item"],
            "US",
            lambda s, m: s,
            data_provider=None,
            sheet=st.session_state["_sheet"],
            reopen_key="us_report_open",
        )

    at = AppTest.from_function(_run, default_timeout=30)
    at.session_state["_item"] = item
    at.session_state["_sheet"] = sheet
    at.run()
    assert not at.exception
    # Only supported algorithm (us_cup_and_handle) gets the watchlist button; us_infinite_buying is excluded
    watch_btns = [b for b in at.button if b.label in ("☆ 관심등록", "★ 관심해제")]
    assert len(watch_btns) == 1
    assert watch_btns[0].label == "☆ 관심등록"

    watch_btns[0].click().run()
    assert not at.exception
    assert at.session_state["us_report_open"] == "AAPL"
    items = load_watchlist_items(sheet, use_cache=False)
    assert len(items) == 1 and items[0]["watch_id"] == "US:AAPL:us_cup_and_handle"
    assert items[0]["added_price"] == pytest.approx(210.5)
    assert any(b.label == "★ 관심해제" for b in at.button)


def test_build_watchlist_buy_signal_with_and_without_latest_signal() -> None:
    import importlib

    wl_mod = importlib.import_module("ui.pages.6_watchlist")
    item_us = {"symbol": "NVDA", "market": "US", "algo_id": "us_fujimoto_126"}
    pts_sig = [
        DailyRecommendationPoint(
            date="2026-12-21",
            close=140.0,
            has_signal=True,
            action="BUY",
            score=88.0,
            price=139.5,
            reason_text="골든크로스 매수",
            conditions=[{"name": "RSI", "value": 45, "threshold": 50, "op": "<=", "passed": True, "desc": "RSI"}],
        )
    ]
    sig = wl_mod._build_watchlist_buy_signal(item_us, pts_sig, {"latest_close": 140.0, "latest_score": 88.0, "label": "신규 매수"})
    assert sig.action == SignalAction.BUY
    assert sig.market == Market.US
    assert sig.symbol == "NVDA"
    assert sig.price == pytest.approx(139.5)
    assert sig.qty == 1
    assert sig.score == pytest.approx(88.0)
    assert sig.reason_text == "골든크로스 매수"
    assert len(sig.conditions) == 1 and sig.conditions[0].name == "RSI"

    item_kr = {"symbol": "005930", "market": "KR", "algo_id": "kr_cup_and_handle"}
    pts_wait = [DailyRecommendationPoint(date="2026-12-21", close=75234.0, has_signal=False)]
    sig_kr = wl_mod._build_watchlist_buy_signal(item_kr, pts_wait, {"latest_close": 75234.0, "latest_score": None, "label": "대기 중"})
    assert sig_kr.action == SignalAction.BUY
    assert sig_kr.market == Market.KR
    assert sig_kr.price == pytest.approx(75200.0)
    assert sig_kr.qty == 1
    assert "관심종목 상세에서 직접 매수" in sig_kr.reason_text
    assert sig_kr.ts == "2026-12-21"
    sig_kr_again = wl_mod._build_watchlist_buy_signal(item_kr, pts_wait, {"latest_close": 75234.0, "latest_score": None, "label": "대기 중"})
    assert sig_kr.ts == sig_kr_again.ts
