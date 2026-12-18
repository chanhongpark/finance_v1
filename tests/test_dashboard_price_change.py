"""Tests for previous-day price change extraction, KIS quote parsing, and dashboard card formatting."""
from __future__ import annotations

import importlib
from unittest.mock import MagicMock, patch

import pytest

from core.context import UserContext, UserCredentials
from core.kis.client import KISClient
from ui.components.responsive_cards import (
    _DOWN_COLOR,
    _FLAT_COLOR,
    _UP_COLOR,
    format_current_price_display,
)

dashboard_mod = importlib.import_module("ui.pages.1_dashboard")


def _make_kis_client(tmp_path) -> KISClient:
    ctx = UserContext(
        user_id="tester_quote",
        credentials=UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=True),
        sheet_id="test_sheet",
        base_data_dir=tmp_path,
    )
    client = KISClient(ctx)
    client._access_token = "tok"
    from datetime import datetime, timedelta, timezone

    client._token_expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    return client


def _mock_response(output: dict) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"rt_cd": "0", "output": output}
    return resp


def test_kis_kr_quote_up_down_flat(tmp_path):
    client = _make_kis_client(tmp_path)

    # 상승
    with patch.object(client._session, "get", return_value=_mock_response({
        "stck_prpr": "72000",
        "stck_oprc": "71000",
        "stck_hgpr": "72500",
        "stck_lwpr": "70800",
        "acml_vol": "1000000",
        "stck_sdpr": "70500",
        "prdy_vrss": "1500",
        "prdy_vrss_sign": "2",
        "prdy_ctrt": "2.13",
    })):
        q = client.get_current_price("005930", market="KR")
    assert q is not None
    assert q["price"] == 72000.0
    assert q["prev_close"] == 70500.0
    assert q["day_change"] == 1500.0
    assert q["day_change_pct"] == pytest.approx(2.13)

    # 하락 (even if prdy_vrss / prdy_ctrt are unsigned positive strings with sign="5")
    with patch.object(client._session, "get", return_value=_mock_response({
        "stck_prpr": "68500",
        "stck_sdpr": "70000",
        "prdy_vrss": "1500",
        "prdy_vrss_sign": "5",
        "prdy_ctrt": "2.14",
    })):
        q_down = client.get_current_price("005930", market="KR")
    assert q_down is not None
    assert q_down["day_change"] == -1500.0
    assert q_down["day_change_pct"] == pytest.approx(-2.14)

    # 보합
    with patch.object(client._session, "get", return_value=_mock_response({
        "stck_prpr": "70000",
        "stck_sdpr": "70000",
        "prdy_vrss": "0",
        "prdy_vrss_sign": "3",
        "prdy_ctrt": "0.00",
    })):
        q_flat = client.get_current_price("005930", market="KR")
    assert q_flat is not None
    assert q_flat["day_change"] == 0.0
    assert q_flat["day_change_pct"] == 0.0


def test_kis_us_quote_up_down_flat(tmp_path):
    client = _make_kis_client(tmp_path)

    with patch.object(client._session, "get", return_value=_mock_response({
        "last": "62.50",
        "base": "60.00",
        "open": "60.50",
        "high": "63.00",
        "low": "60.10",
        "tvol": "500000",
    })):
        q_up = client.get_current_price("TQQQ", market="US")
    assert q_up is not None
    assert q_up["price"] == 62.50
    assert q_up["prev_close"] == 60.00
    assert q_up["day_change"] == pytest.approx(2.50)
    assert q_up["day_change_pct"] == pytest.approx(2.50 / 60.00 * 100.0)

    with patch.object(client._session, "get", return_value=_mock_response({
        "last": "28.40",
        "base": "30.00",
    })):
        q_down = client.get_current_price("SOXL", market="US")
    assert q_down is not None
    assert q_down["day_change"] == pytest.approx(-1.60)
    assert q_down["day_change_pct"] == pytest.approx(-1.60 / 30.00 * 100.0)

    # Fallback to diff/rate/sign when base is absent
    with patch.object(client._session, "get", return_value=_mock_response({
        "last": "100.00",
        "base": "0",
        "diff": "2.00",
        "rate": "1.96",
        "sign": "5",
    })):
        q_fallback = client.get_current_price("AAPL", market="US")
    assert q_fallback is not None
    assert q_fallback["day_change"] == pytest.approx(-2.00)
    assert q_fallback["day_change_pct"] == pytest.approx(-1.96)


def test_format_current_price_display():
    # KR 상승 / 하락 / 보합
    assert format_current_price_display(72000, is_kr=True, day_change=1500, day_change_pct=2.13) == (
        "72,000",
        "▲1,500 (+2.13%)",
        _UP_COLOR,
    )
    assert format_current_price_display(68500, is_kr=True, day_change=-1500, day_change_pct=-2.14) == (
        "68,500",
        "▼1,500 (-2.14%)",
        _DOWN_COLOR,
    )
    assert format_current_price_display(70000, is_kr=True, day_change=0.0, day_change_pct=0.0) == (
        "70,000",
        "0 (0.00%)",
        _FLAT_COLOR,
    )

    # US 상승 / 하락 / 보합
    assert format_current_price_display(62.50, is_kr=False, day_change=2.50, day_change_pct=4.1667) == (
        "62.50",
        "▲2.50 (+4.17%)",
        _UP_COLOR,
    )
    assert format_current_price_display(28.40, is_kr=False, day_change=-1.60, day_change_pct=-5.3333) == (
        "28.40",
        "▼1.60 (-5.33%)",
        _DOWN_COLOR,
    )
    assert format_current_price_display(50.00, is_kr=False, day_change=0.0, day_change_pct=0.0) == (
        "50.00",
        "0.00 (0.00%)",
        _FLAT_COLOR,
    )

    # No change info or no live price
    assert format_current_price_display(70000, is_kr=True) == ("70,000", "", None)
    assert format_current_price_display(None, is_kr=True) == ("-", "", None)
    assert format_current_price_display(0.0, is_kr=False) == ("-", "", None)


def test_dashboard_extract_quote_info():
    extract = dashboard_mod._extract_quote_info
    assert extract(None) == (0.0, None, None)
    assert extract({"price": 0}) == (0.0, None, None)

    price, chg, pct = extract({"price": 72000, "day_change": 1500, "day_change_pct": 2.13})
    assert (price, chg, pct) == (72000.0, 1500.0, 2.13)

    # Derived from prev_close when day_change/day_change_pct are omitted
    price2, chg2, pct2 = extract({"price": 110.0, "prev_close": 100.0})
    assert price2 == 110.0
    assert chg2 == pytest.approx(10.0)
    assert pct2 == pytest.approx(10.0)


def test_streamlit_markdown_dollar_escape_and_negative_usd():
    from ui.components.responsive_cards import _escape_streamlit_md, _fmt_usd

    assert _fmt_usd(61.65) == "$61.65"
    assert _fmt_usd(-171.08) == "-$171.08"

    raw = "📈 일반모드 복귀: **>$61.65** (평단 -10%, T≤39) · 잔금 **-$171.08**"
    escaped = _escape_streamlit_md(raw)
    assert escaped == r"📈 일반모드 복귀: **>\$61.65** (평단 -10%, T≤39) · 잔금 **-\$171.08**"
    # Idempotent: already-escaped dollar signs are not double-escaped
    assert _escape_streamlit_md(escaped) == escaped


def test_compute_lot_guidance_with_status_all_algorithms():
    import pandas as pd
    from core.ledger.models import Lot, LotStatus
    from ui.components.responsive_cards import compute_lot_guidance_with_status

    # 1. Monthly Trend: stop loss, take profit, SMA break, hold, and no live price
    mt_lot = Lot(
        lot_id="lot_mt", symbol="005930", market="KR", algo_id="kr_monthly_trend",
        algo_version="1.0.0", buy_date="2026-01-01", qty=10, avg_price=100_000.0, status=LotStatus.OPEN,
    )
    dates = pd.date_range("2025-01-01", periods=260, freq="B")
    mt_df = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "open": [105_000.0] * len(dates),
        "high": [106_000.0] * len(dates),
        "low": [104_000.0] * len(dates),
        "close": [105_000.0] * len(dates),
        "volume": [100_000] * len(dates),
    })
    items_sl, st_sl = compute_lot_guidance_with_status(mt_lot, 100_000.0, 92_000.0, {}, cached_df=mt_df)
    assert st_sl == ("🚨 손절 매도 도달", "danger")
    assert any("현재가 대비" in it for it in items_sl)

    _, st_tp = compute_lot_guidance_with_status(mt_lot, 100_000.0, 121_000.0, {}, cached_df=mt_df)
    assert st_tp == ("🔴 익절 매도 도달", "warn")

    _, st_sma = compute_lot_guidance_with_status(mt_lot, 100_000.0, 102_000.0, {}, cached_df=mt_df)
    assert st_sma == ("⚠️ 월봉SMA10 이탈 매도", "warn")

    _, st_hold = compute_lot_guidance_with_status(mt_lot, 100_000.0, 108_000.0, {}, cached_df=mt_df)
    assert st_hold == ("🔵 보유 유지", "neutral")

    _, st_none = compute_lot_guidance_with_status(mt_lot, 100_000.0, None, {}, cached_df=mt_df)
    assert st_none is None

    # 2. Cup & Handle: custom target / stop-loss
    ch_lot = Lot(
        lot_id="lot_ch", symbol="000660", market="KR", algo_id="kr_cup_and_handle",
        algo_version="1.0.0", buy_date="2026-01-01", qty=5, avg_price=100_000.0, status=LotStatus.OPEN,
        algo_state={"target_price": 115_000.0, "stop_loss_price": 96_000.0},
    )
    _, st_ch_sl = compute_lot_guidance_with_status(ch_lot, 100_000.0, 95_500.0, {})
    assert st_ch_sl == ("🚨 손절 매도 도달", "danger")
    _, st_ch_tp = compute_lot_guidance_with_status(ch_lot, 100_000.0, 115_000.0, {})
    assert st_ch_tp == ("🔴 익절 매도 도달", "warn")
    _, st_ch_hold = compute_lot_guidance_with_status(ch_lot, 100_000.0, 105_000.0, {})
    assert st_ch_hold == ("🔵 보유 유지", "neutral")

    # 3. Fujimoto 1:2:6: stop loss & cloud-bottom full exit after Stage 3
    fj_lot = Lot(
        lot_id="lot_fj", symbol="035420", market="KR", algo_id="kr_fujimoto_126",
        algo_version="1.0.0", buy_date="2026-01-01", qty=9, avg_price=100_000.0, status=LotStatus.OPEN,
        algo_state={"entry_stage": 3, "exit_stage": 0},
    )
    _, st_fj_sl = compute_lot_guidance_with_status(fj_lot, 100_000.0, 94_000.0, {}, cached_df=mt_df)
    assert st_fj_sl == ("🚨 손절 전량매도 도달", "danger")
    _, st_fj_cloud = compute_lot_guidance_with_status(fj_lot, 100_000.0, 101_000.0, {}, cached_df=mt_df)
    assert st_fj_cloud == ("🚨 구름하단 이탈 전량매도", "danger")

    # 4. US Infinite Buying: normal mode zones & reverse mode recovery
    inf_lot = Lot(
        lot_id="lot_inf", symbol="TQQQ", market="US", algo_id="us_infinite_buying",
        algo_version="4.0.0", buy_date="2026-01-01", qty=40, avg_price=50.0, status=LotStatus.OPEN,
        algo_state={"current_round": 10.0, "division_count": 40, "target_roi": 0.10, "total_budget_usd": 10_000.0},
    )
    _, st_inf_tp = compute_lot_guidance_with_status(inf_lot, 50.0, 56.0, {})
    assert st_inf_tp == ("🔴 익절가 도달 (지정가 매도 구간)", "warn")
    _, st_inf_q = compute_lot_guidance_with_status(inf_lot, 50.0, 53.0, {})
    assert st_inf_q == ("🟠 별지점 상회 (쿼터 1/4 매도 구간)", "warn")
    _, st_inf_buy = compute_lot_guidance_with_status(inf_lot, 50.0, 49.0, {})
    assert st_inf_buy == ("🟢 별지점 이하 (LOC 추매 구간)", "buy")

    inf_rev_lot = Lot(
        lot_id="lot_rev", symbol="TQQQ", market="US", algo_id="us_infinite_buying",
        algo_version="4.0.0", buy_date="2026-01-01", qty=40, avg_price=50.0, status=LotStatus.OPEN,
        algo_state={
            "v4_mode": "REVERSE", "reverse_first_sell_done": True,
            "current_round": 38.0, "division_count": 40, "target_roi": 0.10, "total_budget_usd": 10_000.0,
        },
    )
    _, st_rev_ok = compute_lot_guidance_with_status(inf_rev_lot, 50.0, 46.0, {})
    assert st_rev_ok == ("🟢 일반모드 복귀 조건 충족", "buy")
    _, st_rev_ing = compute_lot_guidance_with_status(inf_rev_lot, 50.0, 42.0, {})
    assert st_rev_ing == ("🔁 리버스모드 진행 중", "info")

    # 5. Manual lot: global hard stop-loss
    man_lot = Lot(
        lot_id="lot_man", symbol="005930", market="KR", algo_id="manual",
        algo_version="0", buy_date="2026-01-01", qty=10, avg_price=100_000.0, status=LotStatus.OPEN,
    )
    _, st_man_sl = compute_lot_guidance_with_status(man_lot, 100_000.0, 84_000.0, {}, global_hard_stop_loss_pct=-0.15)
    assert st_man_sl == ("🚨 공통 강제손절 도달", "danger")
    _, st_man_ok = compute_lot_guidance_with_status(man_lot, 100_000.0, 95_000.0, {}, global_hard_stop_loss_pct=-0.15)
    assert st_man_ok == ("🔵 보유 유지", "neutral")


def _guidance_hist_df():
    import pandas as pd

    dates = pd.bdate_range(end="2026-12-15", periods=30)
    return pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": 70000.0, "high": 71000.0, "low": 69000.0, "close": 70000.0, "volume": 1000.0,
        }
    )


def test_dashboard_stitch_keeps_quote_range_and_rejects_price_only_post_close(monkeypatch):
    """Post-close gap fill keeps the KIS day range; a price-only/fallback quote never becomes today's close."""
    from core.data.market_data_provider import HybridMarketDataProvider
    from ui.components.responsive_cards import _stitch_live_price_for_indicators

    hist = _guidance_hist_df()
    monkeypatch.setattr(
        HybridMarketDataProvider,
        "resolve_live_stitch_plan",
        lambda self, df, market="KR", now=None: ("2026-12-16", True, "post_close"),
    )

    # Fresh quote with day range + volume -> real O/H/L carried into the new bar (not O=H=L=C)
    fresh = {"price": 71000.0, "open": 70000.0, "high": 72000.0, "low": 69000.0, "volume": 1_200_000.0}
    out = _stitch_live_price_for_indicators(hist, 71000.0, "KR", live_quote=fresh)
    last = out.iloc[-1]
    assert str(last["date"])[:10] == "2026-12-16"
    assert (last["open"], last["high"], last["low"], last["close"]) == (70000.0, 72000.0, 69000.0, 71000.0)
    assert float(last["volume"]) == 1_200_000.0

    # Price-only (fallback entry passes live_quote=None) -> rejected as a post-close closing bar
    stale = _stitch_live_price_for_indicators(hist, 70500.0, "KR", live_quote=None)
    assert str(stale["date"].iloc[-1])[:10] == "2026-12-15"


def test_dashboard_stitch_price_only_allowed_intraday_but_zero_volume_rejected(monkeypatch):
    from core.data.market_data_provider import HybridMarketDataProvider
    from ui.components.responsive_cards import _stitch_live_price_for_indicators

    hist = _guidance_hist_df()
    monkeypatch.setattr(
        HybridMarketDataProvider,
        "resolve_live_stitch_plan",
        lambda self, df, market="KR", now=None: ("2026-12-16", True, "intraday"),
    )
    # Price-only (volume unknown) still tracks today's price intraday for the dashboard
    out = _stitch_live_price_for_indicators(hist, 71500.0, "KR")
    assert str(out["date"].iloc[-1])[:10] == "2026-12-16"
    assert float(out["close"].iloc[-1]) == 71500.0
    # Explicit zero volume (halted stock) -> no flat synthetic candle
    halted = _stitch_live_price_for_indicators(hist, 70000.0, "KR", live_quote={"price": 70000.0, "volume": 0})
    assert str(halted["date"].iloc[-1])[:10] == "2026-12-15"


def test_compute_lot_guidance_forwards_live_quote(monkeypatch):
    """The list-only wrapper must pass volume/quote through like compute_lot_guidance_with_status."""
    import ui.components.responsive_cards as rc

    captured = {}

    def _fake_with_status(**kwargs):
        captured.update(kwargs)
        return ["x"], None

    monkeypatch.setattr(rc, "compute_lot_guidance_with_status", _fake_with_status)
    quote = {"price": 1.0, "volume": 5.0}
    assert rc.compute_lot_guidance(
        lot=None, avg_price=1.0, current_price=1.0, algo_configs={}, current_volume=5.0, live_quote=quote
    ) == ["x"]
    assert captured["current_volume"] == 5.0 and captured["live_quote"] is quote


def test_dashboard_auto_sync_pending_orders_throttle_backoff_and_cache_invalidation(monkeypatch):
    """Auto pending sync throttles KIS polls, backs off on errors, throttles idle Sheet reads, and invalidates cache on change."""
    from datetime import datetime, timedelta
    from types import SimpleNamespace
    from core.ledger.models import PendingOrder, PendingOrderStatus

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            d = clock["now"]
            return cls(d.year, d.month, d.day, d.hour, d.minute, d.second, d.microsecond, tzinfo=d.tzinfo)

    t0 = FakeDatetime(2026, 12, 18, 10, 0, 0, tzinfo=dashboard_mod._KST)
    clock = {"now": t0}

    session_state: dict = {}
    toasts: list[str] = []
    reruns: list[str | None] = []
    monkeypatch.setattr(dashboard_mod, "datetime", FakeDatetime)
    monkeypatch.setattr(dashboard_mod.st, "session_state", session_state)
    monkeypatch.setattr(dashboard_mod.st, "toast", lambda msg: toasts.append(msg))
    monkeypatch.setattr(dashboard_mod.st, "rerun", lambda scope=None: reruns.append(scope))

    po_active = PendingOrder(
        order_no="1001",
        symbol="005930",
        market="KR",
        algo_id="kr_fujimoto_126",
        algo_version="1.0.0",
        side="BUY",
        req_qty=5,
        recorded_filled_qty=0,
        limit_price=70_000.0,
        status=PendingOrderStatus.SUBMITTED,
        order_date="2026-12-18",
    )

    sheet_state = {"orders": [], "load_calls": 0, "invalidate_calls": 0}
    fake_sheet = SimpleNamespace(
        load_pending_orders=lambda: (sheet_state.__setitem__("load_calls", sheet_state["load_calls"] + 1) or list(sheet_state["orders"])),
        invalidate_cache=lambda: sheet_state.__setitem__("invalidate_calls", sheet_state["invalidate_calls"] + 1),
    )
    services = SimpleNamespace(ctx=object(), sheet=fake_sheet, kis=object(), notifier=object())

    sync_calls = {"count": 0, "result": [], "had_errors": False}

    class FakeOrderService:
        def __init__(self, *args, **kwargs):
            self.last_sync_had_errors = False
            self.last_sync_errors = []

        def sync_pending_orders(self, markets=("KR", "US")):
            sync_calls["count"] += 1
            self.last_sync_had_errors = sync_calls["had_errors"]
            return list(sync_calls["result"])

    monkeypatch.setattr(dashboard_mod, "OrderService", FakeOrderService)

    # 1. Empty snapshot: skips Sheets & KIS polling completely (0 API calls even after >5m)
    dashboard_mod._auto_sync_pending_orders(services, ())
    clock["now"] = t0 + timedelta(seconds=600)
    dashboard_mod._auto_sync_pending_orders(services, ())
    assert sheet_state["load_calls"] == 0
    assert sync_calls["count"] == 0
    assert reruns == []

    # 2. Active snapshot: runs sync, throttles <55s, detects external status change with cache invalidation,
    #    backs off 300s on error, and invalidates + toasts + reruns on local settlement
    rendered = dashboard_mod._pending_snapshot([po_active])
    sheet_state["orders"] = [po_active]

    dashboard_mod._auto_sync_pending_orders(services, rendered)
    assert sync_calls["count"] == 1
    assert sheet_state["load_calls"] == 1
    assert reruns == []

    # 30s later (<55s): KIS sync throttled; external settlement (orders becomes empty) still invalidates cache + reruns
    sheet_state["orders"] = []
    clock["now"] = clock["now"] + timedelta(seconds=30)
    dashboard_mod._auto_sync_pending_orders(services, rendered)
    assert sync_calls["count"] == 1
    assert sheet_state["invalidate_calls"] == 1
    assert reruns == ["app"]
    assert toasts == []

    # Reset for error backoff + local settlement check
    sheet_state["orders"] = [po_active]
    sheet_state["invalidate_calls"] = 0
    reruns.clear()

    # +30s (60s since last sync): runs and returns error -> triggers 300s backoff
    sync_calls["had_errors"] = True
    clock["now"] = clock["now"] + timedelta(seconds=30)
    dashboard_mod._auto_sync_pending_orders(services, rendered)
    assert sync_calls["count"] == 2

    # +120s (<300s error backoff): skipped
    clock["now"] = clock["now"] + timedelta(seconds=120)
    dashboard_mod._auto_sync_pending_orders(services, rendered)
    assert sync_calls["count"] == 2

    # +181s (301s since error): runs and settles 1 order -> toast + invalidate_cache + app rerun
    sync_calls["had_errors"] = False
    sync_calls["result"] = [SimpleNamespace(executed=True)]
    sheet_state["orders"] = []
    clock["now"] = clock["now"] + timedelta(seconds=181)
    dashboard_mod._auto_sync_pending_orders(services, rendered)
    assert sync_calls["count"] == 3
    assert len(toasts) == 1
    assert sheet_state["invalidate_calls"] == 1
    assert reruns == ["app"]

