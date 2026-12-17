"""Tests for Dashboard holding '주문 확인' signal builder and chart rendering."""
from __future__ import annotations

import dataclasses

import pandas as pd

from core.algorithms.base import Market, PriceType, SignalAction
from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
from core.execution.order_service import OrderService
from core.kis.client import MockKISClient
from core.ledger.models import Fill, FillSide, Lot, LotMetrics, LotStatus
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager
from ui.components.order_dialog import _build_price_chart, build_lot_order_signal


def _sample_ohlcv(days: int = 120, base: float = 70_000.0) -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-02", periods=days)
    closes = [base + i * 100.0 for i in range(days)]
    return pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": [c - 50.0 for c in closes],
            "high": [c + 200.0 for c in closes],
            "low": [c - 200.0 for c in closes],
            "close": closes,
            "volume": [100_000 + i * 1000 for i in range(days)],
        }
    )


def _metrics_for(lot: Lot) -> LotMetrics:
    return LotMetrics(
        lot_id=lot.lot_id,
        remaining_qty=lot.qty,
        avg_price=lot.avg_price,
        total_buy_qty=lot.qty,
        total_sell_qty=0,
        total_buy_cost=lot.qty * lot.avg_price,
        total_sell_proceeds=0.0,
        total_fees_and_taxes=0.0,
        realized_pnl=0.0,
        realized_return_pct=0.0,
        holding_days=10,
        status=LotStatus.OPEN,
    )


def test_build_lot_order_signal_kr_monthly_and_chart():
    lot = Lot(
        lot_id="lot_kr_m1",
        symbol="005930",
        market="KR",
        algo_id="kr_monthly_trend",
        algo_version="1.0.0",
        buy_date="2026-06-01",
        qty=15,
        avg_price=70_000.0,
        status=LotStatus.OPEN,
        entry_conditions=[
            {
                "name": "월봉추세",
                "value": 70000,
                "threshold": 65000,
                "op": ">",
                "passed": True,
                "desc": "종가가 월봉 SMA10 상회",
            }
        ],
    )
    sig = build_lot_order_signal(
        lot=lot,
        metrics=_metrics_for(lot),
        current_price=73_420.0,
        algo_configs={},
        global_hard_stop_loss_pct=-0.15,
    )
    assert sig.action == SignalAction.SELL
    assert sig.market == Market.KR
    assert sig.price_type == PriceType.LIMIT
    assert sig.price == 73_400.0  # KR tick size 100
    assert sig.qty == 15
    assert sig.lot_id == "lot_kr_m1"
    assert sig.metadata["target_price"] == 84_000.0
    assert sig.metadata["stop_loss_price"] == 65_100.0
    assert sig.metadata["monthly_sma_period"] == 10
    assert len(sig.conditions) == 1

    fig = _build_price_chart(_sample_ohlcv(260), sig, sig.price, lot.avg_price)
    assert len(fig.data) >= 3


def test_build_lot_order_signal_us_infinite_and_manual_fallback():
    us_lot = Lot(
        lot_id="lot_us_inf",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="2.2.0",
        buy_date="2026-08-01",
        qty=20,
        avg_price=50.0,
        status=LotStatus.OPEN,
        algo_state={"current_round": 5.0, "division_count": 40, "target_roi": 0.10},
    )
    us_sig = build_lot_order_signal(
        lot=us_lot,
        metrics=_metrics_for(us_lot),
        current_price=52.346,
        algo_configs={},
        global_hard_stop_loss_pct=-0.15,
    )
    assert us_sig.market == Market.US
    assert us_sig.price == 52.35
    assert us_sig.metadata["target_price"] == 55.0
    assert us_sig.metadata["stop_loss_price"] == 42.5

    manual_lot = Lot(
        lot_id="lot_manual",
        symbol="000660",
        market="KR",
        algo_id="manual",
        algo_version="1.0.0",
        buy_date="2026-09-01",
        qty=5,
        avg_price=150_000.0,
        status=LotStatus.OPEN,
    )
    manual_sig = build_lot_order_signal(
        lot=manual_lot,
        metrics=_metrics_for(manual_lot),
        current_price=None,  # fallback to avg_price
        algo_configs={},
        global_hard_stop_loss_pct=-0.15,
    )
    assert manual_sig.price == 150_000.0
    assert manual_sig.metadata["stop_loss_price"] == 127_500.0

    fig = _build_price_chart(_sample_ohlcv(120, base=150_000.0), manual_sig, manual_sig.price, manual_lot.avg_price)
    assert len(fig.data) >= 3


def test_dashboard_lot_order_executes_partial_sell_and_additional_buy():
    ctx = UserContext(
        user_id="tester_dash",
        sheet_id="sheet_dash_test",
        credentials=UserCredentials(),
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    lot = Lot(
        lot_id="lot_dash_1",
        symbol="005930",
        market="KR",
        algo_id="kr_fujimoto_126",
        algo_version="1.0.0",
        buy_date="2026-10-01",
        qty=10,
        avg_price=70_000.0,
        status=LotStatus.OPEN,
    )
    sheet.append_fills(
        [Fill(fill_id="fill_init_1", lot_id="lot_dash_1", side=FillSide.BUY, date="2026-10-01", qty=10, price=70_000.0)]
    )
    sheet.upsert_lots([lot])

    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis)

    base_sig = build_lot_order_signal(lot, _metrics_for(lot), current_price=75_000.0, algo_configs={})

    # Partial sell of 4 shares from the holding
    sell_sig = dataclasses.replace(base_sig, qty=4)
    sell_out = svc.execute_signal(sell_sig, user_confirmed=True)
    assert sell_out.executed is True
    updated_lot = next(l for l in sheet.load_lots(use_cache=False) if l.lot_id == "lot_dash_1")
    assert updated_lot.qty == 6
    assert updated_lot.status == LotStatus.OPEN

    # Additional buy of 2 shares into the same holding
    buy_sig = dataclasses.replace(base_sig, action=SignalAction.BUY, qty=2, price=74_000.0)
    buy_out = svc.execute_signal(buy_sig, user_confirmed=True)
    assert buy_out.executed is True
    updated_lot2 = next(l for l in sheet.load_lots(use_cache=False) if l.lot_id == "lot_dash_1")
    assert updated_lot2.qty == 8
    assert updated_lot2.lot_id == "lot_dash_1"


def test_kr_after_hours_price_types_and_kis_order_payload(tmp_path, monkeypatch):
    from datetime import datetime
    from core.algorithms.base import get_supported_price_types, validate_price_type_for_phase
    from core.kis.client import KISClient
    from core.market_calendar import KST, kr_after_hours_phase

    # 1. Exact boundary phase detection (KRX after-close 15:40~16:00, KRX after-market 16:00~20:00)
    assert kr_after_hours_phase(datetime(2026, 11, 30, 10, 0, tzinfo=KST)) is None
    assert kr_after_hours_phase(datetime(2026, 11, 30, 15, 30, 0, tzinfo=KST)) is None
    assert kr_after_hours_phase(datetime(2026, 11, 30, 15, 39, 59, tzinfo=KST)) is None
    assert kr_after_hours_phase(datetime(2026, 11, 30, 15, 40, 0, tzinfo=KST)) == "AFTER_CLOSE"
    assert kr_after_hours_phase(datetime(2026, 11, 30, 15, 59, 59, tzinfo=KST)) == "AFTER_CLOSE"
    assert kr_after_hours_phase(datetime(2026, 11, 30, 16, 0, 0, tzinfo=KST)) == "AFTER_MARKET"
    assert kr_after_hours_phase(datetime(2026, 11, 30, 19, 59, 59, tzinfo=KST)) == "AFTER_MARKET"
    assert kr_after_hours_phase(datetime(2026, 11, 30, 20, 0, 0, tzinfo=KST)) is None
    assert kr_after_hours_phase(datetime(2026, 11, 28, 15, 50, tzinfo=KST)) is None  # Saturday

    # 2. Only phase-valid order types are offered (hidden during regular hours, exclusive per after-hours phase)
    reg = get_supported_price_types("KR", "BUY", kr_after_hours=None)
    assert PriceType.AFTER_HOURS_CLOSE not in reg
    assert PriceType.AFTER_MARKET_LIMIT not in reg

    ac = get_supported_price_types("KR", "SELL", kr_after_hours="AFTER_CLOSE")
    assert ac == [PriceType.AFTER_HOURS_CLOSE]
    assert PriceType.AFTER_HOURS_CLOSE.requires_price is False

    am = get_supported_price_types("KR", "BUY", kr_after_hours="AFTER_MARKET")
    assert am == [PriceType.AFTER_MARKET_LIMIT, PriceType.AFTER_MARKET_BEST, PriceType.AFTER_MARKET_PRIORITY]
    assert PriceType.AFTER_MARKET_LIMIT.requires_price is True
    assert PriceType.AFTER_MARKET_BEST.requires_price is False
    assert PriceType.AFTER_MARKET_PRIORITY.requires_price is False

    # 2b. Boundary-crossing validation blocks mismatched order types instead of silently swapping
    assert validate_price_type_for_phase("KR", "BUY", PriceType.LIMIT, kr_after_hours="AFTER_CLOSE") is not None
    assert validate_price_type_for_phase("KR", "SELL", PriceType.AFTER_HOURS_CLOSE, kr_after_hours="AFTER_MARKET") is not None
    assert validate_price_type_for_phase("KR", "BUY", PriceType.AFTER_MARKET_LIMIT, kr_after_hours=None) is not None
    assert validate_price_type_for_phase("KR", "SELL", PriceType.AFTER_HOURS_CLOSE, kr_after_hours="AFTER_CLOSE") is None
    assert validate_price_type_for_phase("KR", "BUY", PriceType.AFTER_MARKET_LIMIT, kr_after_hours="AFTER_MARKET") is None

    # 3. KISClient sends ORD_DVSN 06 (ORD_UNPR="0"), 41 (priced), and 44 (ORD_UNPR="0")
    ctx = UserContext(
        "u_ah",
        UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=False),
        "sheet_ah",
        base_data_dir=tmp_path / "data",
    )
    client = KISClient(ctx, calls_per_second=100.0)
    monkeypatch.setattr(client, "get_access_token", lambda: "tok")

    sent_bodies: list[dict] = []
    sent_tr_ids: list[str] = []

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"rt_cd": "0", "output": {"ODNO": "99999"}, "msg1": "OK"}

    def fake_post(url, headers=None, json=None, timeout=None):
        sent_bodies.append(dict(json))
        sent_tr_ids.append(str((headers or {}).get("tr_id", "")))
        return FakeResp()

    monkeypatch.setattr(client._session, "post", fake_post)

    res1 = client.place_order("005930", "SELL", 2, 71_000.0, market="KR", price_type=PriceType.AFTER_HOURS_CLOSE.value)
    assert res1["success"] is True
    assert sent_tr_ids[-1] == "TTTC0011U"
    assert sent_bodies[-1]["ORD_DVSN"] == "06"
    assert sent_bodies[-1]["ORD_UNPR"] == "0"
    assert sent_bodies[-1]["EXCG_ID_DVSN_CD"] == "KRX"

    res2 = client.place_order("005930", "BUY", 2, 71_000.0, market="KR", price_type=PriceType.AFTER_MARKET_LIMIT.value)
    assert res2["success"] is True
    assert sent_tr_ids[-1] == "TTTC0012U"
    assert sent_bodies[-1]["ORD_DVSN"] == "41"
    assert sent_bodies[-1]["ORD_UNPR"] == "71000"
    assert sent_bodies[-1]["EXCG_ID_DVSN_CD"] == "KRX"

    res3 = client.place_order("005930", "SELL", 2, 71_000.0, market="KR", price_type=PriceType.AFTER_MARKET_BEST.value)
    assert res3["success"] is True
    assert sent_bodies[-1]["ORD_DVSN"] == "44"
    assert sent_bodies[-1]["ORD_UNPR"] == "0"

    # 4. OrderService live-KIS 3b guard blocks after-hours order types outside their valid window
    class FakePersistentSheet(UserSheetManager):
        @property
        def is_in_memory(self) -> bool:
            return False

    ctx_live = UserContext(
        "u_live_guard",
        UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=False),
        "sheet_live_guard",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data_live",
    )
    sheet_live = FakePersistentSheet(ctx_live, InMemorySheetBackend(ctx_live.sheet_id))
    sheet_live.save_user_settings(ctx_live.settings)
    svc = OrderService(ctx_live, sheet_live, client)

    monkeypatch.setattr("core.execution.order_service.kr_after_hours_phase", lambda: None)
    from core.algorithms.base import Signal
    bad_sig = Signal(
        action=SignalAction.BUY,
        algo_id="kr_monthly_trend",
        algo_version="1.0.0",
        symbol="005930",
        market=Market.KR,
        price_type=PriceType.AFTER_MARKET_LIMIT,
        price=71_000.0,
        qty=1,
    )
    sent_before = len(sent_bodies)
    out = svc.execute_signal(bad_sig, user_confirmed=True)
    assert out.executed is False
    assert out.decision == "ORDER_FAILED"
    assert len(sent_bodies) == sent_before  # blocked before calling KIS API!

    # 5. KISClient.inquire_ccnl uses new TR ID TTTC0081R and EXCG_ID_DVSN_CD="KRX"
    ccnl_calls: list[tuple[str, dict]] = []

    class FakeGetResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"output1": []}

    def fake_get(url, headers=None, params=None, timeout=None):
        ccnl_calls.append((str((headers or {}).get("tr_id", "")), dict(params or {})))
        return FakeGetResp()

    monkeypatch.setattr(client._session, "get", fake_get)
    client.inquire_ccnl(order_no="99999", market="KR")
    assert ccnl_calls[-1][0] == "TTTC0081R"
    assert ccnl_calls[-1][1]["EXCG_ID_DVSN_CD"] == "ALL"
    assert ccnl_calls[-1][1]["ODNO"] == ""


def test_order_dialog_phase_transition_blocks_click_and_refreshes_options(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from core.algorithms.base import Signal
    from core.data.cache_store import SharedMarketCache
    from core.data.market_data_provider import HybridMarketDataProvider
    from core.notifier.telegram import TelegramNotifier
    from ui.auth import AppServices

    ctx = UserContext(
        "u_at",
        UserCredentials(is_mock=True),
        "sheet_at",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data",
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(tmp_path / "shared"),
        kis_client=kis,
        fdr_listing_fn=lambda _m: pd.DataFrame([{"Code": "005930", "Name": "삼성전자", "Market": "KOSPI"}]),
    )
    provider.register_symbol_names("KR", {"005930": "삼성전자"})
    services = AppServices(ctx=ctx, sheet=sheet, kis=kis, data_provider=provider, notifier=TelegramNotifier(ctx, dry_run=True))

    sig = Signal(
        action=SignalAction.BUY,
        algo_id="kr_monthly_trend",
        algo_version="1.0.0",
        symbol="005930",
        market=Market.KR,
        price_type=PriceType.LIMIT,
        price=70_000.0,
        qty=2,
        ts="2026-11-30T06:50:00Z",
    )

    current_phase = {"val": "AFTER_CLOSE"}
    monkeypatch.setattr("ui.components.order_dialog.kr_after_hours_phase", lambda: current_phase["val"])
    monkeypatch.setattr("ui.components.order_dialog._render_evidence_chart", lambda *a, **kw: None)

    def _app_script():
        import streamlit as st
        from ui.components.order_dialog import open_order_confirmation_dialog

        open_order_confirmation_dialog(st.session_state["_test_services"], st.session_state["_test_sig"], allow_action_switch=True)

    # Cold first run imports order_dialog/plotly; the default 3s AppTest timeout is flaky on slower machines/CI
    at = AppTest.from_function(_app_script, default_timeout=30)
    at.session_state["_test_services"] = services
    at.session_state["_test_sig"] = sig

    # 1. Open at 15:50 (AFTER_CLOSE) -> selectbox shows 장후시간외종가
    at.run()
    assert not at.exception
    assert at.selectbox[0].value == PriceType.AFTER_HOURS_CLOSE

    # 2. Time crosses 16:00 (AFTER_MARKET) right as user clicks "확인 후 주문 실행"
    #    -> MUST refresh options to 애프터마켓지정가, show warning, and NOT submit any order!
    current_phase["val"] = "AFTER_MARKET"
    ok_btn = next(b for b in at.button if b.label == "확인 후 주문 실행")
    ok_btn.click().run()
    assert not at.exception
    assert at.selectbox[0].value == PriceType.AFTER_MARKET_LIMIT
    assert any("시간대가 변경" in w.value for w in at.warning)
    assert len(kis.placed_orders) == 0

    # 3. User reviews updated option and clicks "확인 후 주문 실행" again -> now executes cleanly!
    ok_btn2 = next(b for b in at.button if b.label == "확인 후 주문 실행")
    ok_btn2.click().run()
    assert not at.exception
    assert len(kis.placed_orders) == 1
    assert kis.placed_orders[0]["price_type"] == PriceType.AFTER_MARKET_LIMIT.value


def test_cup_and_handle_pattern_persisted_on_buy_and_preserved_on_exit_and_chart(tmp_path):
    """Cup & Handle pattern metadata must survive BUY fill -> lot.algo_state -> order dialog & exit signal."""
    from core.algorithms.base import Signal
    from core.algorithms.kr_cup_and_handle import KRCupAndHandleAlgorithm

    ctx = UserContext(
        "u_cup",
        UserCredentials(is_mock=True),
        "sheet_cup",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data",
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis)

    ohlcv = _sample_ohlcv(120, base=70_000.0)
    cup_pat = {
        "p1_date": ohlcv["date"].iloc[20],
        "p1_price": 75_000.0,
        "cup_low_date": ohlcv["date"].iloc[45],
        "cup_low_price": 66_000.0,
        "p2_date": ohlcv["date"].iloc[75],
        "p2_price": 74_800.0,
        "handle_low_date": ohlcv["date"].iloc[85],
        "handle_low_price": 72_000.0,
        "breakout_date": ohlcv["date"].iloc[90],
        "pivot_price": 75_000.0,
        "cup_depth_pct": 12.0,
        "handle_depth_pct": 3.7,
    }
    buy_sig = Signal(
        action=SignalAction.BUY,
        algo_id="kr_cup_and_handle",
        algo_version="1.0.0",
        symbol="005930",
        market=Market.KR,
        price_type=PriceType.LIMIT,
        price=75_500.0,
        qty=5,
        metadata={
            "target_price": 84_000.0,
            "stop_loss_price": 71_000.0,
            "pivot_price": 75_000.0,
            "cup_pattern": cup_pat,
        },
    )

    outcome = svc.execute_signal(buy_sig, user_confirmed=True)
    assert outcome.executed
    lots = sheet.load_lots()
    assert len(lots) == 1
    lot = lots[0]
    assert lot.algo_state["pivot_price"] == 75_000.0
    assert lot.algo_state["cup_pattern"] == cup_pat
    assert lot.algo_state["target_price"] == 84_000.0
    assert lot.algo_state["stop_loss_price"] == 71_000.0

    # Dashboard "주문 확인" signal builder must carry cup_pattern & pivot_price and render cup overlay
    sell_dialog_sig = build_lot_order_signal(
        lot=lot,
        metrics=_metrics_for(lot),
        current_price=78_000.0,
        algo_configs={},
        global_hard_stop_loss_pct=-0.15,
    )
    assert sell_dialog_sig.metadata["pivot_price"] == 75_000.0
    assert sell_dialog_sig.metadata["cup_pattern"] == cup_pat
    fig = _build_price_chart(ohlcv, sell_dialog_sig, sell_dialog_sig.price, lot.avg_price)
    trace_names = [getattr(t, "name", "") for t in fig.data]
    assert any("컵앤핸들" in n for n in trace_names)

    # Algorithm evaluate_exit() must also preserve cup_pattern & pivot_price in SELL Signal.metadata
    exit_df = ohlcv.copy()
    exit_df.loc[exit_df.index[-1], "close"] = 85_000.0  # hits target_price
    algo = KRCupAndHandleAlgorithm()
    exit_sig = algo.evaluate_exit(lot, exit_df)
    assert exit_sig is not None
    assert exit_sig.metadata["pivot_price"] == 75_000.0
    assert exit_sig.metadata["cup_pattern"] == cup_pat
    assert exit_sig.metadata["target_price"] == 84_000.0
    assert exit_sig.metadata["stop_loss_price"] == 71_000.0


def test_us_daytime_phase_price_types_kis_payload_and_guards(tmp_path, monkeypatch):
    from datetime import datetime
    from core.algorithms.base import Signal, get_supported_price_types, validate_price_type_for_phase
    from core.kis.client import KISClient
    from core.market_calendar import KST, us_daytime_phase

    # 1. Exact boundary detection in Standard Time (EST: KST 10:00~18:00) and DST (EDT: KST 09:00~17:00)
    assert us_daytime_phase(datetime(2026, 12, 16, 9, 59, 59, tzinfo=KST)) is None
    assert us_daytime_phase(datetime(2026, 12, 16, 10, 0, 0, tzinfo=KST)) == "DAYTIME"
    assert us_daytime_phase(datetime(2026, 12, 16, 17, 59, 59, tzinfo=KST)) == "DAYTIME"
    assert us_daytime_phase(datetime(2026, 12, 16, 18, 0, 0, tzinfo=KST)) is None

    assert us_daytime_phase(datetime(2026, 7, 15, 8, 59, 59, tzinfo=KST)) is None
    assert us_daytime_phase(datetime(2026, 7, 15, 9, 0, 0, tzinfo=KST)) == "DAYTIME"
    assert us_daytime_phase(datetime(2026, 7, 15, 16, 59, 59, tzinfo=KST)) == "DAYTIME"
    assert us_daytime_phase(datetime(2026, 7, 15, 17, 0, 0, tzinfo=KST)) is None

    # Weekend & US holiday (Christmas) -> None
    assert us_daytime_phase(datetime(2026, 12, 19, 14, 0, tzinfo=KST)) is None  # Saturday
    assert us_daytime_phase(datetime(2026, 12, 20, 14, 0, tzinfo=KST)) is None  # Sunday
    assert us_daytime_phase(datetime(2026, 12, 25, 14, 0, tzinfo=KST)) is None  # Christmas (Fri)

    # 2. Supported price types & phase validation
    reg_buy = get_supported_price_types("US", "BUY", us_daytime=None)
    assert PriceType.US_DAYTIME_LIMIT not in reg_buy
    assert PriceType.LOC in reg_buy

    day_buy = get_supported_price_types("US", "BUY", us_daytime="DAYTIME")
    day_sell = get_supported_price_types("US", "SELL", us_daytime="DAYTIME")
    assert day_buy == [PriceType.US_DAYTIME_LIMIT]
    assert day_sell == [PriceType.US_DAYTIME_LIMIT]
    assert PriceType.US_DAYTIME_LIMIT.requires_price is True

    assert validate_price_type_for_phase("US", "BUY", PriceType.US_DAYTIME_LIMIT, us_daytime="DAYTIME") is None
    assert validate_price_type_for_phase("US", "BUY", PriceType.US_DAYTIME_LIMIT, us_daytime=None) is not None
    assert validate_price_type_for_phase("US", "BUY", PriceType.LIMIT, us_daytime="DAYTIME") is not None

    # 3. KISClient sends daytime-order endpoint with TTTS6036U (BUY) / TTTS6037U (SELL) on real account
    ctx_real = UserContext(
        "u_us_dt",
        UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=False),
        "sheet_us_dt",
        base_data_dir=tmp_path / "data_real",
    )
    client = KISClient(ctx_real, calls_per_second=100.0)
    monkeypatch.setattr(client, "get_access_token", lambda: "tok")

    sent: list[tuple[str, str, dict]] = []

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"rt_cd": "0", "output": {"ODNO": "77777"}, "msg1": "OK"}

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append((str(url), str((headers or {}).get("tr_id", "")), dict(json or {})))
        return FakeResp()

    monkeypatch.setattr(client._session, "post", fake_post)

    r_buy = client.place_order("AAPL", "BUY", 3, 210.5, market="US", price_type=PriceType.US_DAYTIME_LIMIT.value)
    assert r_buy["success"] is True
    assert sent[-1][0].endswith("/uapi/overseas-stock/v1/trading/daytime-order")
    assert sent[-1][1] == "TTTS6036U"
    assert sent[-1][2]["ORD_DVSN"] == "00"
    assert sent[-1][2]["OVRS_ORD_UNPR"] == "210.50"
    assert sent[-1][2]["ORD_SVR_DVSN_CD"] == "0"
    assert sent[-1][2]["CTAC_TLNO"] == ""
    assert sent[-1][2]["MGCO_APTM_ODNO"] == ""

    r_sell = client.place_order("AAPL", "SELL", 2, 215.0, market="US", price_type=PriceType.US_DAYTIME_LIMIT.value)
    assert r_sell["success"] is True
    assert sent[-1][0].endswith("/uapi/overseas-stock/v1/trading/daytime-order")
    assert sent[-1][1] == "TTTS6037U"
    assert sent[-1][2]["ORD_DVSN"] == "00"

    # Mock KISClient rejects US daytime order without sending HTTP request
    ctx_mock = UserContext(
        "u_us_dt_mock",
        UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=True),
        "sheet_us_dt_mock",
        base_data_dir=tmp_path / "data_mock",
    )
    mock_http_client = KISClient(ctx_mock, calls_per_second=100.0)
    monkeypatch.setattr(mock_http_client._session, "post", fake_post)
    before_mock = len(sent)
    r_mock = mock_http_client.place_order("AAPL", "BUY", 1, 210.5, market="US", price_type=PriceType.US_DAYTIME_LIMIT.value)
    assert r_mock["success"] is False
    assert "모의투자" in r_mock["message"]
    assert len(sent) == before_mock

    # 4. OrderService guards: block us_infinite_buying and outside-window live KIS daytime orders
    class FakePersistentSheet(UserSheetManager):
        @property
        def is_in_memory(self) -> bool:
            return False

    ctx_live = UserContext(
        "u_us_live_guard",
        UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=False),
        "sheet_us_live_guard",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data_live_us",
    )
    sheet_live = FakePersistentSheet(ctx_live, InMemorySheetBackend(ctx_live.sheet_id))
    sheet_live.save_user_settings(ctx_live.settings)
    svc = OrderService(ctx_live, sheet_live, client)

    inf_dt_sig = Signal(
        action=SignalAction.BUY,
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        symbol="TQQQ",
        market=Market.US,
        price_type=PriceType.US_DAYTIME_LIMIT,
        price=50.0,
        qty=1,
    )
    out_inf = svc.execute_signal(inf_dt_sig, user_confirmed=True)
    assert out_inf.executed is False
    assert out_inf.decision == "ORDER_FAILED"
    assert "무한매수" in out_inf.message

    monkeypatch.setattr("core.execution.order_service.us_daytime_phase", lambda: None)
    non_inf_dt_sig = Signal(
        action=SignalAction.BUY,
        algo_id="us_monthly_trend",
        algo_version="1.0.0",
        symbol="AAPL",
        market=Market.US,
        price_type=PriceType.US_DAYTIME_LIMIT,
        price=210.0,
        qty=1,
    )
    sent_before = len(sent)
    out_closed = svc.execute_signal(non_inf_dt_sig, user_confirmed=True)
    assert out_closed.executed is False
    assert out_closed.decision == "ORDER_FAILED"
    assert len(sent) == sent_before


def test_order_dialog_us_daytime_enabled_for_non_infinite_and_skipped_for_infinite(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from core.algorithms.base import Signal
    from core.data.cache_store import SharedMarketCache
    from core.data.market_data_provider import HybridMarketDataProvider
    from core.notifier.telegram import TelegramNotifier
    from ui.auth import AppServices

    ctx = UserContext(
        "u_us_at",
        UserCredentials(is_mock=True),
        "sheet_us_at",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data",
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(tmp_path / "shared"),
        kis_client=kis,
        fdr_listing_fn=lambda _m: pd.DataFrame([{"Symbol": "AAPL", "Name": "Apple"}]),
    )
    provider.register_symbol_names("US", {"AAPL": "Apple", "TQQQ": "ProShares UltraPro QQQ"})
    services = AppServices(ctx=ctx, sheet=sheet, kis=kis, data_provider=provider, notifier=TelegramNotifier(ctx, dry_run=True))

    current_phase = {"val": "DAYTIME"}
    monkeypatch.setattr("ui.components.order_dialog.us_daytime_phase", lambda: current_phase["val"])
    monkeypatch.setattr("ui.components.order_dialog._render_evidence_chart", lambda *a, **kw: None)
    monkeypatch.setattr("ui.components.order_dialog.load_infinite_context", lambda *a, **kw: None)

    def _app_script():
        import streamlit as st
        from ui.components.order_dialog import open_order_confirmation_dialog

        open_order_confirmation_dialog(st.session_state["_test_services"], st.session_state["_test_sig"], allow_action_switch=True)

    # 1. Non-infinite US signal during DAYTIME -> shows 주간거래지정가 and handles transition to regular
    us_sig = Signal(
        action=SignalAction.BUY,
        algo_id="us_monthly_trend",
        algo_version="1.0.0",
        symbol="AAPL",
        market=Market.US,
        price_type=PriceType.LIMIT,
        price=210.0,
        qty=2,
        ts="2026-12-16T05:00:00Z",
    )
    at = AppTest.from_function(_app_script, default_timeout=30)
    at.session_state["_test_services"] = services
    at.session_state["_test_sig"] = us_sig
    at.run()
    assert not at.exception
    assert at.selectbox[0].value == PriceType.US_DAYTIME_LIMIT
    assert at.selectbox[0].options == [PriceType.US_DAYTIME_LIMIT]

    # Boundary crossing (18:00 KST -> None): refreshes options to regular LIMIT, warns, does not submit
    current_phase["val"] = None
    next(b for b in at.button if b.label == "확인 후 주문 실행").click().run()
    assert not at.exception
    assert at.selectbox[0].value == PriceType.LIMIT
    assert any("시간대가 변경" in w.value for w in at.warning)
    assert len(kis.placed_orders) == 0

    # 2. Infinite Buying US signal during DAYTIME -> keeps regular US options (LOC/지정가/LOO), NOT 주간거래지정가
    current_phase["val"] = "DAYTIME"
    inf_sig = Signal(
        action=SignalAction.BUY,
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        symbol="TQQQ",
        market=Market.US,
        price_type=PriceType.LOC,
        price=50.0,
        qty=4,
        ts="2026-12-16T05:00:00Z",
    )
    at_inf = AppTest.from_function(_app_script, default_timeout=30)
    at_inf.session_state["_test_services"] = services
    at_inf.session_state["_test_sig"] = inf_sig
    at_inf.run()
    assert not at_inf.exception
    assert at_inf.selectbox[0].value == PriceType.LOC
    assert PriceType.US_DAYTIME_LIMIT not in at_inf.selectbox[0].options

    # 3. Live mock KISClient (is_mock=True, not MockKISClient) during DAYTIME
    #    -> keeps regular US order types so mock users are not blocked from ordering
    from core.kis.client import KISClient

    ctx_live_mock = UserContext(
        "u_us_live_mock",
        UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=True),
        "sheet_us_live_mock",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data_live_mock",
    )
    live_mock_kis = KISClient(ctx_live_mock, calls_per_second=100.0)
    services_live_mock = AppServices(
        ctx=ctx_live_mock,
        sheet=sheet,
        kis=live_mock_kis,
        data_provider=provider,
        notifier=TelegramNotifier(ctx_live_mock, dry_run=True),
    )
    at_lm = AppTest.from_function(_app_script, default_timeout=30)
    at_lm.session_state["_test_services"] = services_live_mock
    at_lm.session_state["_test_sig"] = us_sig
    at_lm.run()
    assert not at_lm.exception
    assert at_lm.selectbox[0].value == PriceType.LIMIT
    assert PriceType.US_DAYTIME_LIMIT not in at_lm.selectbox[0].options
    assert any("모의투자" in c.value for c in at_lm.caption)


def test_us_pending_order_session_date_holidays_and_daytime_0400_et_expiry(tmp_path, monkeypatch):
    from datetime import date, datetime
    from core.algorithms.base import Signal
    from core.execution.order_service import (
        _is_us_daytime_pending_order,
        _is_us_pending_session_closed,
        _us_order_session_date,
    )
    from core.ledger.models import PendingOrder, PendingOrderStatus
    from core.market_calendar import US_EASTERN

    # 1. Thanksgiving Eve 2026-11-25 (Wed) 21:00 ET -> skips Thanksgiving 11-26 (Thu) -> session date 2026-11-27 (Fri)
    thx_eve_po = PendingOrder(
        order_no="10001",
        symbol="AAPL",
        market="US",
        algo_id="us_monthly_trend",
        algo_version="1.0.0",
        side="BUY",
        req_qty=2,
        limit_price=210.0,
        status=PendingOrderStatus.SUBMITTED,
        order_date="2026-11-26",
        created_at=datetime(2026, 11, 25, 21, 0, tzinfo=US_EASTERN).isoformat(),
        metadata={"price_type": PriceType.LIMIT.value},
    )
    assert _is_us_daytime_pending_order(thx_eve_po) is False
    assert _us_order_session_date(thx_eve_po) == date(2026, 11, 27)
    assert _is_us_pending_session_closed(thx_eve_po, us_now=datetime(2026, 11, 26, 16, 30, tzinfo=US_EASTERN)) is False
    assert _is_us_pending_session_closed(thx_eve_po, us_now=datetime(2026, 11, 27, 16, 29, tzinfo=US_EASTERN)) is False
    assert _is_us_pending_session_closed(thx_eve_po, us_now=datetime(2026, 11, 27, 16, 30, tzinfo=US_EASTERN)) is True

    # Friday night 2026-12-18 21:00 ET -> skips weekend -> Monday 2026-12-21
    fri_po = PendingOrder(
        order_no="10002",
        symbol="AAPL",
        market="US",
        algo_id="us_monthly_trend",
        algo_version="1.0.0",
        side="BUY",
        req_qty=1,
        limit_price=210.0,
        status=PendingOrderStatus.SUBMITTED,
        order_date="2026-12-19",
        created_at=datetime(2026, 12, 18, 21, 0, tzinfo=US_EASTERN).isoformat(),
        metadata={"price_type": PriceType.LOC.value},
    )
    assert _us_order_session_date(fri_po) == date(2026, 12, 21)

    # 2. US daytime order created at KST 11:00 (2026-12-15 21:00 ET -> session 2026-12-16) expires at 04:00 ET
    dt_po = PendingOrder(
        order_no="20001",
        symbol="AAPL",
        market="US",
        algo_id="us_fujimoto_126",
        algo_version="1.0.0",
        side="BUY",
        req_qty=5,
        recorded_filled_qty=0,
        limit_price=200.0,
        status=PendingOrderStatus.SUBMITTED,
        order_date="2026-12-16",
        created_at=datetime(2026, 12, 15, 21, 0, tzinfo=US_EASTERN).isoformat(),
        metadata={"price_type": PriceType.US_DAYTIME_LIMIT.value, "next_entry_stage": 1},
    )
    assert _is_us_daytime_pending_order(dt_po) is True
    assert _us_order_session_date(dt_po) == date(2026, 12, 16)
    assert _is_us_pending_session_closed(dt_po, us_now=datetime(2026, 12, 16, 3, 59, tzinfo=US_EASTERN)) is False
    assert _is_us_pending_session_closed(dt_po, us_now=datetime(2026, 12, 16, 4, 0, tzinfo=US_EASTERN)) is True

    # 3. At 09:30 ET (regular open), expired daytime PendingOrder must NOT block stage guard or inflate today_bought_amount
    ctx = UserContext(
        "u_dt_exp",
        UserCredentials(is_mock=True),
        "sheet_dt_exp",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data_dt_exp",
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    sheet.upsert_pending_orders([dt_po])
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis)

    from core.market_calendar import KST

    monkeypatch.setattr(
        "core.execution.order_service.market_now",
        lambda m, dt=None: (
            datetime(2026, 12, 16, 9, 30, tzinfo=US_EASTERN)
            if dt is None and m.upper() == "US"
            else (
                datetime(2026, 12, 16, 23, 30, tzinfo=KST)
                if dt is None
                else dt.astimezone(US_EASTERN if m.upper() == "US" else KST)
            )
        ),
    )

    staged_sig = Signal(
        action=SignalAction.BUY,
        algo_id="us_fujimoto_126",
        algo_version="1.0.0",
        symbol="AAPL",
        market=Market.US,
        price_type=PriceType.LIMIT,
        price=200.0,
        qty=5,
        metadata={"next_entry_stage": 1},
    )
    assert svc._check_stage_guard(staged_sig, open_lots=[]) is None
    assert svc._today_bought_amount(Market.US) == 0.0

    # 4. sync_pending_orders at 04:05 ET marks unfilled daytime order as EXPIRED
    kis.confirmed_fills["20001"] = {
        "order_no": "20001",
        "ord_dt": "2026-12-16",
        "symbol": "AAPL",
        "side": "BUY",
        "ord_qty": 5,
        "filled_qty": 0,
        "unfilled_qty": 5,
        "avg_price": 0.0,
    }
    svc.sync_pending_orders(markets=["US"])
    refreshed = next(p for p in sheet.load_pending_orders(use_cache=False) if p.order_no == "20001")
    assert refreshed.status == PendingOrderStatus.EXPIRED


def test_kis_paged_get_preserves_ctx_padding_and_retries_sydb0050(tmp_path, monkeypatch):
    from core.kis.client import KISClient

    ctx = UserContext(
        "u_paged",
        UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=False),
        "sheet_paged",
        base_data_dir=tmp_path / "data_paged",
    )
    client = KISClient(ctx, calls_per_second=100.0)
    monkeypatch.setattr(client, "get_access_token", lambda: "tok")

    seen_calls: list[tuple[str, str, str]] = []
    padded_fk = "FK200_KEY   "
    padded_nk = "NK200_KEY   "
    responses = [
        # Attempt 1, page 1 -> returns padded continuation keys
        ({"tr_cont": "M"}, {"rt_cd": "0", "output": [{"id": 1}], "ctx_area_fk200": padded_fk, "ctx_area_nk200": padded_nk}),
        # Attempt 1, page 2 -> KIS SYDB0050 snapshot drift error
        ({}, {"rt_cd": "1", "msg_cd": "SYDB0050", "msg1": "조회이후에 자료가 변경되었습니다.(다시 조회하세요)"}),
        # Attempt 2, page 1 -> succeeds
        ({"tr_cont": "M"}, {"rt_cd": "0", "output": [{"id": 10}], "ctx_area_fk200": padded_fk, "ctx_area_nk200": padded_nk}),
        # Attempt 2, page 2 -> final page
        ({"tr_cont": "D"}, {"rt_cd": "0", "output": [{"id": 20}], "ctx_area_fk200": "", "ctx_area_nk200": ""}),
    ]

    class FakeResp:
        def __init__(self, headers: dict, payload: dict) -> None:
            self.headers = headers
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def fake_get(url, headers=None, params=None, timeout=None):
        seen_calls.append(
            (
                str((headers or {}).get("tr_cont", "")),
                str((params or {}).get("CTX_AREA_FK200", "")),
                str((params or {}).get("CTX_AREA_NK200", "")),
            )
        )
        hdrs, payload = responses.pop(0)
        return FakeResp(hdrs, payload)

    monkeypatch.setattr(client._session, "get", fake_get)
    rows, _ = client._paged_get(
        url="https://example.com/inquire-ccnl",
        tr_id="TTTS3035R",
        params={"CTX_AREA_FK200": "", "CTX_AREA_NK200": ""},
        ctx_keys=("CTX_AREA_FK200", "CTX_AREA_NK200"),
        out_key="output",
    )

    assert rows == [{"id": 10}, {"id": 20}]
    # Page 2 calls received unstripped padded keys; retry reset tr_cont and keys to ""
    assert seen_calls == [
        ("", "", ""),
        ("N", padded_fk, padded_nk),
        ("", "", ""),
        ("N", padded_fk, padded_nk),
    ]

    # Verify inquire_ccnl filters by PDNO=symbol and stops on page 1 once target order_no is found
    ccnl_req_params: list[dict] = []
    ccnl_responses = [
        (
            {"tr_cont": "M"},
            {
                "rt_cd": "0",
                "output": [
                    {
                        "odno": "0000001883",
                        "ord_dt": "20261217",
                        "pdno": "PLTR",
                        "sll_buy_dvsn_cd": "02",
                        "ft_ord_qty": "10",
                        "ft_ccld_qty": "10",
                        "nccs_qty": "0",
                        "ft_ccld_unpr3": "75.50",
                    }
                ],
                "ctx_area_fk200": padded_fk,
                "ctx_area_nk200": padded_nk,
            },
        ),
        # Page 2 would fail with SYDB0050 if requested — must NOT be requested!
        ({}, {"rt_cd": "1", "msg_cd": "SYDB0050", "msg1": "should not be reached"}),
    ]

    def fake_ccnl_get(url, headers=None, params=None, timeout=None):
        ccnl_req_params.append(dict(params or {}))
        hdrs, payload = ccnl_responses.pop(0)
        return FakeResp(hdrs, payload)

    monkeypatch.setattr(client._session, "get", fake_ccnl_get)
    ccnl_rows = client.inquire_ccnl(order_no="0000001883", market="US", symbol="PLTR")
    assert len(ccnl_req_params) == 1
    assert ccnl_req_params[0]["PDNO"] == "PLTR"
    assert len(ccnl_rows) == 1
    assert ccnl_rows[0]["order_no"] == "0000001883"
    assert ccnl_rows[0]["filled_qty"] == 10
