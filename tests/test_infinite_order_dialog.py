"""Order confirmation dialog for US Infinite Buying V4.0: status panel, today's recommendations, manual T reflection."""
from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import pytest

from core.algorithms import Market, PriceType, Signal, SignalAction, USInfiniteBuyingAlgorithm
from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
from core.execution.order_service import OrderService
from core.kis.client import MockKISClient
from core.ledger.models import LotMetrics, LotStatus
from core.ledger.onboarding import build_infinite_buying_initial_state, register_existing_holding
from core.notifier.telegram import TelegramNotifier
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager
from ui.components.infinite_order_panel import diff_vs_recommendation


def _make_df(closes: List[float]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"date": f"2026-11-{i + 1:02d}", "open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1000}
            for i, c in enumerate(closes)
        ]
    )


def _make_ctx(tmp_path: Path) -> UserContext:
    return UserContext(
        user_id="inf_dialog",
        credentials=UserCredentials(is_mock=True),
        sheet_id="sheet_inf_dialog",
        settings=UserSettings(
            execution_mode=ExecutionMode.SEMI_AUTO,
            max_daily_buy_amount_usd=50_000.0,
            max_symbol_weight_pct=1.0,
            max_concurrent_symbols=10,
            min_cash_buffer_pct=0.0,
        ),
        base_data_dir=tmp_path / "data",
    )


def _seed_lot(sheet: UserSheetManager):
    """40 shares @ $50, budget $8,000, 40 splits, T=10 -> cash $6,000, one-round $6,000 / 30 = $200."""
    lot, fill, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=40,
        avg_price=50.0,
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        algo_state=build_infinite_buying_initial_state(
            qty=40, avg_price=50.0, total_budget_usd=8000.0, division_count=40, current_round_override=10.0
        ),
    )
    sheet.append_fills([fill])
    sheet.upsert_lots([lot])
    return lot


def _rt(lot, price: float = 50.0):
    return USInfiniteBuyingAlgorithm.runtime_snapshot("TQQQ", lot=lot, params={}, current_price=price)


def test_runtime_snapshot_matches_generated_signals(tmp_path: Path) -> None:
    sheet = UserSheetManager(_make_ctx(tmp_path), InMemorySheetBackend("s"))
    lot = _seed_lot(sheet)
    rt = _rt(lot)
    assert rt["t_val"] == pytest.approx(10.0)
    assert rt["mode"] == "NORMAL" and rt["first_half"] is True
    assert rt["cash"] == pytest.approx(6000.0)
    assert rt["one_round"] == pytest.approx(200.0)
    assert rt["target_price"] == pytest.approx(57.5)

    sigs = USInfiniteBuyingAlgorithm().generate_daily_signals("TQQQ", _make_df([50.0] * 6), lot=lot, params={})
    by_kind = {s.metadata["v4_kind"]: s for s in sigs}
    assert by_kind["SELL_LIMIT"].price == rt["target_price"]
    assert by_kind["SELL_QUARTER"].price == rt["star_point"]


def test_manual_order_metadata_and_projection(tmp_path: Path) -> None:
    sheet = UserSheetManager(_make_ctx(tmp_path), InMemorySheetBackend("s"))
    rt = _rt(_seed_lot(sheet))

    buy_meta = USInfiniteBuyingAlgorithm.manual_order_metadata(rt, "BUY", 2, 50.0)
    assert buy_meta["v4_kind"] == "MANUAL_BUY"
    assert buy_meta["round_inc"] == pytest.approx(0.5)  # $100 / $200
    proj_buy = USInfiniteBuyingAlgorithm.project_after_fill(rt, "BUY", 2, 50.0, buy_meta)
    assert proj_buy["t_after"] == pytest.approx(10.5)
    assert proj_buy["cash_after"] == pytest.approx(5900.0)

    sell_meta = USInfiniteBuyingAlgorithm.manual_order_metadata(rt, "SELL", 10, 55.0)
    assert sell_meta["v4_kind"] == "MANUAL_SELL"
    assert sell_meta["manual_sell_t_mult"] == pytest.approx(0.75)
    proj_sell = USInfiniteBuyingAlgorithm.project_after_fill(rt, "SELL", 10, 55.0, sell_meta)
    assert proj_sell["t_after"] == pytest.approx(7.5)
    assert proj_sell["cash_after"] == pytest.approx(6550.0)

    # Partial fills of a manual sell must end at the same T as one full fill
    st1 = USInfiniteBuyingAlgorithm.apply_fill_to_state(
        dict(rt["state"]), side="SELL", v4_kind="MANUAL_SELL", fill_qty=4, fill_price=55.0, prev_avg_price=50.0,
        division=40, req_qty=10, prev_filled_qty=0, manual_sell_t_mult=0.75,
    )
    st2 = USInfiniteBuyingAlgorithm.apply_fill_to_state(
        st1, side="SELL", v4_kind="MANUAL_SELL", fill_qty=6, fill_price=55.0, prev_avg_price=50.0,
        division=40, req_qty=10, prev_filled_qty=4, manual_sell_t_mult=0.75,
    )
    assert st2["current_round"] == pytest.approx(7.5)


def test_order_service_applies_manual_buy_and_sell_to_t(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    lot = _seed_lot(sheet)
    svc = OrderService(ctx, sheet, MockKISClient(ctx), notifier=TelegramNotifier(ctx, dry_run=True))

    rt = _rt(lot)
    buy = Signal(
        SignalAction.BUY, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LIMIT, 50.0, qty=2,
        lot_id=lot.lot_id, metadata=USInfiniteBuyingAlgorithm.manual_order_metadata(rt, "BUY", 2, 50.0),
    )
    assert svc.execute_signal(buy, user_confirmed=True).executed
    lot_after_buy = next(l for l in sheet.load_lots(use_cache=False) if l.lot_id == lot.lot_id)
    assert lot_after_buy.qty == 42
    assert lot_after_buy.algo_state["current_round"] == pytest.approx(10.5)

    rt2 = _rt(lot_after_buy)
    sell = Signal(
        SignalAction.SELL, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LIMIT, 55.0, qty=21,
        lot_id=lot.lot_id, metadata=USInfiniteBuyingAlgorithm.manual_order_metadata(rt2, "SELL", 21, 55.0),
    )
    assert svc.execute_signal(sell, user_confirmed=True).executed
    lot_after_sell = next(l for l in sheet.load_lots(use_cache=False) if l.lot_id == lot.lot_id)
    assert lot_after_sell.qty == 21
    assert lot_after_sell.algo_state["current_round"] == pytest.approx(10.5 * 0.5)


def test_diff_vs_recommendation() -> None:
    rec = Signal(SignalAction.BUY, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LOC, 52.31, qty=3)
    assert diff_vs_recommendation(rec, SignalAction.BUY, PriceType.LOC, 52.31, 3) == []
    diffs = diff_vs_recommendation(rec, SignalAction.BUY, PriceType.LIMIT, 51.0, 5)
    assert any("유형" in d for d in diffs) and any("가격" in d for d in diffs) and any("수량" in d for d in diffs)


class _FakeProvider:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df

    def get_daily_ohlcv(self, symbol, market="US", lookback_days=60, include_live_quote=False):
        return self.df.copy()

    def format_symbol_display(self, symbol, market):
        return symbol


def _services(tmp_path: Path):
    from ui.auth import AppServices

    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    lot = _seed_lot(sheet)
    kis = MockKISClient(ctx)
    services = AppServices(
        ctx=ctx, sheet=sheet, kis=kis, data_provider=_FakeProvider(_make_df([50.0] * 6)),
        notifier=TelegramNotifier(ctx, dry_run=True),
    )
    return services, sheet, kis, lot


def _metrics(lot) -> LotMetrics:
    return LotMetrics(
        lot_id=lot.lot_id, remaining_qty=lot.qty, avg_price=lot.avg_price, total_buy_qty=lot.qty, total_sell_qty=0,
        total_buy_cost=lot.qty * lot.avg_price, total_sell_proceeds=0.0, total_fees_and_taxes=0.0,
        realized_pnl=0.0, realized_return_pct=0.0, holding_days=10, status=LotStatus.OPEN,
    )


def _app_script():
    import streamlit as st
    from ui.components.order_dialog import open_order_confirmation_dialog

    open_order_confirmation_dialog(
        st.session_state["_svc"], st.session_state["_sig"],
        allow_action_switch=st.session_state["_switch"], max_sell_qty=st.session_state.get("_max_q"),
    )


def test_dashboard_dialog_offers_recommendations_and_manual_buy_updates_t(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest
    from ui.components.order_dialog import build_lot_order_signal

    monkeypatch.setattr("ui.components.order_dialog._render_evidence_chart", lambda *a, **kw: None)
    services, sheet, kis, lot = _services(tmp_path)
    sig = build_lot_order_signal(lot, _metrics(lot), current_price=50.0, algo_configs={})

    at = AppTest.from_function(_app_script, default_timeout=30)
    at.session_state["_svc"] = services
    at.session_state["_sig"] = sig
    at.session_state["_switch"] = True
    at.session_state["_max_q"] = lot.qty
    at.run()
    assert not at.exception

    pick = next(s for s in at.selectbox if s.label == "주문 선택")
    # Today's V4 set (quarter sell + limit sell + 2 first-half LOC buys) + manual entry
    assert len(pick.options) == 5
    assert any("진행 회차 T = 10 / 40" in p.text for p in at.get("progress"))
    assert any("알고리즘 추천 주문 그대로" in s.value for s in at.success)

    pick.set_value(-1).run()
    assert not at.exception
    assert any("직접 입력 주문" in i.value for i in at.info)

    next(r for r in at.radio if r.label == "주문 구분").set_value(SignalAction.BUY).run()
    next(n for n in at.number_input if n.label == "주문 수량 (주)").set_value(2).run()
    assert any("T 10 → 10.5" in i.value for i in at.info)

    next(b for b in at.button if b.label == "확인 후 주문 실행").click().run()
    assert not at.exception
    assert len(kis.placed_orders) == 1
    updated = next(l for l in sheet.load_lots(use_cache=False) if l.lot_id == lot.lot_id)
    assert updated.qty == 42
    assert updated.algo_state["current_round"] == pytest.approx(10.5)


def test_recommendation_dialog_defaults_to_clicked_order_and_flags_edits(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("ui.components.order_dialog._render_evidence_chart", lambda *a, **kw: None)
    services, sheet, kis, lot = _services(tmp_path)
    sigs = USInfiniteBuyingAlgorithm().generate_daily_signals("TQQQ", _make_df([50.0] * 6), lot=lot, params={})
    clicked = next(s for s in sigs if s.metadata["v4_kind"] == "BUY_AVG")

    at = AppTest.from_function(_app_script, default_timeout=30)
    at.session_state["_svc"] = services
    at.session_state["_sig"] = clicked
    at.session_state["_switch"] = False
    at.run()
    assert not at.exception

    pick = next(s for s in at.selectbox if s.label == "주문 선택")
    assert len(pick.options) == 4  # no manual entry from the recommendations page
    assert any("평단 LOC 매수" in s.value for s in at.success)

    qty_in = next(n for n in at.number_input if n.label == "주문 수량 (주)")
    qty_in.set_value(int(qty_in.value) + 1).run()
    assert any("추천과 다름" in w.value and "수량" in w.value for w in at.warning)


def test_reverse_mode_status_panel_shows_base_and_recovery_prices(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest
    from ui.components.order_dialog import build_lot_order_signal

    captured_meta = {}

    def _capture_chart(services, chart_signal, *a, **kw):
        captured_meta.clear()
        captured_meta.update(chart_signal.metadata or {})

    monkeypatch.setattr("ui.components.order_dialog._render_evidence_chart", _capture_chart)
    services, sheet, _kis, _lot = _services(tmp_path)
    # Seed a reverse-mode lot (T = 40 > 39) with distinct closes so 5-day average is verifiable
    services.data_provider = _FakeProvider(_make_df([30.0, 32.0, 34.0, 36.0, 38.0, 40.0]))
    rev_lot, rev_fill, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=40,
        avg_price=50.0,
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        algo_state={
            **build_infinite_buying_initial_state(
                qty=40, avg_price=50.0, total_budget_usd=2000.0, division_count=40, current_round_override=40.0
            ),
            "v4_mode": "REVERSE",
            "reverse_first_sell_done": True,
        },
    )
    sheet.append_fills([rev_fill])
    sheet.upsert_lots([rev_lot])
    sig = build_lot_order_signal(rev_lot, _metrics(rev_lot), current_price=40.0, algo_configs={})

    at = AppTest.from_function(_app_script, default_timeout=30)
    at.session_state["_svc"] = services
    at.session_state["_sig"] = sig
    at.session_state["_switch"] = True
    at.session_state["_max_q"] = rev_lot.qty
    at.run()
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert "5일 평균 기준가" in metrics
    assert "복귀 기준가" in metrics
    assert "별% · 별지점" not in metrics
    assert "목표가" not in metrics
    # Latest 5 closes before session_date (2026-12-21 > 2026-11-06): avg(32, 34, 36, 38, 40) = 36.0
    assert metrics["5일 평균 기준가"] == "$36.00"
    assert metrics["복귀 기준가"] == "$42.50"  # 50 * (1 - 0.15)
    assert captured_meta.get("base_price") == pytest.approx(36.0)
    assert captured_meta.get("recovery_price") == pytest.approx(42.5)
    assert "star_point" not in captured_meta
    assert "target_price" not in captured_meta
