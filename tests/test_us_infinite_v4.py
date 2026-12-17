"""
Comprehensive unit & lifecycle tests for US Infinite Buying V4.0
(matching KIS_Auto_Trader V4.0 commits 99171324 & 2462a4dd).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

from core.algorithms import Market, PriceType, Signal, SignalAction, USInfiniteBuyingAlgorithm
from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
from core.data.cache_store import SharedMarketCache
from core.data.market_data_provider import HybridMarketDataProvider
from core.execution.order_service import OrderService
from core.execution.runner import run_us_infinite_buying
from core.kis.client import MockKISClient
from core.ledger.models import Lot, LotStatus, PendingOrderStatus
from core.ledger.onboarding import build_infinite_buying_initial_state, register_existing_holding
from core.notifier.telegram import TelegramNotifier
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager
from ui.components.responsive_cards import compute_lot_guidance


def _make_df(closes: List[float], start_day: int = 1) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(closes):
        d = f"2026-11-{start_day + i:02d}"
        rows.append({"date": d, "open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1000})
    return pd.DataFrame(rows)


def _make_ctx(tmp_path: Path) -> UserContext:
    return UserContext(
        user_id="v4_user",
        credentials=UserCredentials(is_mock=True),
        sheet_id="sheet_v4",
        settings=UserSettings(
            execution_mode=ExecutionMode.FULL_AUTO,
            max_daily_buy_amount_usd=50_000.0,
            max_symbol_weight_pct=1.0,
            max_concurrent_symbols=10,
            min_cash_buffer_pct=0.0,
        ),
        base_data_dir=tmp_path / "data",
    )


def test_v4_star_percent_and_default_target_roi() -> None:
    algo = USInfiniteBuyingAlgorithm()
    # TQQQ 40-split (15%): 15 - 0.75 * T
    assert algo.default_target_roi("TQQQ") == 0.15
    assert algo.default_target_roi("SOXL") == 0.20
    assert algo.star_percent(0.0, 40, 0.15) == pytest.approx(15.0)
    assert algo.star_percent(10.0, 40, 0.15) == pytest.approx(7.5)
    assert algo.star_percent(20.0, 40, 0.15) == pytest.approx(0.0)
    assert algo.star_percent(30.0, 40, 0.15) == pytest.approx(-7.5)
    # SOXL 40-split (20%): 20 - T
    assert algo.star_percent(10.0, 40, 0.20) == pytest.approx(10.0)
    assert algo.star_percent(30.0, 40, 0.20) == pytest.approx(-10.0)


def test_v4_first_buy_and_normal_mode_orders() -> None:
    algo = USInfiniteBuyingAlgorithm()
    df = _make_df([48.0, 49.0, 50.0])

    # 1. First buy (no lot): 1 LOC buy at current_price * (1 + 0.10) = $55.00
    sigs = algo.generate_daily_signals("TQQQ", df, lot=None, params={"total_budget_usd": 4000.0, "division_count": 40})
    assert len(sigs) == 1
    assert sigs[0].action == SignalAction.BUY
    assert sigs[0].price_type == PriceType.LOC
    assert sigs[0].price == 55.0
    assert sigs[0].qty == int(100.0 / 55.0)  # $4000 / 40 = $100 -> 1 share
    assert sigs[0].metadata["v4_kind"] == "BUY_FIRST"
    assert sigs[0].metadata["round_inc"] == 1.0

    # 2. Second half (T=25 >= 20): 2 sells (quarter + limit) + 1 LOC buy (BUY_STAR, round_inc=1.0)
    lot = Lot(
        lot_id="lot_1",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        buy_date="2026-11-01",
        qty=40,
        avg_price=50.0,
        algo_state={
            "current_round": 25.0,
            "division_count": 40,
            "total_budget_usd": 4000.0,
            "v4_mode": "NORMAL",
            "realized_pnl": 100.0,
        },
    )
    sigs2 = algo.generate_daily_signals("TQQQ", df, lot=lot)
    sells = {s.metadata["v4_kind"]: s for s in sigs2 if s.action == SignalAction.SELL}
    buys = [s for s in sigs2 if s.action == SignalAction.BUY]

    # star_pct = 15 * (1 - 50/40) = -3.75%, star_point = 50 * 0.9625 = 48.125 -> 48.12 or 48.13
    expected_sp = round(50.0 * (1.0 - 0.0375), 2)
    assert sells["SELL_QUARTER"].qty == 10
    assert sells["SELL_QUARTER"].price_type == PriceType.LOC
    assert sells["SELL_QUARTER"].price == expected_sp
    assert sells["SELL_LIMIT"].qty == 30
    assert sells["SELL_LIMIT"].price_type == PriceType.LIMIT
    assert sells["SELL_LIMIT"].price == 57.5

    # cash = 4000 + 100 - 2000 = 2100, one_round = 2100 / (40 - 25) = 140
    assert len(buys) == 1
    assert buys[0].metadata["v4_kind"] == "BUY_STAR"
    assert buys[0].metadata["round_inc"] == 1.0
    assert buys[0].price == round(expected_sp - 0.01, 2)
    assert buys[0].qty == int(140.0 / buys[0].price)


def test_v4_star_point_floor_guard() -> None:
    """Extreme negative star% never produces <= $0.00 sell/buy price."""
    algo = USInfiniteBuyingAlgorithm()
    lot = Lot(
        lot_id="lot_floor",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        buy_date="2026-11-01",
        qty=4,
        avg_price=0.05,
        algo_state={"current_round": 38.0, "division_count": 40, "total_budget_usd": 1000.0, "target_roi": 1.2},
    )
    sigs = algo.generate_daily_signals("TQQQ", _make_df([0.05]), lot=lot)
    for s in sigs:
        assert s.price >= 0.01


def test_v4_reverse_mode_orders_and_recovery_guard() -> None:
    algo = USInfiniteBuyingAlgorithm()
    # 6 days of candles; session_date = 2026-11-06 should exclude day 6 (close=100) and average days 1..5 = 40.0
    df = _make_df([38.0, 39.0, 40.0, 41.0, 42.0, 100.0], start_day=1)
    assert algo.reverse_base_price(df, session_date="2026-11-06") == pytest.approx(40.0)

    # Day 1 of reverse mode (T = 39.5 > 39): unconditional sell 2/40 of 80 = 4 shares, NO buy
    lot_day1 = Lot(
        lot_id="lot_rev",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        buy_date="2026-11-01",
        qty=80,
        avg_price=60.0,
        algo_state={
            "current_round": 39.5,
            "division_count": 40,
            "total_budget_usd": 5000.0,
            "v4_mode": "REVERSE",
            "reverse_first_sell_done": False,
        },
    )
    sigs_d1 = algo.generate_daily_signals(
        "TQQQ", _make_df([40.0, 40.0, 40.0, 40.0, 40.0]), lot=lot_day1, extra={"current_price": 45.0}
    )
    assert len(sigs_d1) == 1
    assert sigs_d1[0].action == SignalAction.SELL
    assert sigs_d1[0].metadata["v4_kind"] == "REV_SELL_FIRST"
    assert sigs_d1[0].qty == 4
    assert sigs_d1[0].price == round(45.0 * 0.90, 2)

    # Guard: T = 39.2 > 39 -> must NOT exit reverse mode even if price > avg * (1 - 0.15) = 51.0
    st_guard, note_guard = algo.evaluate_v4_mode_transition(
        {"current_round": 39.2, "v4_mode": "REVERSE", "reverse_first_sell_done": True},
        total_qty=80,
        avg_price=60.0,
        current_price=55.0,
        division=40,
        target_roi=0.15,
    )
    assert st_guard["v4_mode"] == "REVERSE"
    assert st_guard["reverse_first_sell_done"] is True
    assert note_guard is None

    # Day 2+ of reverse mode (T = 37.525 <= 39, price = 45 < 51): REV_SELL at base=$40 + REV_BUY at $39.99
    lot_day2 = Lot(
        lot_id="lot_rev",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        buy_date="2026-11-01",
        qty=76,
        avg_price=60.0,
        algo_state={
            "current_round": 37.525,
            "division_count": 40,
            "total_budget_usd": 5000.0,
            "v4_mode": "REVERSE",
            "reverse_first_sell_done": True,
            "realized_pnl": -80.0,
        },
    )
    sigs_d2 = algo.generate_daily_signals(
        "TQQQ", df, lot=lot_day2, extra={"current_price": 45.0, "session_date": "2026-11-06"}
    )
    by_kind = {s.metadata["v4_kind"]: s for s in sigs_d2}
    assert "REV_SELL" in by_kind and "REV_BUY" in by_kind
    assert by_kind["REV_SELL"].qty == 3  # floor(76 * 2 / 40) = 3
    assert by_kind["REV_SELL"].price == 40.0
    # cash = 5000 - 80 - 76*60 = 360 -> cash/4 = 90 -> int(90 / 39.99) = 2 shares
    assert by_kind["REV_BUY"].price == 39.99
    assert by_kind["REV_BUY"].qty == 2

    # Recovery: T = 37.525 <= 39 and price = 55 > 60 * 0.85 = 51 -> returns to NORMAL keeping T
    st_rec, note_rec = algo.evaluate_v4_mode_transition(
        lot_day2.algo_state,
        total_qty=76,
        avg_price=60.0,
        current_price=55.0,
        division=40,
        target_roi=0.15,
    )
    assert st_rec["v4_mode"] == "NORMAL"
    assert st_rec["current_round"] == pytest.approx(37.525)
    assert note_rec is not None


def test_v4_fill_state_math_matches_original_examples() -> None:
    algo = USInfiniteBuyingAlgorithm()

    # Reverse mode original example (40-split): T=39.5 -> rev sell -> 37.525 -> rev buy -> 38.14375
    st = {"current_round": 39.5, "division_count": 40, "v4_mode": "REVERSE", "reverse_first_sell_done": False, "realized_pnl": 0.0}
    st = algo.apply_fill_to_state(st, side="SELL", v4_kind="REV_SELL_FIRST", fill_qty=4, fill_price=40.0, prev_avg_price=50.0)
    assert st["current_round"] == pytest.approx(37.525)
    assert st["reverse_first_sell_done"] is True
    assert st["realized_pnl"] == pytest.approx(-40.0)

    st = algo.apply_fill_to_state(st, side="BUY", v4_kind="REV_BUY", fill_qty=3, fill_price=39.99, prev_avg_price=50.0)
    assert st["current_round"] == pytest.approx(38.14375)

    # Normal mode quarter sell (T x 0.75) and limit sell (T x 0.25) + legacy key cleanup
    st_norm = {
        "current_round": 10.0,
        "division_count": 40,
        "v4_mode": "NORMAL",
        "realized_pnl": 0.0,
        "exhaust_action": "AUTO",
        "exhausted": True,
    }
    st_q = algo.apply_fill_to_state(st_norm, side="SELL", v4_kind="SELL_QUARTER", fill_qty=10, fill_price=52.0, prev_avg_price=50.0)
    assert st_q["current_round"] == pytest.approx(7.5)
    assert st_q["realized_pnl"] == pytest.approx(20.0)
    assert "exhaust_action" not in st_q and "exhausted" not in st_q

    st_l = algo.apply_fill_to_state(st_norm, side="SELL", v4_kind="SELL_LIMIT", fill_qty=30, fill_price=57.5, prev_avg_price=50.0)
    assert st_l["current_round"] == pytest.approx(2.5)
    assert st_l["realized_pnl"] == pytest.approx(225.0)


def test_order_service_same_day_limit_sell_and_loc_buy_order_priority(tmp_path: Path) -> None:
    """When SELL_LIMIT (3/4) and BUY_STAR (LOC) both fill on the same day, sync_pending_orders settles SELL before BUY."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    lot, fill, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=40,
        avg_price=50.0,
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        algo_state=build_infinite_buying_initial_state(
            qty=40, avg_price=50.0, total_budget_usd=4000.0, division_count=40, current_round_override=10.0
        ),
    )
    sheet.append_fills([fill])
    sheet.upsert_lots([lot])

    class DeferredBothMockKIS(MockKISClient):
        def __init__(self, c: UserContext) -> None:
            super().__init__(c)
            self.release = False

        def inquire_ccnl(self, order_no: str = "", market: str = "US", lookback_days: int = 5) -> List[Dict[str, Any]]:
            if not self.release:
                return []
            return super().inquire_ccnl(order_no=order_no, market=market, lookback_days=lookback_days)

    kis = DeferredBothMockKIS(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    # Submit BUY first, then SELL_LIMIT (deliberately reverse submission order)
    buy_sig = Signal(
        SignalAction.BUY, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LOC, 48.0, qty=2,
        lot_id=lot.lot_id, metadata={"v4_kind": "BUY_STAR", "round_inc": 0.5},
    )
    sell_sig = Signal(
        SignalAction.SELL, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LIMIT, 57.5, qty=30,
        lot_id=lot.lot_id, metadata={"v4_kind": "SELL_LIMIT"},
    )
    assert svc.execute_signal(buy_sig, user_confirmed=False).decision == "SUBMITTED"
    assert svc.execute_signal(sell_sig, user_confirmed=False).decision == "SUBMITTED"

    # Both fill on same session -> SELL_LIMIT must settle first: T = 10 * 0.25 + 0.5 = 3.0 (NOT (10+0.5)*0.25 = 2.625)
    kis.release = True
    svc.sync_pending_orders(markets=("US",))

    updated_lots = sheet.load_lots(use_cache=False)
    assert len(updated_lots) == 1
    assert updated_lots[0].qty == 12
    assert updated_lots[0].algo_state["current_round"] == pytest.approx(3.0)
    assert updated_lots[0].algo_state["realized_pnl"] == pytest.approx(30 * 7.5)
    assert all(po.status == PendingOrderStatus.FILLED for po in sheet.load_pending_orders(use_cache=False))


def test_runner_persists_v4_reverse_transition_and_ui_card(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    # Legacy v2.x exhausted lot (T=40, exhaust_action=AUTO)
    lot, fill, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=80,
        avg_price=60.0,
        algo_id="us_infinite_buying",
        algo_version="2.1.0",
        algo_state={
            "current_round": 40.0,
            "division_count": 40,
            "total_budget_usd": 5000.0,
            "exhaust_action": "AUTO",
            "exhausted": True,
        },
    )
    sheet.append_fills([fill])
    sheet.upsert_lots([lot])

    kis = MockKISClient(ctx)
    kis.quotes["TQQQ"] = {"symbol": "TQQQ", "price": 50.0, "open": 49.5, "high": 51.0, "low": 49.0, "volume": 5000}
    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(tmp_path / "data" / "shared"),
        kis_client=kis,
        fdr_reader=lambda sym, s, e: _make_df([48.0, 49.0, 50.0, 50.0, 50.0]),
    )
    outcomes = run_us_infinite_buying(
        ctx, sheet, kis, provider, symbols=["TQQQ"], notifier=TelegramNotifier(ctx, dry_run=True)
    )
    # Day 1 reverse sell executes (4 shares), T -> 40 * 0.95 = 38.0, reverse_first_sell_done = True, legacy keys removed
    assert len(outcomes) == 1
    assert outcomes[0].executed
    final_lot = sheet.load_lots(use_cache=False)[0]
    assert final_lot.qty == 76
    assert final_lot.algo_state["v4_mode"] == "REVERSE"
    assert final_lot.algo_state["reverse_first_sell_done"] is True
    assert final_lot.algo_state["current_round"] == pytest.approx(38.0)
    assert "exhaust_action" not in final_lot.algo_state

    # UI card renders V4.0 reverse mode info cleanly
    lines = compute_lot_guidance(final_lot, avg_price=final_lot.avg_price, current_price=50.0, algo_configs={})
    assert any("리버스모드" in ln for ln in lines)
    assert any("복귀" in ln for ln in lines)


def test_order_dialog_infinite_avg_price_progression_chart() -> None:
    from core.ledger.models import Fill, FillSide
    from ui.components.order_dialog import _build_price_chart, build_infinite_avg_price_series

    dates = pd.date_range("2026-09-15", periods=15, freq="B")
    df = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": [60.0] * len(dates),
            "high": [62.0] * len(dates),
            "low": [58.0] * len(dates),
            "close": [60.0 - i * 0.5 for i in range(len(dates))],
            "volume": [1000] * len(dates),
        }
    )
    lot = Lot(
        lot_id="lot_inf_chart",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        buy_date="2026-09-22",
        qty=15,
        avg_price=58.0,
        algo_state={"current_round": 2.0, "division_count": 40, "total_budget_usd": 5000.0},
    )
    fills = [
        Fill("f1", lot.lot_id, FillSide.BUY, "2026-09-22", 10, 60.0, 0.0, 0.0, "O1"),
        Fill("f2", lot.lot_id, FillSide.BUY, "2026-09-25", 10, 56.0, 0.0, 0.0, "O2"),
        Fill("f3", lot.lot_id, FillSide.SELL, "2026-09-29", 5, 59.0, 0.0, 0.0, "O3"),
    ]
    series, start_dt = build_infinite_avg_price_series(pd.to_datetime(df["date"]), lot, fills)
    assert series is not None
    assert start_dt == pd.Timestamp("2026-09-22")
    # Before start date -> NaN
    assert pd.isna(series.iloc[0])
    # On 2026-09-22 -> 60.0, after 2026-09-25 buy -> (600 + 560) / 20 = 58.0, unchanged after partial sell
    by_date = dict(zip(df["date"], series))
    assert by_date["2026-09-22"] == pytest.approx(60.0)
    assert by_date["2026-09-25"] == pytest.approx(58.0)
    assert by_date["2026-09-29"] == pytest.approx(58.0)

    sig = Signal(
        SignalAction.BUY, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LOC, 55.0, qty=2, lot_id=lot.lot_id
    )
    fig = _build_price_chart(df, sig, order_price=55.0, avg_price=58.0, infinite_lot=lot, infinite_fills=fills)
    trace_names = [t.name for t in fig.data]
    assert "보유 평단가 추이" in trace_names
    assert "MA20" not in trace_names
    assert "MA60" not in trace_names

    # Also supports KIS inquire_ccnl execution history dicts directly
    kis_ccnl = [
        {"ord_dt": "2026-09-22", "symbol": "TQQQ", "side": "BUY", "filled_qty": 10, "avg_price": 60.0},
        {"ord_dt": "2026-09-25", "symbol": "TQQQ", "side": "BUY", "filled_qty": 10, "avg_price": 56.0},
        {"ord_dt": "2026-09-29", "symbol": "TQQQ", "side": "SELL", "filled_qty": 5, "avg_price": 59.0},
    ]
    series_kis, _ = build_infinite_avg_price_series(pd.to_datetime(df["date"]), lot, kis_ccnl)
    assert series_kis is not None
    by_date_kis = dict(zip(df["date"], series_kis))
    assert by_date_kis["2026-09-22"] == pytest.approx(60.0)
    assert by_date_kis["2026-09-25"] == pytest.approx(58.0)


def test_select_infinite_fills_preserves_sheet_history_on_reverse_sell() -> None:
    from core.ledger.models import Fill, FillSide
    from ui.components.order_dialog import _select_infinite_fills, build_infinite_avg_price_series

    dates = pd.date_range("2026-09-15", periods=15, freq="B")
    df = pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in dates]})
    lot = Lot(
        lot_id="lot_rev_chart",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        buy_date="2026-09-22",
        qty=15,
        avg_price=58.0,
    )
    sheet_fills = [
        Fill("f1", lot.lot_id, FillSide.BUY, "2026-09-22", 10, 60.0, 0.0, 0.0, "0001"),
        Fill("f2", lot.lot_id, FillSide.BUY, "2026-09-25", 10, 56.0, 0.0, 0.0, "0002"),
    ]
    # Regression: CTOS4001R fails/empty and TTTS3035R inquire_ccnl returns ONLY today's reverse sell
    ccnl_reverse_only = [
        {"order_no": "0003", "ord_dt": "2026-09-29", "symbol": "TQQQ", "side": "SELL", "filled_qty": 5, "avg_price": 50.0},
    ]
    chosen = _select_infinite_fills(lot, period_rows=[], ccnl_rows=ccnl_reverse_only, sheet_fills=sheet_fills)
    assert len(chosen) == 3  # both historical BUYs preserved + today's reverse SELL appended

    series, _ = build_infinite_avg_price_series(pd.to_datetime(df["date"]), lot, chosen)
    assert series is not None
    by_date = dict(zip(df["date"], series))
    assert by_date["2026-09-22"] == pytest.approx(60.0)
    assert by_date["2026-09-25"] == pytest.approx(58.0)
    assert by_date["2026-09-29"] == pytest.approx(58.0)

    # Full CTOS4001R history (e.g. onboarded lot with 1 sheet snapshot) is still preferred when richer
    onboarded_sheet = [Fill("f_onb", lot.lot_id, FillSide.BUY, "2026-09-25", 20, 58.0, 0.0, 0.0, "ONB")]
    full_period = [
        {"order_no": "1", "ord_dt": "2026-09-22", "symbol": "TQQQ", "side": "BUY", "filled_qty": 10, "avg_price": 60.0},
        {"order_no": "2", "ord_dt": "2026-09-25", "symbol": "TQQQ", "side": "BUY", "filled_qty": 10, "avg_price": 56.0},
        {"order_no": "3", "ord_dt": "2026-09-29", "symbol": "TQQQ", "side": "SELL", "filled_qty": 5, "avg_price": 50.0},
    ]
    chosen_period = _select_infinite_fills(lot, period_rows=full_period, ccnl_rows=[], sheet_fills=onboarded_sheet)
    assert chosen_period == full_period

    # Regression: incomplete CTOS4001R (missing pre-buy_date onboarded shares) must NOT replace accurate Sheet Fills
    # even when len(valid_period) >= len(lot_sheet_fills) after a reverse sell, and build_infinite_avg_price_series
    # must NOT fabricate a vertical jump on the last bar when replayed avg diverges sharply from lot.avg_price.
    lot_rev = Lot(
        lot_id="lot_rev_onb",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        buy_date="2026-09-22",
        qty=100,
        avg_price=55.0,
    )
    accurate_sheet = [
        Fill("f_o1", lot_rev.lot_id, FillSide.BUY, "2026-09-22", 80, 58.0, 0.0, 0.0, "ONB"),
        Fill("f_o2", lot_rev.lot_id, FillSide.BUY, "2026-09-25", 30, 47.0, 0.0, 0.0, "0010"),
        Fill("f_o3", lot_rev.lot_id, FillSide.SELL, "2026-09-29", 10, 42.0, 0.0, 0.0, "0011"),
    ]
    incomplete_period = [
        {"order_no": "0009", "ord_dt": "2026-09-22", "symbol": "TQQQ", "side": "BUY", "filled_qty": 15, "avg_price": 48.0},
        {"order_no": "0010", "ord_dt": "2026-09-25", "symbol": "TQQQ", "side": "BUY", "filled_qty": 15, "avg_price": 46.0},
        {"order_no": "0011", "ord_dt": "2026-09-29", "symbol": "TQQQ", "side": "SELL", "filled_qty": 10, "avg_price": 42.0},
    ]
    kept = _select_infinite_fills(lot_rev, period_rows=incomplete_period, ccnl_rows=[], sheet_fills=accurate_sheet)
    assert all(isinstance(x, Fill) for x in kept)
    series_kept, _ = build_infinite_avg_price_series(pd.to_datetime(df["date"]), lot_rev, kept)
    assert series_kept is not None
    by_dt_kept = dict(zip(df["date"], series_kept))
    assert by_dt_kept["2026-09-25"] == pytest.approx(55.0)
    assert by_dt_kept["2026-09-29"] == pytest.approx(55.0)
    assert float(series_kept.iloc[-1]) == pytest.approx(55.0)

    # Even if only incomplete fills are available, last bar must NOT artificially spike from 47.0 -> 55.0
    series_inc, _ = build_infinite_avg_price_series(pd.to_datetime(df["date"]), lot_rev, incomplete_period)
    assert series_inc is not None
    assert float(series_inc.iloc[-1]) == pytest.approx(47.0)


def test_v4_per_symbol_configs_override_global_params() -> None:
    algo = USInfiniteBuyingAlgorithm()
    params = {
        "total_budget_usd": 10_000.0,
        "division_count": 40,
        "target_roi": 0.15,
        "symbol_configs": {
            "TQQQ": {"total_budget_usd": 5000.0, "division_count": 40, "target_roi": 0.15},
            "SOXL": {"total_budget_usd": 6000.0, "division_count": 30, "target_roi": 0.20},
        },
    }
    p_tqqq = algo.resolve_symbol_params("TQQQ", params=params)
    p_soxl = algo.resolve_symbol_params("SOXL", params=params)
    p_other = algo.resolve_symbol_params("UPRO", params=params)

    assert (p_tqqq["total_budget_usd"], p_tqqq["division_count"], p_tqqq["target_roi"]) == (5000.0, 40, 0.15)
    assert (p_soxl["total_budget_usd"], p_soxl["division_count"], p_soxl["target_roi"]) == (6000.0, 30, 0.20)
    assert (p_other["total_budget_usd"], p_other["division_count"], p_other["target_roi"]) == (10_000.0, 40, 0.15)

    # First buy uses per-symbol budget ($6000 / 30 = $200 vs $5000 / 40 = $125)
    df = _make_df([50.0, 50.0])
    sig_tqqq = algo.generate_daily_signals("TQQQ", df, lot=None, params=params)[0]
    sig_soxl = algo.generate_daily_signals("SOXL", df, lot=None, params=params)[0]
    assert sig_tqqq.metadata["one_round"] == pytest.approx(125.0)
    assert sig_soxl.metadata["one_round"] == pytest.approx(200.0)
    assert sig_soxl.metadata["target_roi"] == pytest.approx(0.20)


def test_v4_risk_manager_exempts_infinite_from_weight_and_cash_buffer(tmp_path: Path) -> None:
    """Review #1: us_infinite_buying is exempt from max_symbol_weight_pct and min_cash_buffer_pct, but still checks cash."""
    from core.risk.risk_manager import RiskManager

    ctx = UserContext(
        user_id="risk_v4",
        credentials=UserCredentials(is_mock=True),
        sheet_id="sheet_risk_v4",
        settings=UserSettings(
            execution_mode=ExecutionMode.FULL_AUTO,
            max_daily_buy_amount_usd=10_000.0,
            max_symbol_weight_pct=0.25,
            min_cash_buffer_pct=0.10,
            max_concurrent_symbols=10,
        ),
        base_data_dir=tmp_path / "data",
    )
    rm = RiskManager(ctx, ctx.settings)
    existing_lot = Lot(
        lot_id="l_tqqq", symbol="TQQQ", market="US", algo_id="us_infinite_buying",
        algo_version="4.0.0", buy_date="2026-09-22", qty=120, avg_price=50.0,
    )
    inf_buy = Signal(
        SignalAction.BUY, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LOC, 50.0, qty=5
    )
    # Portfolio $22k, TQQQ $6k (27.3% > 25%), available cash $500 (after $250 buy = 1.1% < 10% buffer) -> ALLOWED for infinite
    res_inf = rm.check_buy_signal(
        inf_buy, open_lots=[existing_lot], today_bought_amount=0.0,
        total_portfolio_value=22_000.0, available_cash=500.0,
    )
    assert res_inf.allowed is True

    # Still rejected when order amount exceeds actual available cash ($600 > $500)
    inf_buy_over_cash = Signal(
        SignalAction.BUY, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LOC, 50.0, qty=12
    )
    res_over = rm.check_buy_signal(
        inf_buy_over_cash, open_lots=[existing_lot], today_bought_amount=0.0,
        total_portfolio_value=22_000.0, available_cash=500.0,
    )
    assert res_over.allowed is False
    assert "주문가능 현금 부족" in res_over.reason

    # Non-infinite strategy is still subject to max_symbol_weight_pct
    other_buy = Signal(
        SignalAction.BUY, "us_monthly_trend", "1.0.0", "TQQQ", Market.US, PriceType.LIMIT, 50.0, qty=5
    )
    res_other = rm.check_buy_signal(
        other_buy, open_lots=[existing_lot], today_bought_amount=0.0,
        total_portfolio_value=22_000.0, available_cash=10_000.0,
    )
    assert res_other.allowed is False
    assert "종목당 최대 비중 초과" in res_other.reason


def test_v4_sell_uses_configured_division_when_missing_from_lot_state(tmp_path: Path) -> None:
    """Review #2: Sell fill on a lot without division_count in algo_state uses configured division (e.g. 20, not 40)."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    sheet.save_algorithm_config("us_infinite_buying", enabled=True, params={"division_count": 20})

    lot, fill, _ = register_existing_holding(
        symbol="TQQQ", market="US", qty=40, avg_price=50.0,
        algo_id="us_infinite_buying", algo_version="4.0.0",
        algo_state={"current_round": 19.5, "v4_mode": "REVERSE", "reverse_first_sell_done": False},
    )
    sheet.append_fills([fill])
    sheet.upsert_lots([lot])

    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))
    sell_sig = Signal(
        SignalAction.SELL, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LOC, 45.0, qty=4,
        lot_id=lot.lot_id, metadata={"v4_kind": "REV_SELL_FIRST"},
    )
    out = svc.execute_signal(sell_sig, user_confirmed=False)
    assert out.executed
    updated = sheet.load_lots(use_cache=False)[0]
    # 20-split: 19.5 * (1 - 2/20) = 17.55 (NOT 40-split 18.525)
    assert updated.algo_state["current_round"] == pytest.approx(17.55)


def test_v4_partial_sell_reduces_t_proportionally_and_matches_full_fill(tmp_path: Path) -> None:
    """Review #4: Partial SELL_LIMIT reduces T proportionally; multi-chunk fills converge to exact T * 0.25."""
    algo = USInfiniteBuyingAlgorithm()
    # Single partial fill: 10 of 75 shares -> T=20 * (1 - 0.75 * 10/75) = 18.0 (NOT 5.0)
    st_partial = algo.apply_fill_to_state(
        {"current_round": 20.0, "division_count": 40, "v4_mode": "NORMAL", "realized_pnl": 0.0},
        side="SELL", v4_kind="SELL_LIMIT", fill_qty=10, fill_price=57.5, prev_avg_price=50.0,
        req_qty=75, prev_filled_qty=0,
    )
    assert st_partial["current_round"] == pytest.approx(18.0)

    # Multi-chunk partial fill via OrderService: 25/75 then 50/75 -> 15.0 then 5.0
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    lot, fill, _ = register_existing_holding(
        symbol="TQQQ", market="US", qty=100, avg_price=50.0,
        algo_id="us_infinite_buying", algo_version="4.0.0",
        algo_state=build_infinite_buying_initial_state(
            qty=100, avg_price=50.0, total_budget_usd=10_000.0, division_count=40, current_round_override=20.0
        ),
    )
    sheet.append_fills([fill])
    sheet.upsert_lots([lot])

    class ChunkedSellKIS(MockKISClient):
        def __init__(self, c: UserContext) -> None:
            super().__init__(c)
            self.stage = 1

        def inquire_ccnl(self, order_no: str = "", market: str = "US", lookback_days: int = 5) -> List[Dict[str, Any]]:
            if self.stage == 1:
                return [{"order_no": order_no, "symbol": "TQQQ", "side": "SELL", "filled_qty": 25, "unfilled_qty": 50, "avg_price": 57.5}]
            return [{"order_no": order_no, "symbol": "TQQQ", "side": "SELL", "filled_qty": 75, "unfilled_qty": 0, "avg_price": 57.5}]

    kis = ChunkedSellKIS(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))
    sell_sig = Signal(
        SignalAction.SELL, "us_infinite_buying", "4.0.0", "TQQQ", Market.US, PriceType.LIMIT, 57.5, qty=75,
        lot_id=lot.lot_id, metadata={"v4_kind": "SELL_LIMIT", "division_count": 40},
    )
    out1 = svc.execute_signal(sell_sig, user_confirmed=False)
    assert out1.executed
    lot_mid = sheet.load_lots(use_cache=False)[0]
    assert lot_mid.qty == 75
    assert lot_mid.algo_state["current_round"] == pytest.approx(15.0)
    assert lot_mid.algo_state["realized_pnl"] == pytest.approx(25 * 7.5)

    kis.stage = 2
    svc.sync_pending_orders(markets=("US",))
    lot_end = sheet.load_lots(use_cache=False)[0]
    assert lot_end.qty == 25
    assert lot_end.algo_state["current_round"] == pytest.approx(5.0)
    assert lot_end.algo_state["realized_pnl"] == pytest.approx(75 * 7.5)


def test_kis_inquire_us_buyable_cash_resolves_amex_for_soxl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review #5: inquire_us_buyable_cash uses _us_exchange_cache and retries AMEX/NYSE when NASD fails."""
    from unittest.mock import MagicMock
    from core.kis.client import KISClient

    ctx = UserContext(
        user_id="excg_test",
        credentials=UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=True),
        sheet_id="sheet_excg",
        base_data_dir=tmp_path / "data",
    )
    client = KISClient(ctx)
    client._access_token = "tok"
    from datetime import datetime, timedelta, timezone
    client._token_expires_at = datetime.now(timezone.utc) + timedelta(hours=1)

    # Case 1: cached AMS -> immediately sends OVRS_EXCG_CD="AMEX"
    client._us_exchange_cache["SOXL"] = "AMS"
    seen_exchanges: List[str] = []

    def fake_get(url, headers=None, params=None, timeout=None):
        excg = params.get("OVRS_EXCG_CD")
        seen_exchanges.append(excg)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if excg == "AMEX":
            resp.json.return_value = {"rt_cd": "0", "output": {"frcr_ord_psbl_amt1": "1234.56"}}
        else:
            resp.json.return_value = {"rt_cd": "1", "msg_cd": "EGW", "msg1": "wrong exchange"}
        return resp

    monkeypatch.setattr(client._session, "get", fake_get)
    assert client.inquire_us_buyable_cash(symbol="SOXL", price=40.0) == pytest.approx(1234.56)
    assert seen_exchanges == ["AMEX"]

    # Case 2: uncached SOXL (quote fails) -> tries NASD, fails, retries AMEX and succeeds
    client._us_exchange_cache.clear()
    seen_exchanges.clear()
    monkeypatch.setattr(client, "get_current_price", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("skip")))
    assert client.inquire_us_buyable_cash(symbol="SOXL", price=40.0) == pytest.approx(1234.56)
    assert seen_exchanges == ["NASD", "AMEX"]
    # Must not write inquire-psamount exchange into _us_exchange_cache (only balance/quote should populate it)
    assert "SOXL" not in client._us_exchange_cache


def test_v4_manual_order_on_reverse_lot_does_not_corrupt_t_or_first_day_flag() -> None:
    """Manual dashboard buy/sell (v4_kind='') on a REVERSE lot must not mutate T or flip reverse_first_sell_done."""
    algo = USInfiniteBuyingAlgorithm()
    base_state = {
        "current_round": 39.5,
        "division_count": 40,
        "v4_mode": "REVERSE",
        "reverse_first_sell_done": False,
        "realized_pnl": 0.0,
    }
    after_manual_sell = algo.apply_fill_to_state(
        base_state, side="SELL", v4_kind="", fill_qty=2, fill_price=45.0, prev_avg_price=60.0
    )
    assert after_manual_sell["current_round"] == pytest.approx(39.5)
    assert after_manual_sell["reverse_first_sell_done"] is False
    assert after_manual_sell["realized_pnl"] == pytest.approx(-30.0)

    after_manual_buy = algo.apply_fill_to_state(
        base_state, side="BUY", v4_kind="", fill_qty=2, fill_price=45.0, prev_avg_price=60.0
    )
    assert after_manual_buy["current_round"] == pytest.approx(39.5)
    assert after_manual_buy["reverse_first_sell_done"] is False


def test_v4_default_session_date_excludes_today_us_bar_in_reverse_base() -> None:
    """When session_date is omitted, generate_daily_signals defaults to US today so today's live candle is excluded."""
    from datetime import timedelta
    from core.market_calendar import market_now

    algo = USInfiniteBuyingAlgorithm()
    us_today = market_now("US").date()
    rows = []
    # 5 prior trading days with close=40.0 + today's in-progress candle with close=100.0
    for i in range(5, 0, -1):
        d = (us_today - timedelta(days=i)).strftime("%Y-%m-%d")
        rows.append({"date": d, "open": 40.0, "high": 41.0, "low": 39.0, "close": 40.0, "volume": 1000})
    rows.append({"date": us_today.strftime("%Y-%m-%d"), "open": 45.0, "high": 100.0, "low": 44.0, "close": 100.0, "volume": 1000})
    df = pd.DataFrame(rows)

    lot = Lot(
        lot_id="lot_rev_today",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="4.0.0",
        buy_date="2026-09-22",
        qty=76,
        avg_price=60.0,
        algo_state={
            "current_round": 37.5,
            "division_count": 40,
            "total_budget_usd": 5000.0,
            "v4_mode": "REVERSE",
            "reverse_first_sell_done": True,
            "realized_pnl": 0.0,
        },
    )
    # Pass current_price=45.0 (below recovery 60*0.85=51) without session_date in extra
    sigs = algo.generate_daily_signals("TQQQ", df, lot=lot, extra={"current_price": 45.0})
    rev_sell = next(s for s in sigs if s.metadata.get("v4_kind") == "REV_SELL")
    # Must average the 5 prior closes (40.0), NOT include today's 100.0 bar (which would give 52.0)
    assert rev_sell.price == pytest.approx(40.0)


def test_resolve_target_us_symbols_handles_empty_env_and_open_lots(tmp_path):
    """Empty US_INFINITE_SYMBOLS env var (GitHub Actions unset secret) must not yield symbols=[]."""
    from core.context import UserContext, UserCredentials
    from core.ledger.onboarding import register_existing_holding
    from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager
    from scripts.run_us_infinite_actions import resolve_target_us_symbols

    ctx = UserContext("u_syms", UserCredentials(is_mock=True), "sheet_syms", base_data_dir=tmp_path / "data")
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))

    # 1. Both Sheet and env empty, no open lots -> defaults to TQQQ, SOXL
    assert resolve_target_us_symbols(sheet, env_symbols="") == ["TQQQ", "SOXL"]

    # 2. Empty Sheet + empty env, but has an OPEN us_infinite_buying lot -> includes that lot's symbol
    lot, fill, _ = register_existing_holding(
        symbol="SOXL", market="US", qty=10, avg_price=30.0, algo_id="us_infinite_buying", algo_version="4.0.0"
    )
    sheet.upsert_lots([lot])
    sheet.append_fills([fill])
    assert resolve_target_us_symbols(sheet, env_symbols="") == ["SOXL"]

    # 3. Sheet setting present -> combines Sheet setting + active OPEN lots without duplicates
    sheet.save_setting("us_infinite_symbols", "TQQQ")
    assert resolve_target_us_symbols(sheet, env_symbols="") == ["TQQQ", "SOXL"]


def test_us_infinite_actions_skips_orders_after_us_close() -> None:
    """Morning 07:05 KST cron (17:05 EST / 18:05 EDT) is post-close; evening 22:10 KST is pre-close."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from scripts.run_us_infinite_actions import is_us_post_close

    kst = ZoneInfo("Asia/Seoul")
    # Winter (EST): 07:05 KST = 17:05 EST (post-close), 22:10 KST = 08:10 EST (pre-close)
    assert is_us_post_close(datetime(2026, 12, 8, 7, 5, tzinfo=kst)) is True
    assert is_us_post_close(datetime(2026, 12, 7, 22, 10, tzinfo=kst)) is False
    # Summer (EDT): 07:05 KST = 18:05 EDT (post-close), 22:10 KST = 09:10 EDT (pre-close)
    assert is_us_post_close(datetime(2026, 7, 8, 7, 5, tzinfo=kst)) is True
    assert is_us_post_close(datetime(2026, 7, 7, 22, 10, tzinfo=kst)) is False
