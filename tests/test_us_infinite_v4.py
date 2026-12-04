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
