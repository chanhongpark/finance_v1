"""Tests for daily reconciliation & existing holding manual registration/mapping/splitting."""
from datetime import date, timedelta

import pandas as pd

from core.algorithms import USInfiniteBuyingAlgorithm
from core.ledger.calculator import recalculate_lot_from_fills
from core.ledger.onboarding import (
    assign_algorithm_to_manual_lot,
    build_fujimoto_initial_state,
    build_infinite_buying_initial_state,
    register_existing_holding,
)
from core.ledger.reconciler import reconcile_holdings


def test_reconcile_creates_manual_lot_then_split_assigns_two_algorithms() -> None:
    kis_holdings = [
        {"symbol": "005930", "market": "KR", "qty": 100, "avg_price": 72_000.0},
    ]
    report = reconcile_holdings(kis_holdings, sheet_lots=[])
    assert not report.is_matched
    assert len(report.created_manual_lots) == 1
    manual_lot = report.created_manual_lots[0]
    assert manual_lot.algo_id == "manual"
    assert manual_lot.qty == 100

    all_fills = list(report.created_fills)

    # Split 60 shares to kr_monthly_trend, leaving 40 in manual_lot
    updated_lots, split_fills, audit = assign_algorithm_to_manual_lot(
        manual_lot=manual_lot,
        target_algo_id="kr_monthly_trend",
        target_algo_version="1.0.0",
        assign_qty=60,
        buy_date="2026-06-15",
    )
    all_fills.extend(split_fills)
    assert len(updated_lots) == 2
    rem_manual, monthly_lot = updated_lots[0], updated_lots[1]

    assert rem_manual.qty == 40
    assert monthly_lot.qty == 60
    assert monthly_lot.algo_id == "kr_monthly_trend"
    assert monthly_lot.buy_date == "2026-06-15"

    # Verify append-only Fills balance matches remaining qty on both lots
    assert recalculate_lot_from_fills(rem_manual, all_fills).remaining_qty == 40
    assert recalculate_lot_from_fills(monthly_lot, all_fills).remaining_qty == 60

    # Assign remaining 40 shares to Fujimoto 1:2:6 at Stage 2
    fujimoto_state = build_fujimoto_initial_state(entry_stage=2, exit_stage=0, base_entry_price=72_000.0)
    final_lots, _, _ = assign_algorithm_to_manual_lot(
        manual_lot=rem_manual,
        target_algo_id="kr_fujimoto_126",
        target_algo_version="1.0.0",
        assign_qty=40,
        algo_state=fujimoto_state,
    )
    assert final_lots[0].algo_id == "kr_fujimoto_126"
    assert final_lots[0].algo_state["entry_stage"] == 2

    # Re-reconcile: KIS(100) == Sheet(60 + 40) -> matched!
    report2 = reconcile_holdings(kis_holdings, sheet_lots=[monthly_lot, final_lots[0]])
    assert report2.is_matched


def test_manual_us_infinite_holding_auto_calculates_t_round_and_generates_orders() -> None:
    # Existing holding: 50 shares of TQQQ @ $50 = $2,500 invested out of $10,000 / 40 = $250/round -> T=10.0
    state = build_infinite_buying_initial_state(qty=50, avg_price=50.0, total_budget_usd=10_000.0, division_count=40)
    assert state["current_round"] == 10.0

    lot, _, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=50,
        avg_price=50.0,
        algo_id="us_infinite_buying",
        algo_version="2.1.0",
        algo_state=state,
    )

    today = date.today()
    df = pd.DataFrame(
        [
            {"date": (today - timedelta(days=2)).strftime("%Y-%m-%d"), "open": 49, "high": 51, "low": 48, "close": 50.0, "volume": 1000},
            {"date": (today - timedelta(days=1)).strftime("%Y-%m-%d"), "open": 50, "high": 52, "low": 49, "close": 51.0, "volume": 1200},
        ]
    )
    algo = USInfiniteBuyingAlgorithm()
    signals = algo.generate_daily_signals("TQQQ", df, lot=lot)
    # V4.0 First half (T=10 < 20, TQQQ default +15%):
    # 2 SELLs (1/4 quarter LOC at star_point=$53.75 + 3/4 limit at +15%=$57.50) + 2 LOC BUYs
    sells = [s for s in signals if s.action.value == "SELL"]
    buys = [s for s in signals if s.action.value == "BUY"]
    assert len(sells) == 2
    sell_by_kind = {s.metadata["v4_kind"]: s for s in sells}
    assert sell_by_kind["SELL_QUARTER"].qty == 12
    assert sell_by_kind["SELL_QUARTER"].price == 53.75
    assert sell_by_kind["SELL_LIMIT"].qty == 38
    assert sell_by_kind["SELL_LIMIT"].price == 57.5
    assert len(buys) == 2


def test_reconcile_auto_closes_duplicate_manual_lots_and_dedups_load_lots(tmp_path) -> None:
    from core.context import UserContext, UserCredentials
    from core.execution.runner import run_daily_reconciliation
    from core.kis.client import MockKISClient
    from core.ledger.models import LotStatus
    from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager

    ctx = UserContext("u_dup", UserCredentials(is_mock=True), "sheet_dup", base_data_dir=tmp_path / "data")
    backend = InMemorySheetBackend(ctx.sheet_id)
    sheet = UserSheetManager(ctx, backend)

    lot1, fill1, _ = register_existing_holding(
        symbol="018260",
        market="KR",
        qty=1,
        avg_price=239_500.0,
        algo_id="manual",
        algo_version="0.0.0",
        buy_date="2026-11-19",
    )
    lot2, fill2, _ = register_existing_holding(
        symbol="018260",
        market="KR",
        qty=1,
        avg_price=239_500.0,
        algo_id="manual",
        algo_version="0.0.0",
        buy_date="2026-11-19",
    )
    sheet.append_fills([fill1, fill2])
    sheet.upsert_lots([lot1, lot2])

    # Also inject a raw duplicate row with the same lot_id to verify load_lots deduplication
    backend.append_rows("Lots", [[lot1.to_sheet_row().get(c, "") for c in backend.headers["Lots"]]])
    sheet.invalidate_cache("Lots")
    assert len(sheet.load_lots(use_cache=False)) == 2

    # KIS actually holds only 1 share of 018260
    kis = MockKISClient(ctx)
    kis.holdings = [{"symbol": "018260", "market": "KR", "qty": 1, "avg_price": 239_500.0}]

    report = run_daily_reconciliation(ctx, sheet, kis, markets=("KR",))
    assert not report.is_matched
    assert len(report.closed_duplicate_lots) == 1
    assert report.closed_duplicate_lots[0].lot_id == lot2.lot_id
    assert report.closed_duplicate_lots[0].status == LotStatus.CLOSED
    assert report.closed_duplicate_lots[0].qty == 0

    # After reconciliation, only 1 OPEN lot remains and realized PnL on the closed duplicate is 0
    all_lots = sheet.load_lots(use_cache=False)
    all_fills = sheet.load_fills(use_cache=False)
    open_lots = [l for l in all_lots if l.status == LotStatus.OPEN and l.qty > 0]
    assert len(open_lots) == 1
    assert open_lots[0].lot_id == lot1.lot_id

    closed_metrics = recalculate_lot_from_fills(report.closed_duplicate_lots[0], all_fills)
    assert closed_metrics.remaining_qty == 0
    assert closed_metrics.realized_pnl == 0.0

    # Re-running reconciliation now matches 100%!
    report2 = run_daily_reconciliation(ctx, sheet, kis, markets=("KR",))
    assert report2.is_matched


def test_merge_manual_lot_into_existing_us_infinite_lot_full_and_partial() -> None:
    from core.ledger.models import LotStatus
    from core.ledger.onboarding import merge_manual_lot_into_existing

    # Existing US Infinite Buying lot: 10 shares of TQQQ @ $50.00 ($500 out of $10,000 / 40 -> T=2.0)
    init_state = build_infinite_buying_initial_state(qty=10, avg_price=50.0, total_budget_usd=10_000.0, division_count=40)
    target_lot, target_fill, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=10,
        avg_price=50.0,
        algo_id="us_infinite_buying",
        algo_version="2.2.0",
        buy_date="2026-11-01",
        algo_state=init_state,
    )

    # External buy of +5 shares creates a manual lot via reconciliation
    kis_holdings = [{"symbol": "TQQQ", "market": "US", "qty": 15, "avg_price": 48.0}]
    rec = reconcile_holdings(kis_holdings, sheet_lots=[target_lot])
    assert len(rec.created_manual_lots) == 1
    manual_lot = rec.created_manual_lots[0]
    assert manual_lot.qty == 5
    all_fills = [target_fill] + list(rec.created_fills)

    # Partial merge: merge 2 of 5 shares at actual fill price $44.00
    merged_state_1 = build_infinite_buying_initial_state(qty=12, avg_price=49.0, total_budget_usd=10_000.0, division_count=40)
    upd_lots_1, new_fills_1, audit_1 = merge_manual_lot_into_existing(
        manual_lot=manual_lot,
        target_lot=target_lot,
        existing_fills=all_fills,
        merge_qty=2,
        merge_price=44.0,
        buy_date="2026-11-28",
        algo_state_override=merged_state_1,
    )
    all_fills.extend(new_fills_1)
    rem_manual, merged_target = upd_lots_1
    assert rem_manual.status == LotStatus.OPEN
    assert rem_manual.qty == 3
    assert merged_target.qty == 12
    assert round(merged_target.avg_price, 2) == 49.0  # (10*50 + 2*44) / 12 = 588 / 12 = 49.0
    assert audit_1.action == "MERGE_MANUAL_LOT"

    # Full merge of remaining 3 shares at $45.00
    merged_state_2 = build_infinite_buying_initial_state(qty=15, avg_price=48.2, total_budget_usd=10_000.0, division_count=40)
    upd_lots_2, new_fills_2, _ = merge_manual_lot_into_existing(
        manual_lot=rem_manual,
        target_lot=merged_target,
        existing_fills=all_fills,
        merge_qty=3,
        merge_price=45.0,
        buy_date="2026-11-29",
        algo_state_override=merged_state_2,
    )
    all_fills.extend(new_fills_2)
    closed_manual, final_target = upd_lots_2

    assert closed_manual.status == LotStatus.CLOSED
    assert closed_manual.qty == 0
    assert final_target.status == LotStatus.OPEN
    assert final_target.qty == 15
    assert round(final_target.avg_price, 2) == 48.2  # (588 + 135) / 15 = 723 / 15 = 48.2

    # Verify append-only Fills accounting matches both lots cleanly (0 realized PnL on manual lot)
    m_manual = recalculate_lot_from_fills(closed_manual, all_fills)
    m_target = recalculate_lot_from_fills(final_target, all_fills)
    assert m_manual.remaining_qty == 0
    assert m_manual.realized_pnl == 0.0
    assert m_target.remaining_qty == 15
    assert round(m_target.avg_price, 2) == 48.2

    # Re-reconcile against KIS (15 shares) -> 100% matched with only 1 OPEN lot!
    rec2 = reconcile_holdings(kis_holdings, sheet_lots=[closed_manual, final_target])
    assert rec2.is_matched


def test_merge_backfills_missing_target_fills_so_subsequent_sell_preserves_qty(tmp_path) -> None:
    from core.algorithms.base import Market, PriceType, Signal, SignalAction
    from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
    from core.execution.order_service import OrderService
    from core.kis.client import MockKISClient
    from core.ledger.models import Lot, LotStatus
    from core.ledger.onboarding import merge_manual_lot_into_existing
    from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager

    ctx = UserContext(
        "u_bf",
        UserCredentials(is_mock=True),
        "sheet_bf",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data",
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    # Target lot exists in Lots sheet with 10 shares @ $50, but has NO prior rows in Fills!
    target_lot = Lot(
        lot_id="lot_no_fills",
        symbol="TQQQ",
        market="US",
        algo_id="us_infinite_buying",
        algo_version="2.2.0",
        buy_date="2026-11-01",
        qty=10,
        avg_price=50.0,
        status=LotStatus.OPEN,
    )
    manual_lot, manual_fill, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=5,
        avg_price=44.0,
        algo_id="manual",
        algo_version="0.0.0",
        buy_date="2026-11-28",
    )
    sheet.upsert_lots([target_lot, manual_lot])
    sheet.append_fills([manual_fill])

    updated_lots, new_fills, _ = merge_manual_lot_into_existing(
        manual_lot=manual_lot,
        target_lot=target_lot,
        existing_fills=sheet.load_fills(use_cache=False),
        merge_qty=5,
        merge_price=44.0,
        buy_date="2026-11-28",
    )
    assert any(f.order_no == "MANUAL_INIT_BACKFILL" for f in new_fills)
    sheet.append_fills(new_fills)
    sheet.upsert_lots(updated_lots)

    merged_target = next(l for l in sheet.load_lots(use_cache=False) if l.lot_id == "lot_no_fills")
    assert merged_target.qty == 15
    assert round(merged_target.avg_price, 2) == 48.0

    # Subsequent 3-share SELL via OrderService must leave 12 shares (NOT 5 - 3 = 2!)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis)
    sell_sig = Signal(
        action=SignalAction.SELL,
        algo_id="us_infinite_buying",
        algo_version="2.2.0",
        symbol="TQQQ",
        market=Market.US,
        price_type=PriceType.LIMIT,
        price=55.0,
        qty=3,
        lot_id="lot_no_fills",
    )
    out = svc.execute_signal(sell_sig, user_confirmed=True)
    assert out.executed is True
    after_sell = next(l for l in sheet.load_lots(use_cache=False) if l.lot_id == "lot_no_fills")
    assert after_sell.qty == 12
    assert after_sell.status == LotStatus.OPEN


def test_merge_preserves_paused_status_custom_keys_rejects_backdate_and_normalizes_kr_symbol() -> None:
    import pytest
    from core.ledger.models import Lot, LotStatus
    from core.ledger.onboarding import merge_manual_lot_into_existing

    # 1. Reconciler reverse-calculates implied incremental unit price: (15*48 - 10*50) / 5 = 44.0
    target_lot, target_fill, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=10,
        avg_price=50.0,
        algo_id="us_infinite_buying",
        algo_version="2.2.0",
        buy_date="2026-11-10",
        algo_state={
            "current_round": 2.0,
            "division_count": 40,
            "total_budget_usd": 10_000.0,
            "status": "PAUSED",
            "target_roi": 0.12,
            "exhaust_action": "LOWER_TARGET",
            "exhaust_target_roi": 0.06,
            "max_loc_premium_ratio": 0.10,
        },
    )
    rec = reconcile_holdings(
        [{"symbol": "TQQQ", "market": "US", "qty": 15, "avg_price": 48.0}],
        sheet_lots=[target_lot],
    )
    assert len(rec.created_manual_lots) == 1
    manual_lot = rec.created_manual_lots[0]
    assert round(manual_lot.avg_price, 2) == 44.0

    all_fills = [target_fill] + list(rec.created_fills)

    # 2. Backdated buy_date before target's latest fill date (2026-11-10) must raise ValueError
    with pytest.raises(ValueError, match="마지막 체결일"):
        merge_manual_lot_into_existing(
            manual_lot=manual_lot,
            target_lot=target_lot,
            existing_fills=all_fills,
            buy_date="2026-11-05",
        )

    # 3. Merging preserves PAUSED status and all custom per-lot keys even if override tries to set status=RUNNING
    upd_lots, _, _ = merge_manual_lot_into_existing(
        manual_lot=manual_lot,
        target_lot=target_lot,
        existing_fills=all_fills,
        buy_date="2026-11-28",
        algo_state_override={"current_round": 2.88, "status": "RUNNING"},
        preserve_status=True,
    )
    merged_target = upd_lots[1]
    assert merged_target.algo_state["status"] == "PAUSED"
    assert merged_target.algo_state["current_round"] == 2.88
    assert merged_target.algo_state["target_roi"] == 0.12
    assert merged_target.algo_state["exhaust_action"] == "LOWER_TARGET"
    assert merged_target.algo_state["exhaust_target_roi"] == 0.06
    assert merged_target.algo_state["max_loc_premium_ratio"] == 0.10

    # 4. KR symbol "5930" and "005930" match cleanly; mismatched symbol or market raises ValueError
    kr_target = Lot("lot_kr_t", "005930", "KR", "kr_monthly_trend", "1.0.0", "2026-11-01", qty=5, avg_price=70_000.0)
    kr_manual = Lot("lot_kr_m", "5930", "KR", "manual", "0.0.0", "2026-11-20", qty=2, avg_price=72_000.0)
    upd_kr, _, _ = merge_manual_lot_into_existing(kr_manual, kr_target, existing_fills=[], buy_date="2026-11-20")
    assert upd_kr[1].qty == 7

    with pytest.raises(ValueError, match="mismatch"):
        merge_manual_lot_into_existing(manual_lot, kr_target, existing_fills=[], buy_date="2026-11-28")


def test_partial_then_remaining_merge_passes_ui_guard_and_same_day_sell_and_outlier_price(tmp_path) -> None:
    import pytest
    from core.context import UserContext, UserCredentials
    from core.ledger.models import Fill, FillSide, LotStatus, generate_id
    from core.ledger.onboarding import merge_manual_lot_into_existing
    from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager
    from ui.components.lot_editor_dialog import validate_fresh_manual_lot

    ctx = UserContext("u_guard", UserCredentials(is_mock=True), "sheet_guard", base_data_dir=tmp_path / "data")
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))

    target_lot, target_fill, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=10,
        avg_price=50.0,
        algo_id="us_infinite_buying",
        algo_version="2.2.0",
        buy_date="2026-11-10",
    )
    manual_lot, manual_fill, _ = register_existing_holding(
        symbol="TQQQ",
        market="US",
        qty=5,
        avg_price=44.0,
        algo_id="manual",
        algo_version="0.0.0",
        buy_date="2026-11-28",
        note="대사 불일치 자동 생성 (KIS=15, Sheet=10)",
    )
    sheet.append_fills([target_fill, manual_fill])
    sheet.upsert_lots([target_lot, manual_lot])

    # 1. Partial merge (2 of 5 shares) passes UI guard
    fm1, fl1, ef1, err1 = validate_fresh_manual_lot(sheet, manual_lot.lot_id, 2)
    assert err1 is None and fm1 is not None
    upd1, nf1, _ = merge_manual_lot_into_existing(fm1, target_lot, ef1, merge_qty=2, buy_date="2026-11-28")
    sheet.append_fills(nf1)
    sheet.upsert_lots(upd1)
    # Original note prefix must be preserved
    assert "대사 불일치 자동 생성" in upd1[0].note

    # 2. Remaining merge (3 of 3 shares) MUST ALSO pass UI guard (was previously blocked!)
    fm2, fl2, ef2, err2 = validate_fresh_manual_lot(sheet, manual_lot.lot_id, 3)
    assert err2 is None and fm2 is not None and fm2.qty == 3
    ft2 = next(l for l in fl2 if l.lot_id == target_lot.lot_id)
    upd2, nf2, _ = merge_manual_lot_into_existing(fm2, ft2, ef2, merge_qty=3, buy_date="2026-11-29")
    sheet.append_fills(nf2)
    sheet.upsert_lots(upd2)
    assert upd2[0].status == LotStatus.CLOSED
    assert upd2[1].qty == 15

    # 3. Simulated partial failure (Fill written but Lot not updated) IS caught by UI guard
    m_broken, m_broken_fill, _ = register_existing_holding(
        symbol="SOXL", market="US", qty=4, avg_price=30.0, algo_id="manual", algo_version="0.0.0", buy_date="2026-11-20"
    )
    sheet.append_fills([m_broken_fill])
    sheet.upsert_lots([m_broken])
    # Append a SELL fill on m_broken without updating m_broken.qty in Lots
    sheet.append_fills(
        [Fill(generate_id("fill"), m_broken.lot_id, FillSide.SELL, "2026-11-21", 4, 30.0, 0.0, 0.0, "PARTIAL_FAIL")]
    )
    _, _, _, err_broken = validate_fresh_manual_lot(sheet, m_broken.lot_id, 4)
    assert err_broken is not None and "불일치" in err_broken

    # 4. Same-day SELL + same-day merge succeeds WITHOUT altering same-day realized PnL,
    #    and future buy_date is rejected
    today_str = date.today().strftime("%Y-%m-%d")
    tomorrow_str = (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    sell_fill = Fill(generate_id("fill"), target_lot.lot_id, FillSide.SELL, today_str, 5, 60.0, 0.0, 0.0, "S_TODAY")
    sheet.append_fills([sell_fill])
    fresh_t = next(l for l in sheet.load_lots(use_cache=False) if l.lot_id == target_lot.lot_id)
    fills_before_merge = sheet.load_fills(use_cache=False)
    pnl_before_merge = recalculate_lot_from_fills(fresh_t, fills_before_merge).realized_pnl

    extra_m, extra_mf, _ = register_existing_holding(
        symbol="TQQQ", market="US", qty=2, avg_price=40.0, algo_id="manual", algo_version="0.0.0", buy_date=today_str
    )
    fresh_fills = fills_before_merge + [extra_mf]

    with pytest.raises(ValueError, match="미래 날짜"):
        merge_manual_lot_into_existing(extra_m, fresh_t, fresh_fills, buy_date=tomorrow_str)

    upd_same_day, nf_same_day, _ = merge_manual_lot_into_existing(extra_m, fresh_t, fresh_fills, buy_date=today_str)
    assert upd_same_day[0].status == LotStatus.CLOSED
    # Realized PnL from today's SELL must be completely unchanged by same-day MERGE_FROM_* BUY!
    metrics_after_same_day = recalculate_lot_from_fills(upd_same_day[1], fresh_fills + nf_same_day)
    assert round(metrics_after_same_day.realized_pnl, 4) == round(pnl_before_merge, 4)
    assert metrics_after_same_day.remaining_qty == 12  # 15 - 5 sold + 2 merged

    # 4b. validate_fresh_manual_lot rejects a lot whose algo_id was already assigned in another tab
    assigned_lot, _, _ = register_existing_holding(
        symbol="AAPL", market="US", qty=3, avg_price=200.0, algo_id="us_monthly_trend", algo_version="1.0.0"
    )
    sheet.upsert_lots([assigned_lot])
    _, _, _, err_assigned = validate_fresh_manual_lot(sheet, assigned_lot.lot_id, 1)
    assert err_assigned is not None and "이미 알고리즘" in err_assigned

    # 4c. Same-day MERGE first, then same-day full SELL -> remaining 0, CLOSED, realized PnL = +125.0
    t_morning, t_morning_fill, _ = register_existing_holding(
        symbol="SOXL", market="US", qty=10, avg_price=50.0, algo_id="us_infinite_buying", algo_version="2.2.0", buy_date="2026-11-01"
    )
    m_morning, m_morning_fill, _ = register_existing_holding(
        symbol="SOXL", market="US", qty=5, avg_price=40.0, algo_id="manual", algo_version="0.0.0", buy_date=today_str
    )
    fills_m = [t_morning_fill, m_morning_fill]
    upd_m, nf_m, _ = merge_manual_lot_into_existing(
        m_morning, t_morning, fills_m, merge_qty=5, merge_price=40.0, buy_date=today_str
    )
    fills_m.extend(nf_m)
    merged_t = upd_m[1]
    assert merged_t.qty == 15

    # Full sell of 15 shares @ $55.0 on the exact same day (recorded after merge)
    full_sell_fill = Fill(generate_id("fill"), merged_t.lot_id, FillSide.SELL, today_str, 15, 55.0, 0.0, 0.0, "S_FULL_TODAY")
    fills_m.append(full_sell_fill)
    final_m = recalculate_lot_from_fills(merged_t, fills_m)
    assert final_m.remaining_qty == 0
    assert final_m.status == LotStatus.CLOSED
    assert round(final_m.realized_pnl, 4) == 125.0  # 15*55 - (10*50 + 5*40) = 825 - 700 = +125

    # 5. Reconciler implied price outlier (> ±50% of kis_avg) falls back to kis_avg with audit log
    skewed_lot, _, _ = register_existing_holding(
        symbol="NVDA", market="US", qty=100, avg_price=100.0, algo_id="us_monthly_trend", algo_version="1.0.0"
    )
    # KIS has 101 shares @ $102.0 -> implied price for 1 share = 101*102 - 100*100 = $302.0 (> 1.5 * 102)
    rec_outlier = reconcile_holdings(
        [{"symbol": "NVDA", "market": "US", "qty": 101, "avg_price": 102.0}],
        sheet_lots=[skewed_lot],
    )
    assert len(rec_outlier.created_manual_lots) == 1
    assert rec_outlier.created_manual_lots[0].avg_price == 102.0
    assert any(a.action == "RECONCILE_IMPLIED_PRICE_OUTLIER" for a in rec_outlier.audits)


def test_reconciliation_filters_by_requested_markets(tmp_path):
    """US-only reconciliation must ignore KR Sheet lots instead of reporting KIS 0 vs Sheet N."""
    from core.context import UserContext, UserCredentials
    from core.execution.runner import run_daily_reconciliation
    from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager

    ctx = UserContext("mkt_filter_user", UserCredentials(is_mock=True), "sheet_mkt_filter", base_data_dir=tmp_path / "data")
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))

    kr_lot, kr_fill, _ = register_existing_holding(
        symbol="004020", market="KR", qty=14, avg_price=30000.0, algo_id="kr_monthly_trend", algo_version="1.0.0"
    )
    us_lot, us_fill, _ = register_existing_holding(
        symbol="TQQQ", market="US", qty=10, avg_price=50.0, algo_id="us_infinite_buying", algo_version="4.0.0"
    )
    sheet.upsert_lots([kr_lot, us_lot])
    sheet.append_fills([kr_fill, us_fill])

    # 1. Direct reconcile_holdings with markets=("US",) ignores KR lots
    direct = reconcile_holdings(
        [{"symbol": "TQQQ", "market": "US", "qty": 10, "avg_price": 50.0}],
        sheet_lots=[kr_lot, us_lot],
        markets=("US",),
    )
    assert direct.is_matched
    assert direct.discrepancies == []

    # 2. run_daily_reconciliation with markets=("US",) only queries US and must NOT trip kill-switch on KR lots
    class _USOnlyKIS:
        def inquire_balance(self, market: str = "KR"):
            if market.upper() == "US":
                return [{"symbol": "TQQQ", "market": "US", "qty": 10, "avg_price": 50.0}]
            raise AssertionError("KR balance should not be queried for markets=('US',)")

    report = run_daily_reconciliation(ctx, sheet, _USOnlyKIS(), markets=("US",))
    assert report.is_matched
    assert report.discrepancies == []
    assert sheet.load_user_settings().trading_halted is False
