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
    # First half (T=10 < 20): 1 Limit SELL (+10% = $55.00) + 2 LOC BUYs
    sells = [s for s in signals if s.action.value == "SELL"]
    buys = [s for s in signals if s.action.value == "BUY"]
    assert len(sells) == 1
    assert sells[0].price == 55.0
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
