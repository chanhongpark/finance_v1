"""Regression tests for Google Sheets persistence, ledger integrity, and order safety (#1-#12)."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

from core.algorithms import Market, PriceType, Signal, SignalAction
from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
from core.execution.order_service import OrderService
from core.execution.runner import run_daily_reconciliation
from core.kis.client import MockKISClient
from core.ledger.calculator import _parse_date, recalculate_lot_from_fills
from core.ledger.models import Fill, FillSide, Lot, LotStatus, PendingOrder, PendingOrderStatus
from core.market_calendar import market_now
from core.notifier.telegram import TelegramNotifier
from core.sheets.schema import SCHEMA_VERSION, SHEET_SCHEMAS
from core.sheets.user_sheet_manager import GSpreadBackend, InMemorySheetBackend, UserSheetManager
from ui.auth import find_duplicate_sheet_ids


def _kst_today() -> date:
    """KIS business date (KST): the basis OrderService uses, independent of the runner's timezone."""
    return market_now("KR").date()


def _make_ctx(tmp_path: Path, user_id: str = "tester") -> UserContext:
    return UserContext(
        user_id=user_id,
        credentials=UserCredentials(kis_app_key="K", kis_app_secret="S", is_mock=True, telegram_chat_id="C"),
        sheet_id=f"sheet_{user_id}",
        settings=UserSettings(execution_mode=ExecutionMode.FULL_AUTO),
        base_data_dir=tmp_path / "data",
    )


def _make_mock_gspread_backend(ws: MagicMock, tab_name: str = "Lots", headers: List[str] | None = None) -> GSpreadBackend:
    backend = GSpreadBackend.__new__(GSpreadBackend)
    backend._ws_cache = {tab_name: ws}
    backend._headers_cache = {tab_name: list(headers)} if headers is not None else {}
    return backend


def test_gspread_uses_raw_and_numericise_ignore_and_no_clear_on_overwrite() -> None:
    """#1, #2, #4, #11: GSpreadBackend must use RAW, FORMATTED_VALUE (preserving leading zeros), and avoid ws.clear()."""
    ws = MagicMock()
    ws.get_values.return_value = [["symbol", "order_no"], ["005930", "00012345"]]
    ws.col_values.return_value = ["lot_id", "lot_1", "lot_2", "lot_3"]  # 4 existing rows
    backend = _make_mock_gspread_backend(ws, "Lots", SHEET_SCHEMAS["Lots"])

    records = backend.read_records("Lots")
    assert records[0]["symbol"] == "005930"
    assert records[0]["order_no"] == "00012345"
    ws.get_values.assert_called_once_with(value_render_option="FORMATTED_VALUE")

    backend.append_rows("Lots", [["lot_1", "005930"]])
    ws.append_rows.assert_called_once_with([["lot_1", "005930"]], value_input_option="RAW")

    backend.overwrite_table("Lots", ["lot_id", "symbol"], [["lot_1", "005930"]])
    ws.clear.assert_not_called()
    ws.update.assert_called_once_with(
        "A1",
        [["lot_id", "symbol"], ["lot_1", "005930"]],
        value_input_option="RAW",
    )
    # Only trailing rows 3..4 cleared after successful overwrite
    ws.batch_clear.assert_called_once_with(["A3:B4"])


def test_gspread_row_level_upsert_updates_only_matching_rows() -> None:
    """#5: upsert_rows_by_key updates existing lot rows in place and appends only new lots."""
    ws = MagicMock()
    headers = ["lot_id", "symbol", "qty"]
    ws.col_values.return_value = ["lot_id", "lot_a", "lot_b"]
    backend = _make_mock_gspread_backend(ws, "Lots", headers)

    backend.upsert_rows_by_key(
        "Lots",
        "lot_id",
        [
            {"lot_id": "lot_b", "symbol": "005930", "qty": 15},
            {"lot_id": "lot_c", "symbol": "000660", "qty": 5},
        ],
    )

    ws.clear.assert_not_called()
    ws.batch_update.assert_called_once_with(
        [{"range": "A3:C3", "values": [["lot_b", "005930", 15]]}],
        value_input_option="RAW",
    )
    ws.append_rows.assert_called_once_with([["lot_c", "000660", 5]], value_input_option="RAW")


def test_legacy_corrupted_kr_symbol_and_korean_locale_date_recovery() -> None:
    """#1 & #2 defensive parsing for already-corrupted sheet rows."""
    lot = Lot.from_sheet_row({"lot_id": "lot_1", "symbol": 5930, "market": "KR", "qty": 3, "avg_price": 70000})
    assert lot.symbol == "005930"
    assert _parse_date("2026. 11. 27") == date(2026, 11, 27)
    assert _parse_date("2026. 11. 27.") == date(2026, 11, 27)
    assert _parse_date("2026-11-27T09:00:00Z") == date(2026, 11, 27)


def test_order_service_blocks_non_mock_kis_on_in_memory_sheet(tmp_path: Path) -> None:
    """#3: Live KIS client must be blocked when Sheet backend is InMemorySheetBackend."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    class FakeLiveKIS:
        placed = False

        def place_order(self, **kwargs: Any) -> Dict[str, Any]:
            self.placed = True
            return {"success": True, "order_no": "0001"}

    fake_kis = FakeLiveKIS()
    svc = OrderService(ctx, sheet, fake_kis, notifier=TelegramNotifier(ctx, dry_run=True))
    sig = Signal(SignalAction.BUY, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 70_000, qty=2)
    out = svc.execute_signal(sig, user_confirmed=True)

    assert not out.executed
    assert out.decision == "BLOCKED_NO_SHEET"
    assert not fake_kis.placed


def test_pending_queue_keeps_lots_behind_fills_and_flushes_both(tmp_path: Path) -> None:
    """#6: When append_fills fails, Lots upsert is also queued and both flush cleanly on retry."""
    ctx = _make_ctx(tmp_path)
    backend = InMemorySheetBackend(ctx.sheet_id)
    sheet = UserSheetManager(ctx, backend=backend)
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    orig_append = backend.append_rows

    def fail_on_fills(tab_name: str, rows: List[List[Any]]) -> None:
        if tab_name == "Fills":
            raise RuntimeError("429 quota exceeded")
        orig_append(tab_name, rows)

    backend.append_rows = fail_on_fills  # type: ignore[method-assign]

    sig = Signal(SignalAction.BUY, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 70_000, qty=2)
    out = svc.execute_signal(sig, user_confirmed=True)
    assert out.executed
    # Neither Fills nor Lots should be written prematurely while Fills is queued
    assert len(sheet.load_fills(use_cache=False)) == 0
    assert len(sheet.load_lots(use_cache=False)) == 0

    # Restore backend and flush pending writes
    backend.append_rows = orig_append  # type: ignore[method-assign]
    flushed = sheet.flush_pending_writes()
    assert flushed == 2
    assert len(sheet.load_fills(use_cache=False)) == 1
    assert len(sheet.load_lots(use_cache=False)) == 1


def test_sell_allocation_mismatch_logs_audit_and_notifies(tmp_path: Path) -> None:
    """#7: Selling with 0 matching OPEN lots logs SELL_ALLOCATION_MISMATCH and marks UNALLOCATED."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    notif = TelegramNotifier(ctx, dry_run=True)
    svc = OrderService(ctx, sheet, kis, notifier=notif)

    sell_sig = Signal(SignalAction.SELL, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 75_000, qty=5)
    out = svc.execute_signal(sell_sig, user_confirmed=True)

    assert out.decision == "UNALLOCATED"
    audits = sheet.load_audits(use_cache=False)
    assert any(a["action"] == "SELL_ALLOCATION_MISMATCH" for a in audits)
    assert any("배분 불일치" in m for m in notif.sent_messages)


def test_append_maps_values_by_actual_worksheet_header_order(tmp_path: Path) -> None:
    """#8: _safe_append aligns values to actual worksheet header order, not hardcoded schema order."""
    ctx = _make_ctx(tmp_path)
    backend = InMemorySheetBackend(ctx.sheet_id)
    sheet = UserSheetManager(ctx, backend=backend)

    # Simulate user/migration reordering Fills columns
    reordered = list(reversed(SHEET_SCHEMAS["Fills"]))
    backend.headers["Fills"] = reordered

    fill = Fill("fill_1", "lot_1", FillSide.BUY, "2026-11-27", qty=3, price=70_000, fee=31.5, tax=0.0, order_no="00123", note="test")
    sheet.append_fills([fill])

    loaded = sheet.load_fills(use_cache=False)
    assert len(loaded) == 1
    assert loaded[0].fill_id == "fill_1"
    assert loaded[0].lot_id == "lot_1"
    assert loaded[0].qty == 3
    assert loaded[0].order_no == "00123"


def test_unmatched_inquire_ccnl_saves_pending_order_and_settles_before_reconcile(tmp_path: Path) -> None:
    """A & #9: Unfilled US LOC order is saved as SUBMITTED PendingOrder and settled before reconciliation."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    class DeferredFillMockKIS(MockKISClient):
        def __init__(self, c: UserContext) -> None:
            super().__init__(c)
            self.fill_released = False

        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            if not self.fill_released:
                return []
            return super().inquire_ccnl(order_no=order_no, market=market, lookback_days=lookback_days)

    kis = DeferredFillMockKIS(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))
    sig = Signal(
        SignalAction.BUY,
        "us_infinite_buying",
        "1.0.0",
        "TQQQ",
        Market.US,
        PriceType.LOC,
        50.0,
        qty=4,
        metadata={"round_inc": 0.5},
    )
    out = svc.execute_signal(sig, user_confirmed=True)

    assert not out.executed
    assert out.decision == "SUBMITTED"
    assert len(sheet.load_fills(use_cache=False)) == 0
    assert len(sheet.load_lots(use_cache=False)) == 0
    pending = sheet.load_pending_orders(use_cache=False)
    assert len(pending) == 1
    assert pending[0].status == PendingOrderStatus.SUBMITTED

    # Next day: KIS actually filled the LOC order and holds 4 shares of TQQQ
    kis.fill_released = True
    kis.holdings = [{"symbol": "TQQQ", "market": "US", "qty": 4, "avg_price": 50.0}]

    report = run_daily_reconciliation(ctx, sheet, kis, markets=("US",))
    assert report.is_matched
    assert len(report.created_manual_lots) == 0

    lots = sheet.load_lots(use_cache=False)
    assert len(lots) == 1
    assert lots[0].algo_id == "us_infinite_buying"
    assert lots[0].qty == 4
    assert lots[0].algo_state["current_round"] == 0.5
    assert sheet.load_pending_orders(use_cache=False)[0].status == PendingOrderStatus.FILLED


def test_partial_fill_settles_remainder_without_double_state_increment(tmp_path: Path) -> None:
    """A: Partially filled order settles delta later without incrementing algo_state twice."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    class PartialMockKIS(MockKISClient):
        def __init__(self, c: UserContext) -> None:
            super().__init__(c)
            self.stage = 1

        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            if self.stage == 1:
                return [{"order_no": order_no, "symbol": "005930", "filled_qty": 3, "unfilled_qty": 7, "avg_price": 70_000}]
            return [{"order_no": order_no, "symbol": "005930", "filled_qty": 10, "unfilled_qty": 0, "avg_price": 70_500}]

    kis = PartialMockKIS(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))
    sig = Signal(
        SignalAction.BUY,
        "kr_fujimoto_126",
        "1.0.0",
        "005930",
        Market.KR,
        PriceType.LIMIT,
        70_000,
        qty=10,
        metadata={"next_entry_stage": 1},
    )
    out = svc.execute_signal(sig, user_confirmed=True)
    assert out.executed and out.filled_qty == 3
    assert sheet.load_lots(use_cache=False)[0].qty == 3
    assert sheet.load_pending_orders(use_cache=False)[0].status == PendingOrderStatus.PARTIAL

    # Remaining 7 shares fill later
    kis.stage = 2
    settled = svc.sync_pending_orders(markets=("KR",))
    assert len(settled) == 1
    assert settled[0].filled_qty == 7

    lots = sheet.load_lots(use_cache=False)
    assert len(lots) == 1
    assert lots[0].qty == 10
    assert lots[0].algo_state["entry_stage"] == 1
    assert sheet.load_pending_orders(use_cache=False)[0].status == PendingOrderStatus.FILLED


def test_mixed_legacy_and_iso_dates_sort_chronologically() -> None:
    """B: Legacy Korean locale date ('2026. 11. 20') and ISO ('2026-11-27') must sort chronologically."""
    lot = Lot.from_sheet_row(
        {"lot_id": "lot_1", "symbol": "005930", "market": "KR", "algo_id": "kr_fujimoto_126", "buy_date": "2026. 11. 20"}
    )
    assert lot.buy_date == "2026-11-20"
    f_buy = Fill.from_sheet_row(
        {"fill_id": "f1", "lot_id": "lot_1", "side": "BUY", "date": "2026. 11. 20", "qty": 10, "price": 100}
    )
    assert f_buy.date == "2026-11-20"

    # Even if raw unnormalized Fill objects are passed directly to calculator, sorting uses parsed dates
    raw_buy = Fill("f1", "lot_1", FillSide.BUY, "2026. 11. 20", qty=10, price=100)
    raw_sell = Fill("f2", "lot_1", FillSide.SELL, "2026-11-27", qty=4, price=110)
    metrics = recalculate_lot_from_fills(lot, [raw_buy, raw_sell])
    assert metrics.remaining_qty == 6
    assert metrics.realized_pnl == 40.0


def test_pending_queue_strict_fifo_and_fill_dedup_and_reconcile_skip(tmp_path: Path) -> None:
    """C, D, E: Queue stops on first failure, deduplicates Fills by fill_id, and skips reconcile while queued."""
    ctx = _make_ctx(tmp_path)
    backend = InMemorySheetBackend(ctx.sheet_id)
    sheet = UserSheetManager(ctx, backend=backend)
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    orig_append = backend.append_rows

    def always_fail_fills(tab_name: str, rows: List[List[Any]]) -> None:
        if tab_name == "Fills":
            raise RuntimeError("transient error")
        orig_append(tab_name, rows)

    backend.append_rows = always_fail_fills  # type: ignore[method-assign]
    sig = Signal(SignalAction.BUY, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 70_000, qty=2)
    svc.execute_signal(sig, user_confirmed=True)

    # C: Flushing while Fills still fails must NOT flush Lots ahead of Fills
    assert sheet.flush_pending_writes() == 0
    assert sheet.has_pending_writes()
    assert len(sheet.load_lots(use_cache=False)) == 0

    # E: Reconciliation must skip when pending writes remain
    kis.holdings = [{"symbol": "005930", "market": "KR", "qty": 2, "avg_price": 70_000}]
    report = run_daily_reconciliation(ctx, sheet, kis, markets=("KR",))
    assert report.skipped_reason != ""
    assert len(sheet.load_lots(use_cache=False)) == 0

    # D: Simulate Fill already written on server before timeout, then flush -> must NOT duplicate fill_id
    backend.append_rows = orig_append  # type: ignore[method-assign]
    import json

    queued = json.loads(sheet._pending_queue_path.read_text(encoding="utf-8"))
    queued_fill_dict = queued[0]["payload"][0]
    sheet.append_fills([Fill.from_sheet_row(queued_fill_dict)])
    assert len(sheet.load_fills(use_cache=False)) == 1

    flushed = sheet.flush_pending_writes()
    assert flushed == 2
    assert len(sheet.load_fills(use_cache=False)) == 1  # deduplicated!
    assert len(sheet.load_lots(use_cache=False)) == 1


def test_gspread_upsert_preserves_user_custom_columns() -> None:
    """Custom user-added columns in Lots tab are never overwritten by upsert_rows_by_key."""
    ws = MagicMock()
    headers = ["lot_id", "symbol", "user_memo", "qty"]
    ws.col_values.return_value = ["lot_id", "lot_a"]
    backend = _make_mock_gspread_backend(ws, "Lots", headers)

    backend.upsert_rows_by_key("Lots", "lot_id", [{"lot_id": "lot_a", "symbol": "005930", "qty": 10}])

    # Should update A2:B2 and D2:D2, leaving C2 (user_memo) completely untouched
    ws.batch_update.assert_called_once_with(
        [
            {"range": "A2:B2", "values": [["lot_a", "005930"]]},
            {"range": "D2:D2", "values": [[10]]},
        ],
        value_input_option="RAW",
    )


def test_order_service_records_estimated_kr_fee_and_sell_tax(tmp_path: Path) -> None:
    """#10: System order fills include estimated commission and KR sell tax."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    buy_sig = Signal(SignalAction.BUY, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 100_000, qty=10)
    assert svc.execute_signal(buy_sig, user_confirmed=True).executed
    sell_sig = Signal(SignalAction.SELL, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 100_000, qty=10)
    assert svc.execute_signal(sell_sig, user_confirmed=True).executed

    fills = sheet.load_fills(use_cache=False)
    assert len(fills) == 2
    assert fills[0].fee == 150.0  # 1,000,000 * 0.00015
    assert fills[0].tax == 0.0
    assert fills[1].fee == 150.0
    # 2026: KOSPI/KOSDAQ 0.20% (unknown segment falls back to 0.20%), truncated to whole KRW
    assert fills[1].tax == 2000.0  # 1,000,000 * 0.0020


def test_find_duplicate_sheet_ids() -> None:
    """#12: Detect duplicate SHEET_ID across configured multi-user entries."""
    users = {
        "alice": {"SHEET_ID": "sheet_shared"},
        "bob": {"SHEET_ID": "sheet_shared"},
        "charlie": {"SHEET_ID": "sheet_unique"},
        "demo": {"SHEET_ID": ""},
    }
    dups = find_duplicate_sheet_ids(users)
    assert dups == {"sheet_shared": ["alice", "bob"]}


def test_sync_pending_orders_mid_loop_exception_never_duplicates_fills(tmp_path: Path) -> None:
    """Review #1: Exception on A2 after A1 settles must not duplicate A1's Fill on retry."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    po1 = PendingOrder("00001", "TQQQ", "US", "us_infinite_buying", "1.0.0", "BUY", req_qty=4, limit_price=50.0, order_date="2026-11-26")
    po2 = PendingOrder("00002", "SOXL", "US", "us_infinite_buying", "1.0.0", "BUY", req_qty=5, limit_price=30.0, order_date="2026-11-26")
    sheet.upsert_pending_orders([po1, po2])

    class FlakySecondOrderKIS(MockKISClient):
        def __init__(self, c: UserContext) -> None:
            super().__init__(c)
            self.fail_second = True

        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            if order_no == "00002" and self.fail_second:
                raise RuntimeError("500 KIS error on A2")
            return [
                {"order_no": "00001", "ord_dt": "2026-11-26", "symbol": "TQQQ", "side": "BUY", "filled_qty": 4, "unfilled_qty": 0, "avg_price": 50.0},
                {"order_no": "00002", "ord_dt": "2026-11-26", "symbol": "SOXL", "side": "BUY", "filled_qty": 5, "unfilled_qty": 0, "avg_price": 30.0},
            ]

    kis = FlakySecondOrderKIS(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    # First run: A1 succeeds and is persisted immediately; A2 fails
    svc.sync_pending_orders(markets=("US",))
    assert svc.last_sync_had_errors is True
    assert len([f for f in sheet.load_fills(use_cache=False) if f.order_no == "00001"]) == 1

    # Second run: A2 succeeds; A1 must NOT be duplicated
    kis.fail_second = False
    svc.sync_pending_orders(markets=("US",))
    assert svc.last_sync_had_errors is False
    fills = sheet.load_fills(use_cache=False)
    assert len([f for f in fills if f.order_no == "00001"]) == 1
    assert len([f for f in fills if f.order_no == "00002"]) == 1


def test_composite_order_key_prevents_daily_order_no_collision(tmp_path: Path) -> None:
    """Review #2: Same order_no on different dates must not overwrite or cross-match."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    po_old = PendingOrder("000100", "005930", "KR", "kr_fujimoto_126", "1.0.0", "BUY", req_qty=2, limit_price=70_000, order_date="2026-11-25")
    po_new = PendingOrder("000100", "000660", "KR", "kr_fujimoto_126", "1.0.0", "BUY", req_qty=3, limit_price=180_000, order_date="2026-11-27")
    sheet.upsert_pending_orders([po_old, po_new])

    loaded = sheet.load_pending_orders(use_cache=False)
    assert len(loaded) == 2
    assert {p.order_key for p in loaded} == {"2026-11-25_000100", "2026-11-27_000100"}

    class SameOrderNoKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            # Only 2026-11-27 000660 filled; 2026-11-25 005930 has NOT filled
            return [
                {"order_no": "000100", "ord_dt": "2026-11-27", "symbol": "000660", "side": "BUY", "filled_qty": 3, "unfilled_qty": 0, "avg_price": 180_000}
            ]

    svc = OrderService(ctx, sheet, SameOrderNoKIS(ctx), notifier=TelegramNotifier(ctx, dry_run=True))
    svc.sync_pending_orders(markets=("KR",))

    lots = sheet.load_lots(use_cache=False)
    assert len(lots) == 1
    assert lots[0].symbol == "000660"
    assert lots[0].qty == 3


def test_reconcile_skips_on_sync_error_and_excludes_active_pending_symbols(tmp_path: Path) -> None:
    """Review #3: Reconciliation must skip on sync errors and exclude symbols with active pending orders."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    po = PendingOrder("00099", "TQQQ", "US", "us_infinite_buying", "1.0.0", "BUY", req_qty=4, limit_price=50.0, order_date=_kst_today().strftime("%Y-%m-%d"))
    sheet.upsert_pending_orders([po])

    class ErrorCcnlKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            raise RuntimeError("KIS timeout")

    kis_err = ErrorCcnlKIS(ctx)
    kis_err.holdings = [{"symbol": "TQQQ", "market": "US", "qty": 4, "avg_price": 50.0}]
    report_err = run_daily_reconciliation(ctx, sheet, kis_err, markets=("US",))
    assert report_err.skipped_reason != ""
    assert len(sheet.load_lots(use_cache=False)) == 0

    # Even when inquire_ccnl succeeds with empty result (still SUBMITTED), TQQQ is excluded from manual lot creation
    class EmptyCcnlKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            return []

    kis_empty = EmptyCcnlKIS(ctx)
    kis_empty.holdings = [{"symbol": "TQQQ", "market": "US", "qty": 4, "avg_price": 50.0}]
    report_excl = run_daily_reconciliation(ctx, sheet, kis_empty, markets=("US",))
    assert report_excl.is_matched
    assert len(report_excl.created_manual_lots) == 0


def test_sync_queues_pending_order_update_when_fill_write_fails(tmp_path: Path) -> None:
    """Review #4: If append_fills fails during sync, PendingOrders update is also queued (stays SUBMITTED in sheet)."""
    ctx = _make_ctx(tmp_path)
    backend = InMemorySheetBackend(ctx.sheet_id)
    sheet = UserSheetManager(ctx, backend=backend)
    sheet.save_user_settings(ctx.settings)

    po = PendingOrder("00077", "TQQQ", "US", "us_infinite_buying", "1.0.0", "BUY", req_qty=4, limit_price=50.0, order_date="2026-11-26")
    sheet.upsert_pending_orders([po])

    class FilledKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            return [{"order_no": "00077", "ord_dt": "2026-11-26", "symbol": "TQQQ", "side": "BUY", "filled_qty": 4, "unfilled_qty": 0, "avg_price": 50.0}]

    orig_append = backend.append_rows

    def fail_fills(tab_name: str, rows: List[List[Any]]) -> None:
        if tab_name == "Fills":
            raise RuntimeError("429 quota")
        orig_append(tab_name, rows)

    backend.append_rows = fail_fills  # type: ignore[method-assign]
    svc = OrderService(ctx, sheet, FilledKIS(ctx), notifier=TelegramNotifier(ctx, dry_run=True))
    svc.sync_pending_orders(markets=("US",))

    # PendingOrders in sheet must still be SUBMITTED while Fill is in local queue
    assert sheet.load_pending_orders(use_cache=False)[0].status == PendingOrderStatus.SUBMITTED
    assert sheet.has_pending_writes()

    # Once backend recovers and flushes, Fills + Lots + PendingOrders(FILLED) all apply in order
    backend.append_rows = orig_append  # type: ignore[method-assign]
    assert sheet.flush_pending_writes() == 3
    assert len(sheet.load_fills(use_cache=False)) == 1
    assert len(sheet.load_lots(use_cache=False)) == 1
    assert sheet.load_pending_orders(use_cache=False)[0].status == PendingOrderStatus.FILLED


def test_corrupted_pending_queue_is_fail_closed_and_schema_version_bumped(tmp_path: Path) -> None:
    """Review #6 & #7: Corrupted pending_writes.json returns True (fail-closed) and SCHEMA_VERSION is 1.2.0."""
    assert SCHEMA_VERSION == "1.2.0"
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet._pending_queue_path.write_text("{corrupted json", encoding="utf-8")
    assert sheet.has_pending_writes() is True


def test_legacy_pending_orders_without_order_key_backfilled_and_settled(tmp_path: Path) -> None:
    """Backfill legacy PendingOrders rows missing order_key so they never remain stuck in SUBMITTED."""
    ctx = _make_ctx(tmp_path)
    backend = InMemorySheetBackend(ctx.sheet_id)
    # Simulate sheet created before order_key column existed
    legacy_headers = [c for c in SHEET_SCHEMAS["PendingOrders"] if c != "order_key"]
    backend.headers["PendingOrders"] = legacy_headers
    backend.tables["PendingOrders"] = [
        {
            "order_no": "A1",
            "symbol": "TQQQ",
            "market": "US",
            "algo_id": "us_infinite_buying",
            "algo_version": "1.0.0",
            "side": "BUY",
            "req_qty": 4,
            "recorded_filled_qty": 0,
            "limit_price": 50.0,
            "lot_id": "",
            "status": "SUBMITTED",
            "order_date": "2026-11-27",
            "created_at": "2026-11-27T00:00:00Z",
            "updated_at": "2026-11-27T00:00:00Z",
            "metadata_json": "{}",
            "conditions_json": "[]",
            "reason_text": "legacy",
        }
    ]

    sheet = UserSheetManager(ctx, backend=backend)
    sheet.save_user_settings(ctx.settings)

    # ensure_schema must have backfilled order_key on the existing row
    raw_rows = backend.read_records("PendingOrders")
    assert len(raw_rows) == 1
    assert raw_rows[0]["order_key"] == "2026-11-27_A1"

    class FilledLegacyKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            return [{"order_no": "A1", "ord_dt": "2026-11-27", "symbol": "TQQQ", "side": "BUY", "filled_qty": 4, "unfilled_qty": 0, "avg_price": 50.0}]

    svc = OrderService(ctx, sheet, FilledLegacyKIS(ctx), notifier=TelegramNotifier(ctx, dry_run=True))
    svc.sync_pending_orders(markets=("US",))

    final_rows = backend.read_records("PendingOrders")
    assert len(final_rows) == 1
    assert final_rows[0]["order_key"] == "2026-11-27_A1"
    assert final_rows[0]["status"] == "FILLED"


def test_day_order_expires_after_session_close_even_if_kis_reports_unfilled_qty(tmp_path: Path) -> None:
    """US (order_date + 1 < today) and KR (order_date < today) day orders expire even if unfilled_qty > 0."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    today = _kst_today()
    us_old_date = (today - timedelta(days=2)).strftime("%Y-%m-%d")
    kr_old_date = (today - timedelta(days=1)).strftime("%Y-%m-%d")
    po_us = PendingOrder("U1", "TQQQ", "US", "us_infinite_buying", "1.0.0", "BUY", req_qty=4, limit_price=50.0, order_date=us_old_date)
    po_kr = PendingOrder("K1", "005930", "KR", "kr_fujimoto_126", "1.0.0", "BUY", req_qty=10, recorded_filled_qty=3, limit_price=70_000, order_date=kr_old_date)
    sheet.upsert_pending_orders([po_us, po_kr])

    class ResidualUnfilledKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            if market == "US":
                return [{"order_no": "U1", "ord_dt": us_old_date, "symbol": "TQQQ", "side": "BUY", "filled_qty": 0, "unfilled_qty": 4, "avg_price": 0.0}]
            return [{"order_no": "K1", "ord_dt": kr_old_date, "symbol": "005930", "side": "BUY", "filled_qty": 3, "unfilled_qty": 7, "avg_price": 70_000}]

    svc = OrderService(ctx, sheet, ResidualUnfilledKIS(ctx), notifier=TelegramNotifier(ctx, dry_run=True))
    svc.sync_pending_orders(markets=("US", "KR"))

    by_no = {p.order_no: p for p in sheet.load_pending_orders(use_cache=False)}
    assert by_no["U1"].status == PendingOrderStatus.EXPIRED
    assert by_no["K1"].status == PendingOrderStatus.FILLED


def test_us_unfilled_sell_expires_immediately_after_1630_et(tmp_path: Path, monkeypatch) -> None:
    """US unfilled day orders stay SUBMITTED during regular session and expire after 16:30 ET same US date."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    po_us = PendingOrder("U_SELL", "TQQQ", "US", "us_infinite_buying", "4.0.0", "SELL", req_qty=3, limit_price=49.98, order_date="2026-12-04")
    sheet.upsert_pending_orders([po_us])

    class UnfilledUSKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            return [{"order_no": "U_SELL", "ord_dt": "2026-12-04", "symbol": "TQQQ", "side": "SELL", "filled_qty": 0, "unfilled_qty": 3, "avg_price": 0.0}]

    svc = OrderService(ctx, sheet, UnfilledUSKIS(ctx), notifier=TelegramNotifier(ctx, dry_run=True))

    # 1. During regular session (14:00 ET) -> remains SUBMITTED
    et = ZoneInfo("America/New_York")
    kst = ZoneInfo("Asia/Seoul")
    monkeypatch.setattr(
        "core.execution.order_service.market_now",
        lambda m: datetime(2026, 12, 4, 14, 0, tzinfo=et) if m.upper() == "US" else datetime(2026, 12, 5, 4, 0, tzinfo=kst),
    )
    svc.sync_pending_orders(markets=("US",))
    assert sheet.load_pending_orders(use_cache=False)[0].status == PendingOrderStatus.SUBMITTED

    # 2. After US close + LOC buffer (18:05 ET = 08:05 KST next morning) -> transitions to EXPIRED
    monkeypatch.setattr(
        "core.execution.order_service.market_now",
        lambda m: datetime(2026, 12, 4, 18, 5, tzinfo=et) if m.upper() == "US" else datetime(2026, 12, 5, 8, 5, tzinfo=kst),
    )
    svc.sync_pending_orders(markets=("US",))
    assert sheet.load_pending_orders(use_cache=False)[0].status == PendingOrderStatus.EXPIRED


def test_us_inquire_ccnl_leaves_odno_blank_and_uses_kst_end_date(tmp_path: Path, monkeypatch) -> None:
    """US TTTS3035R must leave ODNO blank (Python matches order_no) and query ORD_END_DT in KST."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from core.kis.client import KISClient

    ctx = UserContext(
        "u_us_ccnl",
        UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=False),
        "sheet_us_ccnl",
        base_data_dir=tmp_path / "data",
    )
    client = KISClient(ctx, calls_per_second=1000.0)
    monkeypatch.setattr(client, "get_access_token", lambda: "tok")

    # Simulate 2026-12-08 07:05 KST (2026-12-07 22:05 UTC)
    kst = ZoneInfo("Asia/Seoul")
    monkeypatch.setattr("core.kis.client.market_now", lambda m: datetime(2026, 12, 8, 7, 5, tzinfo=kst))

    captured: list[dict[str, Any]] = []

    class DummyResp:
        headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"rt_cd": "0", "output": []}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured.append({"url": url, "tr_id": headers.get("tr_id"), "params": dict(params or {})})
        return DummyResp()

    monkeypatch.setattr(client._session, "get", fake_get)
    client.inquire_ccnl(order_no="0030123456", market="US", lookback_days=5)

    assert len(captured) == 1
    assert captured[0]["tr_id"] == "TTTS3035R"
    assert captured[0]["params"]["ODNO"] == ""
    assert captured[0]["params"]["ORD_END_DT"] == "20261208"
    assert captured[0]["params"]["ORD_STRT_DT"] == "20261203"


def test_us_order_placed_after_kst_midnight_expires_at_0705_kst(tmp_path: Path, monkeypatch) -> None:
    """US order placed at 00:10 KST (order_date=next KST day, created_at=US session UTC) expires at 07:05 KST."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)

    # Placed 2026-12-08 00:10 KST = 2026-12-07 15:10 UTC = 2026-12-07 10:10 EST
    po = PendingOrder(
        "U_MIDNIGHT", "TQQQ", "US", "us_infinite_buying", "4.0.0", "SELL",
        req_qty=3, limit_price=55.0, order_date="2026-12-08",
        created_at="2026-12-07T15:10:00Z",
    )
    sheet.upsert_pending_orders([po])

    class UnfilledKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            return [{"order_no": "U_MIDNIGHT", "ord_dt": "2026-12-08", "symbol": "TQQQ", "side": "SELL", "filled_qty": 0, "unfilled_qty": 3, "avg_price": 0.0}]

    svc = OrderService(ctx, sheet, UnfilledKIS(ctx), notifier=TelegramNotifier(ctx, dry_run=True))

    et = ZoneInfo("America/New_York")
    kst = ZoneInfo("Asia/Seoul")
    # 2026-12-08 07:05 KST = 2026-12-07 17:05 EST (after 16:30 ET)
    def fake_market_now(m: str, dt=None):
        if dt is not None:
            return dt.astimezone(et if m.upper() == "US" else kst)
        return datetime(2026, 12, 7, 17, 5, tzinfo=et) if m.upper() == "US" else datetime(2026, 12, 8, 7, 5, tzinfo=kst)

    monkeypatch.setattr("core.execution.order_service.market_now", fake_market_now)
    svc.sync_pending_orders(markets=("US",))
    assert sheet.load_pending_orders(use_cache=False)[0].status == PendingOrderStatus.EXPIRED


def test_duplicate_sell_settlement_returns_early_without_extra_notifications(tmp_path: Path) -> None:
    """Re-applying an already-recorded SELL fill must not emit duplicate Signals/Audits/Telegram alerts."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    notif = TelegramNotifier(ctx, dry_run=True)
    svc = OrderService(ctx, sheet, kis, notifier=notif)

    buy_sig = Signal(SignalAction.BUY, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 70_000, qty=5)
    assert svc.execute_signal(buy_sig, user_confirmed=True).executed

    sell_sig = Signal(SignalAction.SELL, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 75_000, qty=2)
    out1 = svc._apply_confirmed_fill(sell_sig, "S001", 2, 75_000, None, True, "2026-11-27", True, None, 2)
    assert out1.executed
    msg_count = len(notif.sent_messages)
    sig_count = len(sheet.load_signals(use_cache=False))

    # Re-applying exact same SELL order_no + cumulative qty must return early
    out2 = svc._apply_confirmed_fill(sell_sig, "S001", 2, 75_000, None, True, "2026-11-27", True, None, 2)
    assert out2.executed
    assert len(notif.sent_messages) == msg_count
    assert len(sheet.load_signals(use_cache=False)) == sig_count


def test_load_fills_deduplicates_and_append_fills_reuses_known_ids(tmp_path: Path) -> None:
    """load_fills deduplicates duplicate fill_ids; append_fills skips extra sheet read when known_fill_ids passed."""
    ctx = _make_ctx(tmp_path)
    backend = InMemorySheetBackend(ctx.sheet_id)
    sheet = UserSheetManager(ctx, backend=backend)

    # Inject duplicate raw rows simulating concurrent append race
    row_dict = Fill("fill_dup", "lot_1", FillSide.BUY, "2026-11-27", 5, 100.0).to_sheet_row()
    headers = backend.get_headers("Fills")
    row_vals = [row_dict.get(c, "") for c in headers]
    backend.append_rows("Fills", [row_vals, row_vals])

    loaded = sheet.load_fills(use_cache=False)
    assert len(loaded) == 1
    assert loaded[0].fill_id == "fill_dup"

    # Passing known_fill_ids avoids calling read_records("Fills")
    read_spy = MagicMock(side_effect=backend.read_records)
    backend.read_records = read_spy  # type: ignore[method-assign]
    sheet.append_fills([Fill("fill_new", "lot_1", FillSide.BUY, "2026-11-27", 2, 105.0)], known_fill_ids={"fill_dup"})
    read_spy.assert_not_called()


def test_sell_resettlement_does_not_double_sell_second_lot(tmp_path: Path) -> None:
    """Re-running SELL settlement after Lot A closes must NOT allocate a second sell to Lot B."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    # Create two separate 5-share OPEN lots of 005930 (e.g. two algorithms)
    b1 = Signal(SignalAction.BUY, "kr_monthly_trend", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 70_000, qty=5)
    b2 = Signal(SignalAction.BUY, "kr_cup_and_handle", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 71_000, qty=5)
    assert svc.execute_signal(b1, user_confirmed=True).executed
    assert svc.execute_signal(b2, user_confirmed=True).executed

    today_str = _kst_today().strftime("%Y-%m-%d")
    sell_sig = Signal(SignalAction.SELL, "kr_monthly_trend", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 75_000, qty=5)
    out1 = svc._apply_confirmed_fill(sell_sig, "S1", 5, 75_000, None, True, today_str, True, None, 5)
    assert out1.executed

    # Simulate PendingOrders status lost -> re-apply same SELL order S1
    out2 = svc._apply_confirmed_fill(sell_sig, "S1", 5, 75_000, None, True, today_str, True, None, 5)
    assert out2.executed
    assert out2.decision == "EXECUTED"

    sell_fills = [f for f in sheet.load_fills(use_cache=False) if f.side == FillSide.SELL]
    assert len(sell_fills) == 1
    open_qty = sum(l.qty for l in sheet.load_lots(use_cache=False) if l.status == LotStatus.OPEN)
    assert open_qty == 5  # Second lot remains untouched!


def test_backfill_and_load_merge_duplicate_pending_order_keys(tmp_path: Path) -> None:
    """Duplicate blank-key SUBMITTED + keyed FILLED rows merge into single FILLED row."""
    ctx = _make_ctx(tmp_path)
    backend = InMemorySheetBackend(ctx.sheet_id)
    backend.headers["PendingOrders"] = list(SHEET_SCHEMAS["PendingOrders"])
    backend.tables["PendingOrders"] = [
        {"order_key": "", "order_no": "A1", "symbol": "TQQQ", "market": "US", "algo_id": "us_infinite_buying", "algo_version": "1.0.0", "side": "BUY", "req_qty": 4, "recorded_filled_qty": 0, "limit_price": 50.0, "lot_id": "", "status": "SUBMITTED", "order_date": "2026-11-20", "created_at": "2026-11-20T00:00:00Z", "updated_at": "2026-11-20T00:00:00Z", "metadata_json": "{}", "conditions_json": "[]", "reason_text": ""},
        {"order_key": "2026-11-20_A1", "order_no": "A1", "symbol": "TQQQ", "market": "US", "algo_id": "us_infinite_buying", "algo_version": "1.0.0", "side": "BUY", "req_qty": 4, "recorded_filled_qty": 4, "limit_price": 50.0, "lot_id": "lot_1", "status": "FILLED", "order_date": "2026-11-20", "created_at": "2026-11-20T00:00:00Z", "updated_at": "2026-11-21T00:00:00Z", "metadata_json": "{}", "conditions_json": "[]", "reason_text": ""},
    ]

    sheet = UserSheetManager(ctx, backend=backend)
    raw = backend.read_records("PendingOrders")
    assert len(raw) == 1
    assert raw[0]["order_key"] == "2026-11-20_A1"
    assert raw[0]["status"] == "FILLED"

    loaded = sheet.load_pending_orders(use_cache=False)
    assert len(loaded) == 1
    assert loaded[0].status == PendingOrderStatus.FILLED


def test_unmatched_order_waits_5_days_before_expiring_and_backfill_error_does_not_crash_init(tmp_path: Path) -> None:
    """Unmatched inquire_ccnl order stays SUBMITTED until 5-day window; backfill error doesn't crash init."""
    ctx = _make_ctx(tmp_path)
    backend = InMemorySheetBackend(ctx.sheet_id)
    orig_read = backend.read_records

    def fail_pending_read_once(tab_name: str) -> List[Dict[str, Any]]:
        if tab_name == "PendingOrders":
            backend.read_records = orig_read  # type: ignore[method-assign]
            raise RuntimeError("429 quota during init backfill")
        return orig_read(tab_name)

    backend.read_records = fail_pending_read_once  # type: ignore[method-assign]
    # Must NOT raise during UserSheetManager initialization
    sheet = UserSheetManager(ctx, backend=backend)
    sheet.save_user_settings(ctx.settings)

    # Order from 2 days ago not returned by inquire_ccnl -> must NOT expire prematurely (waits 5 days)
    two_days_ago = (_kst_today() - timedelta(days=2)).strftime("%Y-%m-%d")
    po = PendingOrder("M1", "TQQQ", "US", "us_infinite_buying", "1.0.0", "BUY", req_qty=4, limit_price=50.0, order_date=two_days_ago)
    sheet.upsert_pending_orders([po])

    class EmptyKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", lookback_days: int = 5) -> List[Dict[str, Any]]:
            return []

    svc = OrderService(ctx, sheet, EmptyKIS(ctx), notifier=TelegramNotifier(ctx, dry_run=True))
    svc.sync_pending_orders(markets=("US",))
    assert sheet.load_pending_orders(use_cache=False)[0].status == PendingOrderStatus.SUBMITTED


def _fujimoto_svc(tmp_path: Path, kis: Any = None):
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    svc = OrderService(ctx, sheet, kis or MockKISClient(ctx), notifier=TelegramNotifier(ctx, dry_run=True))
    return svc, sheet


def _fuj_buy(stage: int, qty: int, lot_id: str | None = None) -> Signal:
    return Signal(SignalAction.BUY, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 50_000,
                  qty=qty, lot_id=lot_id, metadata={"next_entry_stage": stage})


def test_fujimoto_stale_stage_buy_is_rejected_and_stage_never_regresses(tmp_path: Path) -> None:
    svc, sheet = _fujimoto_svc(tmp_path)
    assert svc.execute_signal(_fuj_buy(1, 4), user_confirmed=True).executed
    lot = sheet.load_lots(use_cache=False)[0]
    assert svc.execute_signal(_fuj_buy(2, 8, lot.lot_id), user_confirmed=True).executed

    # Re-clicking the old Stage 1 card (or Stage 2 again) must not place an order
    for stale in (_fuj_buy(1, 4), _fuj_buy(2, 8, lot.lot_id)):
        out = svc.execute_signal(stale, user_confirmed=True)
        assert out.decision == "REJECTED_STALE"
    lot = sheet.load_lots(use_cache=False)[0]
    assert lot.qty == 12
    assert lot.algo_state["entry_stage"] == 2

    # entry_stage merge is monotonic even when a lower stage is applied
    assert OrderService._next_algo_state({"entry_stage": 2}, _fuj_buy(1, 1))["entry_stage"] == 2


def test_fujimoto_buy_rejected_after_exit_started_and_stale_exit_rejected(tmp_path: Path) -> None:
    svc, sheet = _fujimoto_svc(tmp_path)
    assert svc.execute_signal(_fuj_buy(1, 9), user_confirmed=True).executed
    lot = sheet.load_lots(use_cache=False)[0]

    sell = Signal(SignalAction.SELL, "kr_fujimoto_126", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 50_000,
                  qty=3, lot_id=lot.lot_id, metadata={"next_exit_stage": 2})
    assert svc.execute_signal(sell, user_confirmed=True).executed
    lot = sheet.load_lots(use_cache=False)[0]
    assert lot.qty == 6 and lot.algo_state["exit_stage"] == 2

    # Same/lower exit stage again -> rejected (no double sell)
    assert svc.execute_signal(sell, user_confirmed=True).decision == "REJECTED_STALE"
    # Add-on buy after exits started -> rejected (option A)
    assert svc.execute_signal(_fuj_buy(2, 2, lot.lot_id), user_confirmed=True).decision == "REJECTED_STALE"
    assert sheet.load_lots(use_cache=False)[0].qty == 6


def test_fujimoto_buy_rejected_while_same_order_pending(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)

    class DeferredKIS(MockKISClient):
        def inquire_ccnl(self, order_no: str = "", market: str = "KR", **kwargs: Any) -> List[Dict[str, Any]]:
            return []

    kis = DeferredKIS(ctx)
    svc, sheet = _fujimoto_svc(tmp_path, kis=kis)
    first = svc.execute_signal(_fuj_buy(1, 4), user_confirmed=True)
    assert first.decision == "SUBMITTED"

    dup = svc.execute_signal(_fuj_buy(1, 4), user_confirmed=True)
    assert dup.decision == "REJECTED_STALE"
    assert "미체결" in dup.message


def test_mock_kis_kr_order_matches_ccnl_when_utc_date_lags_kst(tmp_path: Path, monkeypatch) -> None:
    """Regression: on UTC runners between 15:00-23:59 UTC (00:00-08:59 KST), MockKISClient ord_dt must use KST."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import core.execution.order_service as order_service_mod
    import core.kis.client as kis_client_mod

    # Simulate 2026-12-09 23:45 UTC == 2026-12-10 08:45 KST (where local UTC date != KST date)
    utc_now = datetime(2026, 12, 9, 23, 45, tzinfo=ZoneInfo("UTC"))
    kst_now = utc_now.astimezone(ZoneInfo("Asia/Seoul"))
    us_now = utc_now.astimezone(ZoneInfo("America/New_York"))

    def fake_market_now(market: str, dt: Any = None) -> datetime:
        if dt is not None:
            tz = ZoneInfo("America/New_York") if market.upper() == "US" else ZoneInfo("Asia/Seoul")
            return dt.astimezone(tz)
        return us_now if market.upper() == "US" else kst_now

    class FakeUTCDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return utc_now.astimezone(tz) if tz is not None else utc_now.replace(tzinfo=None)

    monkeypatch.setattr(order_service_mod, "market_now", fake_market_now)
    monkeypatch.setattr(kis_client_mod, "market_now", fake_market_now)
    monkeypatch.setattr(kis_client_mod, "datetime", FakeUTCDateTime)

    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    sig = Signal(SignalAction.BUY, "kr_monthly_trend", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 70_000, qty=5)
    outcome = svc.execute_signal(sig, user_confirmed=True)
    assert outcome.executed
    assert outcome.decision == "EXECUTED"
    assert kis.confirmed_fills[outcome.order_no]["ord_dt"] == "2026-12-10"


def test_order_dates_use_kst_for_both_markets_regardless_of_host_tz(monkeypatch) -> None:
    """US order_date, fill_id fallback and unconfirmed-session expiry follow the KIS (KST) date, never the host clock."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import core.execution.order_service as order_service_mod

    # 2026-12-09 23:45 UTC == 2026-12-10 08:45 KST == 2026-12-09 18:45 EST
    utc_now = datetime(2026, 12, 9, 23, 45, tzinfo=ZoneInfo("UTC"))

    def fake_market_now(market: str, dt: Any = None) -> datetime:
        tz = ZoneInfo("America/New_York") if market.upper() == "US" else ZoneInfo("Asia/Seoul")
        return (dt or utc_now).astimezone(tz)

    class FakeUTCDate(date):
        @classmethod
        def today(cls):
            return utc_now.date()

    monkeypatch.setattr(order_service_mod, "market_now", fake_market_now)
    monkeypatch.setattr(order_service_mod, "date", FakeUTCDate)

    assert order_service_mod._market_today_str(Market.KR) == "2026-12-10"
    assert order_service_mod._market_today_str(Market.US) == "2026-12-10"
    assert order_service_mod._build_fill_id("", "0001", 3) == "fill_20261210_0001_3"

    today_kst = date(2026, 12, 10)
    po_recent = PendingOrder("U1", "TQQQ", "US", "us_infinite_buying", "1.0.0", "BUY", req_qty=1, limit_price=50.0, order_date="2026-12-09")
    po_old = PendingOrder("U2", "TQQQ", "US", "us_infinite_buying", "1.0.0", "BUY", req_qty=1, limit_price=50.0, order_date="2026-12-08")
    assert not OrderService._is_session_closed(po_recent, today_kst)
    assert OrderService._is_session_closed(po_old, today_kst)


def test_us_period_transactions_default_window_uses_kst(tmp_path: Path, monkeypatch) -> None:
    """CTOS4001R default ERLM window follows the KST business date like inquire_ccnl, not the host clock."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from core.kis.client import KISClient

    ctx = UserContext(
        "u_us_period",
        UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=False),
        "sheet_us_period",
        base_data_dir=tmp_path / "data",
    )
    client = KISClient(ctx, calls_per_second=1000.0)
    monkeypatch.setattr(client, "get_access_token", lambda: "tok")
    # 2026-12-10 08:45 KST (UTC date is still 2026-12-09)
    monkeypatch.setattr(
        "core.kis.client.market_now",
        lambda m, dt=None: datetime(2026, 12, 10, 8, 45, tzinfo=ZoneInfo("Asia/Seoul")),
    )

    captured: list[dict[str, Any]] = []

    class DummyResp:
        headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"rt_cd": "0", "output1": [], "output": []}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured.append(dict(params or {}))
        return DummyResp()

    monkeypatch.setattr(client._session, "get", fake_get)
    client.inquire_us_period_transactions()

    assert captured
    assert captured[0]["ERLM_END_DT"] == "20261210"
    assert captured[0]["ERLM_STRT_DT"] == "20260911"


def test_sync_pending_orders_skips_noop_write_and_writes_on_fill_or_status_change(tmp_path: Path) -> None:
    """No-op polling ticks must not rewrite PendingOrders; new fills or status transitions must persist."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    today_kst = market_now("KR").strftime("%Y-%m-%d")
    po = PendingOrder(
        order_no="ORD_NOOP_1",
        symbol="005930",
        market="KR",
        algo_id="kr_fujimoto_126",
        algo_version="1.0.0",
        side="BUY",
        req_qty=5,
        recorded_filled_qty=0,
        limit_price=70_000.0,
        status=PendingOrderStatus.SUBMITTED,
        order_date=today_kst,
    )
    sheet.upsert_pending_orders([po])

    kis.confirmed_fills["ORD_NOOP_1"] = {
        "order_no": "ORD_NOOP_1",
        "ord_dt": today_kst,
        "symbol": "005930",
        "side": "BUY",
        "ord_qty": 5,
        "filled_qty": 0,
        "unfilled_qty": 5,
        "avg_price": 70_000.0,
    }

    orig_upsert = sheet.upsert_pending_orders
    upsert_calls: list[list[PendingOrder]] = []

    def counting_upsert(orders: list[PendingOrder], queue_only: bool = False) -> bool:
        upsert_calls.append(list(orders))
        return orig_upsert(orders, queue_only=queue_only)

    sheet.upsert_pending_orders = counting_upsert  # type: ignore[method-assign]

    # 1. Still unfilled -> no-op, must skip Sheets write
    assert svc.sync_pending_orders(markets=("KR",)) == []
    assert len(upsert_calls) == 0

    # 2. Partial fill (2/5) -> writes PARTIAL
    kis.confirmed_fills["ORD_NOOP_1"]["filled_qty"] = 2
    kis.confirmed_fills["ORD_NOOP_1"]["unfilled_qty"] = 3
    outcomes = svc.sync_pending_orders(markets=("KR",))
    assert len(outcomes) == 1
    assert len(upsert_calls) == 1
    assert upsert_calls[-1][0].status == PendingOrderStatus.PARTIAL
    assert upsert_calls[-1][0].recorded_filled_qty == 2

    # 3. Repeated poll with same partial fill -> no-op, must skip Sheets write
    assert svc.sync_pending_orders(markets=("KR",)) == []
    assert len(upsert_calls) == 1

    # 4. Remainder cancelled (unfilled_qty == 0, no new fill) -> status transitions PARTIAL -> FILLED, must write
    kis.confirmed_fills["ORD_NOOP_1"]["unfilled_qty"] = 0
    assert svc.sync_pending_orders(markets=("KR",)) == []
    assert len(upsert_calls) == 2
    assert upsert_calls[-1][0].status == PendingOrderStatus.FILLED


def test_sync_pending_orders_marks_intraday_full_cancel_as_expired(tmp_path: Path) -> None:
    """When a user cancels an unfilled order in the brokerage app intraday (filled=0, unfilled=0),
    sync_pending_orders transitions it immediately to EXPIRED instead of keeping it SUBMITTED."""
    ctx = _make_ctx(tmp_path)
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))
    today_kst = market_now("KR").strftime("%Y-%m-%d")

    po = PendingOrder(
        order_no="ORD_CANCEL_1",
        symbol="005930",
        market="KR",
        algo_id="kr_smc",
        algo_version="1.0.0",
        side="BUY",
        req_qty=3,
        recorded_filled_qty=0,
        limit_price=70_000.0,
        status=PendingOrderStatus.SUBMITTED,
        order_date=today_kst,
    )
    sheet.upsert_pending_orders([po])

    kis.confirmed_fills["ORD_CANCEL_1"] = {
        "order_no": "ORD_CANCEL_1",
        "ord_dt": today_kst,
        "symbol": "005930",
        "side": "BUY",
        "ord_qty": 3,
        "filled_qty": 0,
        "unfilled_qty": 0,
        "avg_price": 0.0,
    }

    assert svc.sync_pending_orders(markets=("KR",)) == []
    refreshed = sheet.load_pending_orders(use_cache=False)[0]
    assert refreshed.status == PendingOrderStatus.EXPIRED
    assert refreshed.metadata.get("cancel_detected") is True

