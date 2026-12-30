"""
OrderService: bridges Signals, RiskManager, KIS Client, and Personal Sheet Ledger
(R5.1, R5.2, R5.3, R5.4, R5.5, R5.6, R6).
"""
from __future__ import annotations

import dataclasses
import inspect
import logging
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, Dict, List, Optional, Sequence

from core.algorithms.base import (
    KR_AFTER_HOURS_PRICE_TYPES,
    US_DAYTIME_PRICE_TYPES,
    Market,
    PriceType,
    Signal,
    SignalAction,
    validate_price_type_for_phase,
)
from core.context import ExecutionMode, UserContext
from core.execution.fees import SegmentResolver, estimate_fee_and_tax
from core.kis.client import KISOrderNotSentError, MockKISClient
from core.ledger.calculator import allocate_sell_across_lots, apply_fills_to_lot
from core.market_calendar import is_us_market_holiday, kr_after_hours_phase, market_now, us_daytime_phase
from core.ledger.models import (
    AuditRecord,
    Fill,
    FillSide,
    Lot,
    LotStatus,
    PendingOrder,
    PendingOrderStatus,
    SignalRecord,
    generate_id,
    normalize_date_str,
    parse_date_str,
    utc_now_iso,
)
from core.notifier.telegram import TelegramNotifier
from core.risk.risk_manager import RiskManager
from core.sheets.user_sheet_manager import UserSheetManager

logger = logging.getLogger(__name__)


def _is_server_5xx_error(exc: Exception) -> bool:
    """True when an exception represents an HTTP 5xx broker error (e.g. KIS settlement window)."""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status is not None:
        try:
            return 500 <= int(status) < 600
        except (TypeError, ValueError):
            pass
    msg = str(exc)
    return any(
        code in msg
        for code in ("500 Server Error", "502 Server Error", "503 Server Error", "504 Server Error")
    )

PENDING_ORDER_EXPIRE_DAYS = 5
# Placeholder order_no prefix for submissions whose broker outcome is unknown (timeout / 5xx / reset)
UNCONFIRMED_PREFIX = "UNCONFIRMED_"
_ACTIVE_PENDING = {PendingOrderStatus.SUBMITTED, PendingOrderStatus.PARTIAL}
_NON_BROKER_ORDER_PREFIXES = ("MANUAL_", "SPLIT_", "MERGE_", "DEDUP_", UNCONFIRMED_PREFIX)


def _order_no_matches(row_order_no: Any, target_order_no: str) -> bool:
    a = str(row_order_no or "").strip()
    b = str(target_order_no or "").strip()
    if not a or not b:
        return False
    return a == b or (a.lstrip("0") == b.lstrip("0") and a.lstrip("0") != "")


def _norm_symbol(sym: Any, market: str) -> str:
    s = str(sym or "").strip().upper()
    if market.upper() == "KR" and s.isdigit() and len(s) < 6:
        return s.zfill(6)
    return s


def _ccnl_row_matches(
    row: Dict[str, Any],
    order_no: str,
    symbol: str,
    market: str,
    side: str,
    order_date: str,
) -> bool:
    """Match execution row by composite (order_no, symbol, side, ord_dt) to guard against daily ODNO resets."""
    if not _order_no_matches(row.get("order_no"), order_no):
        return False
    row_sym = str(row.get("symbol", "")).strip()
    if row_sym and _norm_symbol(row_sym, market) != _norm_symbol(symbol, market):
        return False
    row_side = str(row.get("side", "")).strip().upper()
    if row_side and row_side != side.strip().upper():
        return False
    row_dt = parse_date_str(str(row.get("ord_dt", "")))
    ord_dt = parse_date_str(order_date)
    if row_dt is not None and ord_dt is not None:
        max_delta = 1 if market.upper() == "US" else 0
        if abs((row_dt - ord_dt).days) > max_delta:
            return False
    return True


def _build_fill_id(order_date: str, order_no: str, cumulative_filled_qty: int, lot_suffix: str = "") -> str:
    """Deterministic fill_id for broker-confirmed fills so retries and concurrent syncs are idempotent."""
    clean_no = str(order_no or "").strip()
    if not clean_no:
        return generate_id("fill")
    # Fall back to the KIS business date (KST), not host-local, so the id is identical on any runner timezone.
    clean_dt = (order_date or market_now("KR").date().strftime("%Y-%m-%d")).replace("-", "")
    base = f"fill_{clean_dt}_{clean_no}_{int(cumulative_filled_qty)}"
    return f"{base}_{lot_suffix}" if lot_suffix else base


def _estimate_fee_and_tax(
    market: str,
    side: FillSide,
    qty: int,
    price: float,
    matched_row: Optional[Dict[str, Any]] = None,
    *,
    symbol: str = "",
    trade_date: str = "",
    segment_resolver: Optional[SegmentResolver] = None,
) -> tuple[float, float]:
    """Broker-reported fee/tax first; otherwise 2026 market-segment estimates (see core.execution.fees)."""
    broker_fee = broker_tax = None
    if matched_row is not None and (matched_row.get("fee") is not None or matched_row.get("tax") is not None):
        broker_fee, broker_tax = matched_row.get("fee"), matched_row.get("tax")
    return estimate_fee_and_tax(
        market,
        side == FillSide.SELL,
        qty,
        price,
        symbol=symbol,
        trade_date=parse_date_str(trade_date) if trade_date else None,
        segment_resolver=segment_resolver,
        broker_fee=broker_fee,
        broker_tax=broker_tax,
    )


def _market_today_str(market: Market) -> str:
    """KIS business date (KST) for both markets, independent of the host timezone.

    KIS stamps overseas orders with the Korean date too, so US order_date stays KST-based
    (the US Eastern session date is derived separately from created_at in _us_order_session_date).
    """
    return market_now("KR").date().strftime("%Y-%m-%d")


def _next_us_trading_day(d: date) -> date:
    """Return `d` if it is a US trading day, else the next non-holiday weekday."""
    cand = d
    while is_us_market_holiday(cand):
        cand += timedelta(days=1)
    return cand


def _is_us_daytime_pending_order(po: PendingOrder) -> bool:
    """True when a US PendingOrder was submitted as a US daytime-trading order."""
    if po.market.upper() != "US":
        return False
    ptype = str((po.metadata or {}).get("price_type", "") or "").strip()
    if ptype:
        return ptype == PriceType.US_DAYTIME_LIMIT.value
    # Fallback for legacy rows persisted before metadata["price_type"] was recorded
    if po.algo_id == "us_infinite_buying":
        return False
    raw_ts = str(po.created_at or "").strip()
    if raw_ts:
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            return us_daytime_phase(dt) == "DAYTIME"
        except ValueError:
            pass
    return False


def _us_order_session_date(po: PendingOrder) -> Optional[date]:
    """Determine the US Eastern trading session date of a PendingOrder (prefer UTC created_at).
    Orders created at/after 20:00 ET (or on a weekend/NYSE holiday) map to the next US trading day."""
    raw_ts = str(po.created_at or "").strip()
    if raw_ts:
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            et = market_now("US", dt)
            base_day = (et.date() + timedelta(days=1)) if et.time() >= time(20, 0) else et.date()
            return _next_us_trading_day(base_day)
        except ValueError:
            pass
    return parse_date_str(po.order_date)


def _is_us_pending_session_closed(po: PendingOrder, us_now: Optional[datetime] = None) -> bool:
    """True when a US PendingOrder's trading session has ended (04:00 ET for daytime, 16:30 ET for regular)."""
    now_et = us_now if us_now is not None else market_now("US")
    us_order_dt = _us_order_session_date(po)
    if us_order_dt is None:
        return False
    close_cutoff = time(4, 0) if _is_us_daytime_pending_order(po) else time(16, 30)
    return (us_order_dt < now_et.date()) or (us_order_dt == now_et.date() and now_et.time() >= close_cutoff)


@dataclass
class ExecutionOutcome:
    executed: bool
    decision: str               # EXECUTED | SUBMITTED | PROPOSED | REJECTED_RISK | ORDER_FAILED | UNFILLED
    message: str
    order_no: str = ""
    filled_qty: int = 0
    lot_ids: List[str] = None
    fills_written: bool = True

    def __post_init__(self) -> None:
        if self.lot_ids is None:
            self.lot_ids = []


class OrderService:
    """
    Executes or records a Signal strictly within a single UserContext.
    """

    def __init__(
        self,
        ctx: UserContext,
        sheet_manager: UserSheetManager,
        kis_client: Any,
        risk_manager: Optional[RiskManager] = None,
        notifier: Optional[TelegramNotifier] = None,
        segment_resolver: Optional[SegmentResolver] = None,
    ) -> None:
        self.ctx = ctx
        self.sheet = sheet_manager
        self.kis = kis_client
        self.segment_resolver = segment_resolver
        self.risk = risk_manager or RiskManager(ctx, sheet_manager.load_user_settings())
        self.notifier = notifier or TelegramNotifier(ctx, dry_run=not ctx.credentials.telegram_bot_token)
        self.last_sync_had_errors: bool = False
        self.last_sync_errors: List[str] = []

    def _query_ccnl(self, *, order_no: str, market: str, symbol: str = "") -> List[Dict[str, Any]]:
        """Call kis.inquire_ccnl passing `symbol` when supported (keeps KIS TTTS3035R single-page)."""
        fn = self.kis.inquire_ccnl
        try:
            sig = inspect.signature(fn)
            supports_symbol = "symbol" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            supports_symbol = False
        if supports_symbol and symbol:
            return fn(order_no=order_no, market=market, symbol=symbol)
        return fn(order_no=order_no, market=market)

    def execute_signal(
        self,
        signal: Signal,
        user_confirmed: bool = False,
        today_bought_amount: Optional[float] = None,
        total_portfolio_value: Optional[float] = None,
        daily_portfolio_pnl_pct: Optional[float] = None,
    ) -> ExecutionOutcome:
        """
        Validate risk, enforce ExecutionMode, place order via KIS, confirm fills via inquire_ccnl,
        update append-only Fills & Lots in personal Sheet, and notify via Telegram.

        Risk inputs left as None are derived automatically (audit H-4): today's bought amount from the
        ledger (+ unfilled BUY orders), total value / cash / daily PnL from the broker account summary.
        """
        settings = self.sheet.load_user_settings()
        self.risk.settings = settings
        open_lots = [l for l in self.sheet.load_lots() if l.status == LotStatus.OPEN and l.qty > 0]

        # -1. Kill-switch (audit H-6): block every BUY and every automatic (unconfirmed-by-user) order
        if settings.trading_halted and (signal.action == SignalAction.BUY or not user_confirmed):
            reason = settings.trading_halted_reason or "잔고 대사 불일치"
            msg = f"킬스위치 발동 중이라 주문을 차단했습니다: {reason} (설정 화면에서 원장 확인 후 해제)"
            self._record_signal(signal, "REJECTED_HALTED")
            self.sheet.append_audit(AuditRecord(utc_now_iso(), self.ctx.user_id, "ORDER_REJECTED_HALTED", f"{signal.symbol}: {msg}"))
            return ExecutionOutcome(False, "REJECTED_HALTED", msg)

        # -0.5. Earlier submission on the same symbol/side has an unknown broker outcome (audit B-2)
        unconfirmed_po = self._find_unconfirmed_order(signal)
        if unconfirmed_po is not None:
            msg = (
                f"이전 {signal.action.value} 주문({unconfirmed_po.order_date})의 접수 결과가 아직 확인되지 않아 "
                "중복 주문 방지를 위해 차단했습니다. '체결 정산 확인' 후 다시 시도하세요."
            )
            self._record_signal(signal, "REJECTED_UNCONFIRMED")
            self.sheet.append_audit(AuditRecord(utc_now_iso(), self.ctx.user_id, "ORDER_REJECTED_UNCONFIRMED", f"{signal.symbol}: {msg}"))
            return ExecutionOutcome(False, "REJECTED_UNCONFIRMED", msg)

        # 0. Stage-sequence guard for staged split algorithms (stale recommendation / pending duplicate)
        stage_err = self._check_stage_guard(signal, open_lots)
        if stage_err:
            self._record_signal(signal, "REJECTED_STALE")
            self.sheet.append_audit(
                AuditRecord(utc_now_iso(), self.ctx.user_id, "ORDER_REJECTED_STALE", f"{signal.symbol} {signal.algo_id}: {stage_err}")
            )
            return ExecutionOutcome(False, "REJECTED_STALE", stage_err)

        # 0c. Block KR after-hours / US daytime order types outside their valid time windows (or unsupported algos)
        if (
            not isinstance(self.kis, MockKISClient)
            and signal.market == Market.KR
            and signal.price_type in KR_AFTER_HOURS_PRICE_TYPES
        ):
            phase_err = validate_price_type_for_phase(
                signal.market.value,
                signal.action.value,
                signal.price_type,
                kr_after_hours=kr_after_hours_phase(),
            )
            if phase_err:
                self._record_signal(signal, "ORDER_FAILED")
                return ExecutionOutcome(False, "ORDER_FAILED", phase_err)

        if signal.market == Market.US and signal.price_type in US_DAYTIME_PRICE_TYPES:
            if signal.algo_id == "us_infinite_buying":
                msg = "무한매수 알고리즘은 미국 주간거래 주문을 지원하지 않습니다."
                self._record_signal(signal, "ORDER_FAILED")
                return ExecutionOutcome(False, "ORDER_FAILED", msg)
            if not isinstance(self.kis, MockKISClient):
                phase_err = validate_price_type_for_phase(
                    signal.market.value,
                    signal.action.value,
                    signal.price_type,
                    us_daytime=us_daytime_phase(),
                )
                if phase_err:
                    self._record_signal(signal, "ORDER_FAILED")
                    return ExecutionOutcome(False, "ORDER_FAILED", phase_err)

        # 0d. Quantity sanity (local check before any broker call)
        qty = int(signal.qty or 0)
        if qty <= 0:
            return ExecutionOutcome(False, "ORDER_FAILED", "주문 수량이 0 이하입니다.")

        # 1. Risk check on BUY
        if signal.action == SignalAction.BUY:
            try:
                risk_inputs = self._resolve_risk_inputs(
                    signal,
                    today_bought_amount,
                    total_portfolio_value,
                    daily_portfolio_pnl_pct,
                    open_lots=open_lots,
                )
            except Exception as exc:
                reason = f"계좌 평가/주문가능 현금 조회 실패로 리스크 검증을 할 수 없어 매수를 차단했습니다: {exc}"
                self._record_signal(signal, "REJECTED_RISK")
                self.sheet.append_audit(AuditRecord(utc_now_iso(), self.ctx.user_id, "ORDER_REJECTED_RISK", reason))
                return ExecutionOutcome(False, "REJECTED_RISK", reason)
            risk_res = self.risk.check_buy_signal(signal=signal, open_lots=open_lots, **risk_inputs)
            if not risk_res.allowed:
                self._record_signal(signal, "REJECTED_RISK")
                self.sheet.append_audit(
                    AuditRecord(utc_now_iso(), self.ctx.user_id, "ORDER_REJECTED_RISK", risk_res.reason)
                )
                return ExecutionOutcome(False, "REJECTED_RISK", risk_res.reason)

        # 2. ExecutionMode gate (R6)
        mode = settings.execution_mode
        if mode == ExecutionMode.PROPOSE_ONLY:
            self._record_signal(signal, "PROPOSED")
            self.notifier.notify_signal(signal, status_label="제안(수동)")
            return ExecutionOutcome(False, "PROPOSED", "제안만 모드: 실주문 미실행")

        if mode == ExecutionMode.SEMI_AUTO and not user_confirmed:
            self._record_signal(signal, "PROPOSED")
            self.notifier.notify_signal(signal, status_label="승인대기(반자동)")
            return ExecutionOutcome(False, "PROPOSED", "반자동 모드: 사용자 확인 대기")

        # 3. Block live broker orders when sheet backend is non-persistent (InMemorySheetBackend)
        if getattr(self.sheet, "is_in_memory", False) and not isinstance(self.kis, MockKISClient):
            msg = "영구 Google Sheet(GCP 서비스 계정)가 연결되지 않아 실/모의 KIS 주문을 차단했습니다."
            self._record_signal(signal, "BLOCKED_NO_SHEET")
            self.sheet.append_audit(
                AuditRecord(utc_now_iso(), self.ctx.user_id, "ORDER_BLOCKED_NO_SHEET", msg)
            )
            return ExecutionOutcome(False, "BLOCKED_NO_SHEET", msg)

        # 4. Place broker order
        today_str = _market_today_str(signal.market)
        try:
            order_res = self.kis.place_order(
                symbol=signal.symbol,
                side=signal.action.value,
                qty=qty,
                price=signal.price,
                market=signal.market.value,
                price_type=signal.price_type.value,
            )
        except KISOrderNotSentError as exc:
            msg = str(exc)
            self._record_signal(signal, "ORDER_FAILED")
            self.notifier.notify_error(f"{signal.action.value} {signal.symbol}", msg)
            return ExecutionOutcome(False, "ORDER_FAILED", msg)
        except Exception as exc:
            # Timeout / 5xx / connection reset: the broker may have accepted the order -> never blindly retry
            return self._record_unconfirmed_submission(signal, qty, today_str, f"{type(exc).__name__}: {exc}")
        if not order_res.get("success"):
            msg = str(order_res.get("message", "KIS 주문 실패"))
            self._record_signal(signal, "ORDER_FAILED")
            self.notifier.notify_error(f"{signal.action.value} {signal.symbol}", msg)
            return ExecutionOutcome(False, "ORDER_FAILED", msg)

        order_no = str(order_res.get("order_no", "")).strip()
        if not order_no:
            return self._record_unconfirmed_submission(signal, qty, today_str, "주문 성공 응답에 주문번호(ODNO)가 없음")

        # 5. Confirm filled quantity via inquire_ccnl (R5.5) — never assume filled when unmatched
        now_iso = utc_now_iso()
        matched_row: Optional[Dict[str, Any]] = None
        filled_price = float(signal.price)
        if hasattr(self.kis, "inquire_ccnl"):
            filled_qty = 0
            try:
                ccnl_rows = self._query_ccnl(order_no=order_no, market=signal.market.value, symbol=signal.symbol)
            except Exception as exc:
                # Record as PendingOrder so next sync settles it once KIS responds
                self._save_pending_order(
                    signal=signal,
                    order_no=order_no,
                    req_qty=qty,
                    recorded_filled_qty=0,
                    lot_id=signal.lot_id or "",
                    status=PendingOrderStatus.SUBMITTED,
                    order_date=today_str,
                    now_iso=now_iso,
                    state_applied=False,
                )
                msg = f"주문 접수됨(체결 조회 일시 오류로 후속 정산 대기, order_no={order_no}): {exc}"
                self._record_signal(signal, "SUBMITTED")
                self.sheet.append_audit(AuditRecord(now_iso, self.ctx.user_id, "ORDER_SUBMITTED_CCNL_ERROR", msg))
                side_label = "매도" if signal.action == SignalAction.SELL else "매수"
                self.notifier.notify_signal(
                    signal,
                    status_label=f"{side_label}주문 접수·정산대기 (주문번호 {order_no})",
                )
                return ExecutionOutcome(False, "SUBMITTED", msg, order_no=order_no)
            matched = [
                r for r in ccnl_rows
                if _ccnl_row_matches(
                    r,
                    order_no=order_no,
                    symbol=signal.symbol,
                    market=signal.market.value,
                    side=signal.action.value,
                    order_date=today_str,
                )
            ]
            if matched:
                matched_row = matched[0]
                filled_qty = int(matched_row.get("filled_qty", 0) or 0)
                if float(matched_row.get("avg_price", 0) or 0) > 0:
                    filled_price = float(matched_row["avg_price"])
        else:
            filled_qty = qty

        if filled_qty <= 0:
            # Deferred fill (e.g. US LOC / KR limit order): persist PendingOrder for next-run settlement
            self._save_pending_order(
                signal=signal,
                order_no=order_no,
                req_qty=qty,
                recorded_filled_qty=0,
                lot_id=signal.lot_id or "",
                status=PendingOrderStatus.SUBMITTED,
                order_date=today_str,
                now_iso=now_iso,
                state_applied=False,
            )
            self._record_signal(signal, "SUBMITTED")
            self.sheet.append_audit(
                AuditRecord(
                    now_iso,
                    self.ctx.user_id,
                    "ORDER_SUBMITTED",
                    f"order_no={order_no}, {signal.action.value} {signal.symbol} req_qty={qty} (체결 대기 등록)",
                )
            )
            side_label = "매도" if signal.action == SignalAction.SELL else "매수"
            self.notifier.notify_signal(
                signal,
                status_label=f"{side_label}주문 접수 (주문번호 {order_no})",
            )
            return ExecutionOutcome(
                False,
                "SUBMITTED",
                f"주문 접수 완료 · 체결 대기 (order_no={order_no})",
                order_no=order_no,
            )

        # 6. Apply immediately confirmed fill quantity to Fills & Lots
        outcome = self._apply_confirmed_fill(
            signal=signal,
            order_no=order_no,
            filled_qty=filled_qty,
            filled_price=filled_price,
            matched_row=matched_row,
            apply_algo_state=True,
            fill_date=today_str,
            record_signal=True,
            cumulative_filled_qty=filled_qty,
            order_req_qty=qty,
            prev_filled_qty=0,
        )

        # If only partially filled right away, track remainder in PendingOrders (ordered with queue if Fill queued)
        if filled_qty < qty:
            self._save_pending_order(
                signal=signal,
                order_no=order_no,
                req_qty=qty,
                recorded_filled_qty=filled_qty,
                lot_id=outcome.lot_ids[0] if outcome.lot_ids else (signal.lot_id or ""),
                status=PendingOrderStatus.PARTIAL,
                order_date=today_str,
                now_iso=now_iso,
                state_applied=True,
                queue_only=not outcome.fills_written,
            )
        return outcome

    def sync_pending_orders(
        self,
        markets: Optional[Sequence[str]] = None,
    ) -> List[ExecutionOutcome]:
        """
        Re-query KIS inquire_ccnl for SUBMITTED/PARTIAL orders and settle any newly filled
        quantity into Fills & Lots BEFORE daily reconciliation runs.
        Persists each order's state immediately after settlement so partial loop failures never duplicate fills.
        """
        self.last_sync_had_errors = False
        self.last_sync_errors = []
        if not hasattr(self.kis, "inquire_ccnl"):
            return []
        if getattr(self.sheet, "is_in_memory", False) and not isinstance(self.kis, MockKISClient):
            return []

        allowed_markets = {m.upper() for m in markets} if markets else None
        pending = [
            po for po in self.sheet.load_pending_orders(use_cache=False)
            if po.status in {PendingOrderStatus.SUBMITTED, PendingOrderStatus.PARTIAL}
            and (allowed_markets is None or po.market.upper() in allowed_markets)
        ]
        if not pending:
            return []

        # V4.0: Same-day SELL_LIMIT (3/4) + LOC BUY must settle SELL before BUY so T = T*0.25 + round_inc
        pending.sort(
            key=lambda po: (
                po.order_date or "",
                0 if (po.algo_id == "us_infinite_buying" and po.side.upper() == "SELL") else 1,
                po.created_at or "",
            )
        )

        today_kst = market_now("KR").date()
        today_str = today_kst.strftime("%Y-%m-%d")
        now_iso = utc_now_iso()
        outcomes: List[ExecutionOutcome] = []

        for po in pending:
            is_unconfirmed = bool(po.metadata.get("unconfirmed"))
            try:
                ccnl_rows = self._query_ccnl(
                    order_no="" if is_unconfirmed else po.order_no,
                    market=po.market,
                    symbol=po.symbol,
                )
            except Exception as exc:
                self.last_sync_had_errors = True
                self.last_sync_errors.append(f"{po.symbol} ({po.order_no}): {exc}")
                self.sheet.append_audit(
                    AuditRecord(now_iso, self.ctx.user_id, "PENDING_SYNC_ERROR", f"order_key={po.order_key}: {exc}")
                )
                continue

            if is_unconfirmed:
                try:
                    resolved = self._resolve_unconfirmed_order(po, ccnl_rows, today_kst, now_iso)
                except Exception as exc:
                    self.last_sync_had_errors = True
                    self.last_sync_errors.append(f"{po.symbol} (미확인 주문 대조): {exc}")
                    self.sheet.append_audit(
                        AuditRecord(now_iso, self.ctx.user_id, "UNCONFIRMED_RESOLVE_ERROR", f"order_key={po.order_key}: {exc}")
                    )
                    continue
                if resolved is None:
                    continue
                po = resolved

            try:
                matched = [
                    r for r in ccnl_rows
                    if _ccnl_row_matches(
                        r,
                        order_no=po.order_no,
                        symbol=po.symbol,
                        market=po.market,
                        side=po.side,
                        order_date=po.order_date,
                    )
                ]
                order_dt = parse_date_str(po.order_date)
                us_now = market_now("US") if po.market.upper() == "US" else None
                today = us_now.date() if us_now is not None else today_kst
                if us_now is not None:
                    # Day orders do not roll over across sessions:
                    # US daytime orders expire at 04:00 ET; regular LOC/limit orders at 16:30 ET.
                    is_session_closed = _is_us_pending_session_closed(po, us_now=us_now)
                elif order_dt is not None:
                    is_session_closed = order_dt < today_kst
                else:
                    is_session_closed = False
                is_expired_window = order_dt is not None and (today - order_dt) >= timedelta(days=PENDING_ORDER_EXPIRE_DAYS)

                if matched:
                    row = matched[0]
                    total_filled = int(row.get("filled_qty", 0) or 0)
                    unfilled_qty = int(row.get("unfilled_qty", 0) or 0)
                    avg_price = float(row.get("avg_price", 0) or 0) or float(po.limit_price)
                    delta_qty = total_filled - int(po.recorded_filled_qty)
                    fills_written = True
                    prev_status = po.status

                    if delta_qty > 0:
                        reconstructed_sig = Signal(
                            action=SignalAction(po.side),
                            algo_id=po.algo_id,
                            algo_version=po.algo_version,
                            symbol=po.symbol,
                            market=Market(po.market),
                            price_type=PriceType.LIMIT,
                            price=avg_price,
                            qty=delta_qty,
                            reason_text=po.reason_text or f"후속 체결 정산 ({po.order_no})",
                            lot_id=po.lot_id or None,
                            metadata=dict(po.metadata),
                        )
                        state_applied = bool(po.metadata.get("state_applied", False))
                        outcome = self._apply_confirmed_fill(
                            signal=reconstructed_sig,
                            order_no=po.order_no,
                            filled_qty=delta_qty,
                            filled_price=avg_price,
                            matched_row=row,
                            apply_algo_state=not state_applied,
                            fill_date=po.order_date or today_str,
                            record_signal=True,
                            entry_conditions_override=po.conditions,
                            cumulative_filled_qty=total_filled,
                            order_req_qty=int(po.req_qty or 0) or None,
                            prev_filled_qty=int(po.recorded_filled_qty or 0),
                        )
                        outcomes.append(outcome)
                        fills_written = outcome.fills_written
                        po.recorded_filled_qty = total_filled
                        if outcome.lot_ids and not po.lot_id:
                            po.lot_id = outcome.lot_ids[0]
                        po.metadata["state_applied"] = True

                    cancelled_intraday = False
                    if po.recorded_filled_qty >= po.req_qty:
                        po.status = PendingOrderStatus.FILLED
                    elif is_session_closed:
                        po.status = PendingOrderStatus.FILLED if po.recorded_filled_qty > 0 else PendingOrderStatus.EXPIRED
                    elif unfilled_qty == 0 and po.recorded_filled_qty > 0:
                        po.status = PendingOrderStatus.FILLED
                    elif (
                        unfilled_qty == 0
                        and po.recorded_filled_qty == 0
                        and row.get("unfilled_qty") is not None
                    ):
                        po.status = PendingOrderStatus.EXPIRED
                        po.metadata["cancel_detected"] = True
                        cancelled_intraday = True
                    elif po.recorded_filled_qty > 0:
                        po.status = PendingOrderStatus.PARTIAL
                    # Write only on a real change (new fill or status transition): the dashboard polls this
                    # every minute, and rewriting unchanged rows would burn the Sheets write quota.
                    if delta_qty > 0 or po.status != prev_status:
                        po.updated_at = now_iso
                        # Persist this order's status immediately (queued behind Fills if Fill write was queued)
                        self.sheet.upsert_pending_orders([po], queue_only=not fills_written)
                        if cancelled_intraday and po.status != prev_status:
                            self.sheet.append_audit(
                                AuditRecord(
                                    now_iso,
                                    self.ctx.user_id,
                                    "PENDING_ORDER_CANCELLED",
                                    f"order_key={po.order_key}, {po.side} {po.symbol} filled=0/{po.req_qty}, unfilled=0",
                                )
                            )
                elif is_expired_window:
                    po.status = PendingOrderStatus.FILLED if po.recorded_filled_qty > 0 else PendingOrderStatus.EXPIRED
                    po.updated_at = now_iso
                    self.sheet.upsert_pending_orders([po])
                    self.sheet.append_audit(
                        AuditRecord(
                            now_iso,
                            self.ctx.user_id,
                            "PENDING_ORDER_EXPIRED",
                            f"order_key={po.order_key}, {po.side} {po.symbol} filled={po.recorded_filled_qty}/{po.req_qty}",
                        )
                    )
            except Exception as exc:
                self.last_sync_had_errors = True
                self.sheet.append_audit(
                    AuditRecord(now_iso, self.ctx.user_id, "PENDING_SETTLE_ERROR", f"order_key={po.order_key}: {exc}")
                )
                continue

        return outcomes

    def _save_pending_order(
        self,
        signal: Signal,
        order_no: str,
        req_qty: int,
        recorded_filled_qty: int,
        lot_id: str,
        status: PendingOrderStatus,
        order_date: str,
        now_iso: str,
        state_applied: bool,
        queue_only: bool = False,
    ) -> None:
        meta = dict(signal.metadata)
        meta["state_applied"] = state_applied
        meta["price_type"] = signal.price_type.value
        po = PendingOrder(
            order_no=order_no,
            symbol=signal.symbol,
            market=signal.market.value,
            algo_id=signal.algo_id,
            algo_version=signal.algo_version,
            side=signal.action.value,
            req_qty=req_qty,
            recorded_filled_qty=recorded_filled_qty,
            limit_price=float(signal.price),
            lot_id=lot_id,
            status=status,
            order_date=order_date,
            created_at=now_iso,
            updated_at=now_iso,
            metadata=meta,
            conditions=signal.conditions_as_dicts(),
            reason_text=signal.reason_text,
        )
        self.sheet.upsert_pending_orders([po], queue_only=queue_only)

    def _apply_confirmed_fill(
        self,
        signal: Signal,
        order_no: str,
        filled_qty: int,
        filled_price: float,
        matched_row: Optional[Dict[str, Any]],
        apply_algo_state: bool,
        fill_date: str,
        record_signal: bool = True,
        entry_conditions_override: Optional[List[Dict[str, Any]]] = None,
        cumulative_filled_qty: Optional[int] = None,
        order_req_qty: Optional[int] = None,
        prev_filled_qty: int = 0,
    ) -> ExecutionOutcome:
        is_risk_override = bool(signal.metadata.get("risk_override"))
        cum_qty = int(cumulative_filled_qty if cumulative_filled_qty is not None else filled_qty)
        all_lots = self.sheet.load_lots(use_cache=False)
        all_fills = self.sheet.load_fills(use_cache=False)
        existing_fill_ids = {f.fill_id for f in all_fills}
        new_fills: List[Fill] = []
        touched_lots: List[Lot] = []
        unallocated_qty = 0

        if signal.action == SignalAction.BUY:
            target_lot = self._find_target_buy_lot(signal, all_lots)
            if target_lot is None:
                target_lot = Lot(
                    lot_id=generate_id("lot"),
                    symbol=signal.symbol,
                    market=signal.market.value,
                    algo_id=signal.algo_id,
                    algo_version=signal.algo_version,
                    buy_date=fill_date,
                    qty=0,
                    avg_price=0.0,
                    status=LotStatus.OPEN,
                    params_snapshot=dict(signal.metadata.get("params_snapshot", {})),
                    algo_state=self._next_algo_state({}, signal) if apply_algo_state else {},
                    entry_conditions=(
                        list(entry_conditions_override)
                        if entry_conditions_override is not None
                        else signal.conditions_as_dicts()
                    ),
                    note=signal.reason_text,
                )
            elif apply_algo_state:
                target_lot.algo_state = self._next_algo_state(target_lot.algo_state, signal)

            det_fill_id = _build_fill_id(fill_date, order_no, cum_qty)
            if det_fill_id in existing_fill_ids:
                return ExecutionOutcome(
                    executed=True,
                    decision="EXECUTED",
                    message=f"이미 반영된 체결 건 (fill_id={det_fill_id})",
                    order_no=order_no,
                    filled_qty=filled_qty,
                    lot_ids=[target_lot.lot_id],
                    fills_written=True,
                )

            fee, tax = _estimate_fee_and_tax(
                signal.market.value, FillSide.BUY, filled_qty, filled_price, matched_row,
                symbol=signal.symbol, trade_date=fill_date, segment_resolver=self.segment_resolver,
            )
            fill = Fill(
                fill_id=det_fill_id,
                lot_id=target_lot.lot_id,
                side=FillSide.BUY,
                date=fill_date,
                qty=filled_qty,
                price=filled_price,
                fee=fee,
                tax=tax,
                order_no=order_no,
                note=signal.reason_text,
            )
            new_fills.append(fill)
            synced_lot = apply_fills_to_lot(target_lot, all_fills + new_fills)
            touched_lots.append(synced_lot)
        else:
            # Order-level duplicate check BEFORE allocating across lots so a re-run never double-sells a different lot
            if order_no:
                order_fill_prefix = _build_fill_id(fill_date, order_no, cum_qty)
                already_recorded = any(
                    fid == order_fill_prefix or fid.startswith(f"{order_fill_prefix}_")
                    for fid in existing_fill_ids
                )
                if already_recorded:
                    return ExecutionOutcome(
                        executed=True,
                        decision="EXECUTED",
                        message=f"이미 반영된 매도 체결 건 (order_no={order_no})",
                        order_no=order_no,
                        filled_qty=filled_qty,
                        lot_ids=[],
                        fills_written=True,
                    )

            allocations = allocate_sell_across_lots(
                symbol=signal.symbol,
                sell_qty=filled_qty,
                open_lots=all_lots,
                preferred_algo_id=signal.algo_id,
                preferred_lot_id=signal.lot_id,
            )
            allocated_qty = sum(q for _, q in allocations)
            unallocated_qty = max(0, filled_qty - allocated_qty)
            if unallocated_qty > 0:
                mismatch_detail = (
                    f"order_no={order_no}, symbol={signal.symbol}, filled_qty={filled_qty}, "
                    f"allocated_qty={allocated_qty}, unallocated_qty={unallocated_qty}"
                )
                self.sheet.append_audit(
                    AuditRecord(utc_now_iso(), self.ctx.user_id, "SELL_ALLOCATION_MISMATCH", mismatch_detail)
                )
                self.notifier.notify_error(
                    f"매도 Lot 배분 불일치 ({signal.symbol})",
                    f"체결 {filled_qty}주 중 {allocated_qty}주만 원장에 반영됨 (미배분 {unallocated_qty}주, order_no={order_no})",
                )

            lot_by_id = {l.lot_id: l for l in all_lots}
            for alloc_lot_id, alloc_qty in allocations:
                det_fill_id = _build_fill_id(fill_date, order_no, cum_qty, lot_suffix=alloc_lot_id)
                if det_fill_id in existing_fill_ids:
                    continue
                lot_obj = lot_by_id[alloc_lot_id]
                if apply_algo_state and "next_exit_stage" in signal.metadata:
                    # Never move exit_stage backwards (e.g. a stale/late-settled lower-stage exit)
                    lot_obj.algo_state["exit_stage"] = max(
                        int(lot_obj.algo_state.get("exit_stage", 0) or 0),
                        int(signal.metadata["next_exit_stage"]),
                    )
                if signal.algo_id == "us_infinite_buying":
                    from core.algorithms.us_infinite_buying import USInfiniteBuyingAlgorithm

                    eff_division = int(
                        lot_obj.algo_state.get("division_count")
                        or signal.metadata.get("division_count")
                        or 0
                    )
                    if eff_division <= 0:
                        algo_params = self.sheet.load_algorithm_configs().get("us_infinite_buying", {}).get("params", {})
                        eff_division = int(
                            USInfiniteBuyingAlgorithm.resolve_symbol_params(
                                signal.symbol, state=lot_obj.algo_state, params=algo_params
                            )["division_count"]
                        )
                    lot_obj.algo_state = USInfiniteBuyingAlgorithm.apply_fill_to_state(
                        lot_obj.algo_state,
                        side="SELL",
                        v4_kind=str(signal.metadata.get("v4_kind", "") or ""),
                        fill_qty=alloc_qty,
                        fill_price=filled_price,
                        prev_avg_price=float(lot_obj.avg_price or 0.0),
                        division=eff_division,
                        req_qty=order_req_qty,
                        prev_filled_qty=prev_filled_qty,
                        manual_sell_t_mult=signal.metadata.get("manual_sell_t_mult"),
                    )
                fee, tax = _estimate_fee_and_tax(
                    signal.market.value, FillSide.SELL, alloc_qty, filled_price, matched_row,
                    symbol=signal.symbol, trade_date=fill_date, segment_resolver=self.segment_resolver,
                )
                fill = Fill(
                    fill_id=det_fill_id,
                    lot_id=alloc_lot_id,
                    side=FillSide.SELL,
                    date=fill_date,
                    qty=alloc_qty,
                    price=filled_price,
                    fee=fee,
                    tax=tax,
                    order_no=order_no,
                    note="risk_override" if is_risk_override else signal.reason_text,
                )
                new_fills.append(fill)
                synced_lot = apply_fills_to_lot(lot_obj, all_fills + new_fills)
                touched_lots.append(synced_lot)

            if allocated_qty > 0 and not new_fills:
                return ExecutionOutcome(
                    executed=True,
                    decision="EXECUTED",
                    message=f"이미 반영된 매도 체결 건 (order_no={order_no})",
                    order_no=order_no,
                    filled_qty=filled_qty,
                    lot_ids=[lid for lid, _ in allocations],
                    fills_written=True,
                )

        fills_written = True
        if new_fills:
            fills_written = self.sheet.append_fills(new_fills, known_fill_ids=existing_fill_ids)
            if touched_lots:
                # Keep Lots strictly ordered behind Fills if append_fills fell back to local queue
                self.sheet.upsert_lots(touched_lots, queue_only=not fills_written)

        if signal.action == SignalAction.SELL and unallocated_qty == filled_qty:
            decision_tag = "UNALLOCATED"
            msg = f"체결({filled_qty}주 @ {filled_price:,.2f})되었으나 배분할 OPEN Lot이 없어 원장 미반영"
        elif signal.action == SignalAction.SELL and unallocated_qty > 0:
            decision_tag = "PARTIAL_ALLOC"
            msg = f"체결 완료 ({filled_qty}주 @ {filled_price:,.2f}, 미배분 {unallocated_qty}주 확인 필요)"
        else:
            decision_tag = "RISK_OVERRIDE" if is_risk_override else "EXECUTED"
            msg = f"체결 완료 ({filled_qty}주 @ {filled_price:,.2f})"

        if record_signal:
            self._record_signal(signal, decision_tag)
        self.sheet.append_audit(
            AuditRecord(
                ts=utc_now_iso(),
                actor=self.ctx.user_id,
                action=f"ORDER_{decision_tag}",
                detail=(
                    f"order_no={order_no}, {signal.action.value} {signal.symbol} "
                    f"qty={filled_qty}@{filled_price}, algo={signal.algo_id}"
                ),
            )
        )
        self.notifier.notify_signal(signal, status_label="체결완료" if unallocated_qty == 0 else f"체결(미배분 {unallocated_qty}주)")
        return ExecutionOutcome(
            executed=True,
            decision=decision_tag,
            message=msg,
            order_no=order_no,
            filled_qty=filled_qty,
            lot_ids=[l.lot_id for l in touched_lots],
            fills_written=fills_written,
        )

    # ------------------------------------------------------------------
    # Risk inputs (audit H-4)
    # ------------------------------------------------------------------
    def _today_bought_amount(self, market: Market) -> float:
        """Today's broker BUY fills in `market` plus the unfilled remainder of today's active BUY orders."""
        today = _market_today_str(market)
        lots_by_id = {l.lot_id: l for l in self.sheet.load_lots(use_cache=False)}
        total = 0.0
        for f in self.sheet.load_fills(use_cache=False):
            if f.side != FillSide.BUY or normalize_date_str(f.date) != today:
                continue
            order_no = str(f.order_no or "").strip()
            if not order_no or order_no.startswith(_NON_BROKER_ORDER_PREFIXES):
                continue
            lot = lots_by_id.get(f.lot_id)
            if lot is None or lot.market.upper() != market.value:
                continue
            total += int(f.qty) * float(f.price)
        for po in self.sheet.load_pending_orders(use_cache=False):
            if (
                po.status in _ACTIVE_PENDING
                and po.side.upper() == "BUY"
                and po.market.upper() == market.value
                and normalize_date_str(po.order_date) == today
            ):
                if _is_us_daytime_pending_order(po) and _is_us_pending_session_closed(po):
                    continue
                total += max(0, int(po.req_qty) - int(po.recorded_filled_qty)) * float(po.limit_price)
        return total

    def _resolve_risk_inputs(
        self,
        signal: Signal,
        today_bought_amount: Optional[float],
        total_portfolio_value: Optional[float],
        daily_portfolio_pnl_pct: Optional[float],
        open_lots: Optional[Sequence[Lot]] = None,
    ) -> Dict[str, Any]:
        """Fill in missing risk inputs.

        Raises when the broker account summary cannot be fetched (fail closed), except for
        US HTTP 5xx errors (e.g. KIS 08:00-09:00 KST settlement window on inquire-balance),
        where we fall back to inquire-psamount (or cash=None) and ledger open_lots.
        """
        if today_bought_amount is None:
            today_bought_amount = self._today_bought_amount(signal.market)
        available_cash: Optional[float] = None
        if (total_portfolio_value is None or daily_portfolio_pnl_pct is None) and hasattr(self.kis, "inquire_account_summary"):
            try:
                summary = self.kis.inquire_account_summary(
                    market=signal.market.value, symbol=signal.symbol, price=float(signal.price or 0.0)
                )
            except Exception as exc:
                if signal.market != Market.US or not _is_server_5xx_error(exc):
                    raise
                logger.warning(
                    "US inquire_account_summary failed with 5xx for %s; falling back to inquire-psamount + open_lots: %s",
                    signal.symbol,
                    exc,
                )
                cash_err: Optional[str] = None
                if hasattr(self.kis, "inquire_us_buyable_cash"):
                    try:
                        available_cash = float(
                            self.kis.inquire_us_buyable_cash(
                                symbol=signal.symbol, price=float(signal.price or 0.0)
                            )
                        )
                    except Exception as ps_exc:
                        cash_err = str(ps_exc)
                        available_cash = None
                if total_portfolio_value is None:
                    stock_value = sum(
                        float(l.qty) * float(l.avg_price)
                        for l in (open_lots or ())
                        if l.status == LotStatus.OPEN
                        and l.qty > 0
                        and l.market.upper() == "US"
                    )
                    total_portfolio_value = stock_value + (available_cash or 0.0)
                cash_note = (
                    f"cash={available_cash:,.2f}"
                    if available_cash is not None
                    else f"cash=None(psamount failed: {cash_err or 'unavailable'})"
                )
                self.sheet.append_audit(
                    AuditRecord(
                        utc_now_iso(),
                        self.ctx.user_id,
                        "ORDER_RISK_FALLBACK",
                        f"{signal.symbol}: US 계좌조회 5xx로 폴백 적용 "
                        f"({cash_note}, est_total={float(total_portfolio_value):,.2f}, daily_pnl=None): {exc}",
                    )
                )
            else:
                if total_portfolio_value is None:
                    total_portfolio_value = float(summary.get("total_value") or 0.0)
                if daily_portfolio_pnl_pct is None:
                    raw_daily = summary.get("daily_pnl_pct")
                    daily_portfolio_pnl_pct = float(raw_daily) if raw_daily is not None else None
                if summary.get("cash") is not None:
                    available_cash = float(summary["cash"])
        return {
            "today_bought_amount": float(today_bought_amount),
            "total_portfolio_value": float(total_portfolio_value or 0.0),
            "daily_portfolio_pnl_pct": daily_portfolio_pnl_pct,
            "available_cash": available_cash,
        }

    # ------------------------------------------------------------------
    # Unconfirmed submissions (audit B-2)
    # ------------------------------------------------------------------
    def _find_unconfirmed_order(self, signal: Signal) -> Optional[PendingOrder]:
        market = signal.market.value
        sym = _norm_symbol(signal.symbol, market)
        for po in self.sheet.load_pending_orders(use_cache=False):
            if (
                po.status in _ACTIVE_PENDING
                and po.metadata.get("unconfirmed")
                and po.market.upper() == market
                and po.side.upper() == signal.action.value
                and _norm_symbol(po.symbol, market) == sym
            ):
                return po
        return None

    def _record_unconfirmed_submission(self, signal: Signal, qty: int, order_date: str, error: str) -> ExecutionOutcome:
        now_iso = utc_now_iso()
        placeholder_no = f"{UNCONFIRMED_PREFIX}{uuid.uuid4().hex[:12]}"
        tracked_signal = dataclasses.replace(
            signal,
            metadata={
                **dict(signal.metadata or {}),
                "unconfirmed": True,
                "unconfirmed_reason": str(error)[:300],
                "submitted_at": now_iso,
            },
        )
        self._save_pending_order(
            signal=tracked_signal,
            order_no=placeholder_no,
            req_qty=qty,
            recorded_filled_qty=0,
            lot_id=signal.lot_id or "",
            status=PendingOrderStatus.SUBMITTED,
            order_date=order_date,
            now_iso=now_iso,
            state_applied=False,
        )
        msg = (
            f"주문 접수 결과 미확인 ({error}). 중복 주문 방지를 위해 같은 종목·방향 주문을 차단하고, "
            "다음 체결 정산 시 KIS 체결내역과 대조해 확정합니다. 재주문하지 마세요."
        )
        self._record_signal(signal, "UNCONFIRMED")
        self.sheet.append_audit(
            AuditRecord(now_iso, self.ctx.user_id, "ORDER_UNCONFIRMED", f"{placeholder_no} {signal.action.value} {signal.symbol} qty={qty}: {error}")
        )
        self.notifier.notify_error(f"{signal.action.value} {signal.symbol} 주문 결과 미확인", msg)
        return ExecutionOutcome(False, "UNCONFIRMED", msg, order_no=placeholder_no)

    @staticmethod
    def _is_session_closed(po: PendingOrder, today_kst: date) -> bool:
        if po.market.upper() == "US":
            if _is_us_daytime_pending_order(po):
                return _is_us_pending_session_closed(po)
            order_dt = parse_date_str(po.order_date)
            if order_dt is None:
                return False
            # US order_date is a KST date; +1 day covers the US session that spans the KST date change.
            return (order_dt + timedelta(days=1)) < today_kst
        order_dt = parse_date_str(po.order_date)
        if order_dt is None:
            return False
        return order_dt < today_kst

    def _resolve_unconfirmed_order(
        self,
        po: PendingOrder,
        ccnl_rows: List[Dict[str, Any]],
        today_kst: date,
        now_iso: str,
    ) -> Optional[PendingOrder]:
        """
        Match an UNCONFIRMED placeholder against broker order rows of the same day/symbol/side/qty
        whose order_no is not yet tracked anywhere. Returns the adopted PendingOrder (real order_no),
        or None when still unresolved / ambiguous / confirmed never accepted.
        """
        mkt = po.market.upper()
        known: set[str] = set()
        for other in self.sheet.load_pending_orders(use_cache=False):
            if other.order_key != po.order_key and not str(other.order_no).startswith(UNCONFIRMED_PREFIX):
                known.add(str(other.order_no).strip().lstrip("0"))
        for f in self.sheet.load_fills(use_cache=False):
            if f.order_no:
                known.add(str(f.order_no).strip().lstrip("0"))

        candidates: Dict[str, Dict[str, Any]] = {}
        for r in ccnl_rows:
            rno = str(r.get("order_no", "")).strip()
            if not rno or rno.lstrip("0") in known:
                continue
            if not _ccnl_row_matches(r, order_no=rno, symbol=po.symbol, market=mkt, side=po.side, order_date=po.order_date):
                continue
            ord_qty = int(r.get("ord_qty", 0) or 0)
            if ord_qty and ord_qty != int(po.req_qty):
                continue
            candidates[rno] = r

        if len(candidates) == 1:
            real_no = next(iter(candidates))
            meta = dict(po.metadata)
            meta.pop("unconfirmed", None)
            meta["resolved_from"] = po.order_no
            resolved = dataclasses.replace(po, order_no=real_no, metadata=meta, updated_at=now_iso)
            closed = dataclasses.replace(
                po, status=PendingOrderStatus.EXPIRED, metadata={**po.metadata, "superseded_by": real_no}, updated_at=now_iso
            )
            self.sheet.upsert_pending_orders([resolved, closed])
            self.sheet.append_audit(
                AuditRecord(now_iso, self.ctx.user_id, "UNCONFIRMED_RESOLVED", f"{po.order_no} -> order_no={real_no} ({po.side} {po.symbol})")
            )
            return resolved

        if len(candidates) > 1:
            detail = f"{po.order_no}: 후보 주문 {len(candidates)}건 ({', '.join(sorted(candidates))}) — 수동 확인 필요"
            self.last_sync_had_errors = True
            self.last_sync_errors.append(f"{po.symbol} 미확인 주문 대조 모호: {detail}")
            self.sheet.append_audit(AuditRecord(now_iso, self.ctx.user_id, "UNCONFIRMED_AMBIGUOUS", detail))
            return None

        if self._is_session_closed(po, today_kst):
            closed = dataclasses.replace(
                po, status=PendingOrderStatus.EXPIRED, metadata={**po.metadata, "unconfirmed_result": "NOT_FOUND"}, updated_at=now_iso
            )
            self.sheet.upsert_pending_orders([closed])
            self.sheet.append_audit(
                AuditRecord(now_iso, self.ctx.user_id, "UNCONFIRMED_NOT_FOUND", f"{po.order_no}: 세션 종료까지 KIS 체결내역에 없음 → 미접수로 종료")
            )
        return None

    @staticmethod
    def _find_target_buy_lot(signal: Signal, all_lots: List[Lot]) -> Optional[Lot]:
        """
        For stateful split-buy algorithms (us_infinite_buying, kr_fujimoto_126, us_fujimoto_126) or explicit lot_id,
        append new BUY Fill to the existing OPEN lot of the same (symbol, algo_id) (R5.3).
        """
        if signal.lot_id:
            for lot in all_lots:
                if lot.lot_id == signal.lot_id and lot.status == LotStatus.OPEN:
                    return lot
        if signal.algo_id in {"us_infinite_buying", "kr_fujimoto_126", "us_fujimoto_126"}:
            for lot in all_lots:
                if lot.symbol == signal.symbol and lot.algo_id == signal.algo_id and lot.status == LotStatus.OPEN:
                    return lot
        return None

    def _check_stage_guard(self, signal: Signal, open_lots: List[Lot]) -> Optional[str]:
        """
        For signals carrying split-stage metadata (Fujimoto 1:2:6), reject before placing a broker order when:
        - an OPEN/PARTIAL pending order of the same (symbol, algo_id, side) is still awaiting fills,
        - the BUY stage was already applied, is out of sequence, or exits have already started on the lot,
        - the SELL exit stage was already applied on the lot.
        Returns a user-facing reason, or None when the order may proceed.
        """
        meta = signal.metadata or {}
        has_entry_stage = "next_entry_stage" in meta and signal.action == SignalAction.BUY
        has_exit_stage = "next_exit_stage" in meta and signal.action == SignalAction.SELL
        if not (has_entry_stage or has_exit_stage):
            return None

        market = signal.market.value
        sym = _norm_symbol(signal.symbol, market)
        for po in self.sheet.load_pending_orders(use_cache=False):
            if (
                po.status in {PendingOrderStatus.SUBMITTED, PendingOrderStatus.PARTIAL}
                and po.algo_id == signal.algo_id
                and po.side.upper() == signal.action.value
                and po.market.upper() == market
                and _norm_symbol(po.symbol, market) == sym
            ):
                if _is_us_daytime_pending_order(po) and _is_us_pending_session_closed(po):
                    continue
                return f"같은 종목·알고리즘의 미체결 {signal.action.value} 주문이 있습니다 (order_no={po.order_no}). 체결/만료 후 다시 시도하세요."

        if has_entry_stage:
            next_stage = int(meta["next_entry_stage"])
            target = self._find_target_buy_lot(signal, open_lots)
            curr_stage = int(target.algo_state.get("entry_stage", 0) or 0) if target else 0
            if target is not None and int(target.algo_state.get("exit_stage", 0) or 0) > 0:
                return "분할 청산이 이미 시작된 보유 건이라 추가 매수를 하지 않습니다."
            if next_stage != curr_stage + 1:
                return f"이미 반영되었거나 순서가 맞지 않는 매수 단계입니다 (현재 {curr_stage}단계 → 요청 {next_stage}단계). 스크리닝을 다시 실행하세요."
        else:
            next_exit = int(meta["next_exit_stage"])
            lot = next((l for l in open_lots if l.lot_id == signal.lot_id), None) if signal.lot_id else None
            if lot is not None:
                curr_exit = int(lot.algo_state.get("exit_stage", 0) or 0)
                if next_exit <= curr_exit:
                    return f"이미 반영된 청산 단계입니다 (현재 {curr_exit}차 → 요청 {next_exit}차). 스크리닝을 다시 실행하세요."
        return None

    @staticmethod
    def _next_algo_state(current: Dict[str, Any], signal: Signal) -> Dict[str, Any]:
        updated = dict(current)
        if signal.algo_id == "us_infinite_buying":
            from core.algorithms.us_infinite_buying import USInfiniteBuyingAlgorithm

            for k in ("division_count", "total_budget_usd", "target_roi"):
                if k not in updated and k in signal.metadata and signal.metadata[k] is not None:
                    updated[k] = signal.metadata[k]
            return USInfiniteBuyingAlgorithm.apply_fill_to_state(
                updated,
                side=signal.action.value,
                v4_kind=str(signal.metadata.get("v4_kind", "") or ""),
                round_inc=float(signal.metadata.get("round_inc", 0.0) or 0.0),
                division=int(updated.get("division_count", 40) or 40),
            )
        if "next_entry_stage" in signal.metadata:
            # Never move entry_stage backwards (a stale lower-stage buy merged into an advanced lot)
            updated["entry_stage"] = max(
                int(updated.get("entry_stage", 0) or 0),
                int(signal.metadata["next_entry_stage"]),
            )
        if "round_inc" in signal.metadata:
            curr_r = float(updated.get("current_round", 0.0) or 0.0)
            updated["current_round"] = round(curr_r + float(signal.metadata["round_inc"]), 2)
        if "target_price" in signal.metadata:
            updated["target_price"] = signal.metadata["target_price"]
        if "stop_loss_price" in signal.metadata:
            updated["stop_loss_price"] = signal.metadata["stop_loss_price"]
        if "pivot_price" in signal.metadata and signal.metadata["pivot_price"] is not None:
            updated["pivot_price"] = signal.metadata["pivot_price"]
        if isinstance(signal.metadata.get("cup_pattern"), dict):
            updated["cup_pattern"] = dict(signal.metadata["cup_pattern"])
        if isinstance(signal.metadata.get("smc_pattern"), dict):
            updated["smc_pattern"] = dict(signal.metadata["smc_pattern"])
        return updated

    def _record_signal(self, signal: Signal, decision: str) -> None:
        self.sheet.append_signals(
            [
                SignalRecord(
                    ts=signal.ts,
                    symbol=signal.symbol,
                    algo_id=signal.algo_id,
                    algo_version=signal.algo_version,
                    action=signal.action.value,
                    conditions=signal.conditions_as_dicts(),
                    decision=decision,
                    score=signal.score,
                    reason_text=signal.reason_text,
                )
            ]
        )
