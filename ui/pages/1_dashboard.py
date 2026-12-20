"""Page 1: Dashboard — Open Lots, Manual Holding Onboarding/Reconciliation, Per-Algo Performance (R3.1, R5.7)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time
import logging
import threading
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from core.execution.order_service import OrderService
from core.execution.runner import run_daily_reconciliation
from core.ledger.calculator import calculate_algorithm_performance, recalculate_lot_from_fills
from core.ledger.models import LotStatus, PendingOrderStatus
from core.market_calendar import is_market_regular_session_open, kr_after_hours_phase, market_now
from core.sheets.user_sheet_manager import SheetQuotaError
from ui.auth import AppServices
from ui.components.lot_editor_dialog import open_lot_editor_dialog
from ui.components.order_dialog import build_lot_order_signal, open_order_confirmation_dialog
from ui.components.responsive_cards import (
    build_latest_opinions_by_symbol,
    compute_lot_guidance_with_status,
    lookup_opinion_for_lot,
    render_lot_card,
)

logger = logging.getLogger(__name__)


_KST = ZoneInfo("Asia/Seoul")
_PRICE_REFRESH_INTERVAL = "60s"
_OFF_HOURS_RECHECK_INTERVAL = "5m"
_PENDING_DIALOG_KEY = "_dashboard_pending_dialog"
# {(market, symbol): {"price": float, "day_change": float|None, "day_change_pct": float|None, "fetched_at": datetime, "bucket": str}}
_PRICE_CACHE_KEY = "_dashboard_live_price_cache"
# Process-wide closed-market quote cache shared across sessions/users: {(market, symbol, bucket): quote_entry}
_CLOSED_QUOTE_CACHE: dict[tuple[str, str, str], dict] = {}
_CLOSED_QUOTE_LOCK = threading.Lock()
_CLOSED_QUOTE_MAX_ENTRIES = 1000
# Auto pending-order settlement piggybacks on the price fragment tick; throttled so full reruns
# (button clicks, tab switches) never re-query KIS inquire_ccnl more than once per interval.
_PENDING_AUTO_SYNC_KEY = "_dashboard_pending_auto_sync_at"
_PENDING_AUTO_SYNC_MIN_SECONDS = 55.0
_PENDING_AUTO_SYNC_ERROR_BACKOFF_SECONDS = 300.0
_ACTIVE_PENDING_STATUSES = {PendingOrderStatus.SUBMITTED, PendingOrderStatus.PARTIAL}


def _pending_snapshot(pending_orders: list) -> tuple:
    """Hashable view of the active pending orders shown in the '체결 대기' panel."""
    return tuple(
        sorted(
            (po.order_key, po.status.value, int(po.recorded_filled_qty or 0), bool(po.metadata.get("unconfirmed")))
            for po in pending_orders
            if po.status in _ACTIVE_PENDING_STATUSES
        )
    )


def _closed_market_bucket(market: str, now_dt: datetime | None = None) -> str:
    """
    Cache key bucket for off-hours closing quotes.
    KR distinguishes pre-open (<09:00), regular->after-hours gap (15:30~15:40), and post-close (>=20:00)
    so a 15:35 quote never shadows the final 20:00 after-hours close.
    """
    mkt = market.upper()
    now_local = market_now(mkt, dt=now_dt)
    t = now_local.time()
    if mkt == "KR":
        if t < time(9, 0):
            phase = "pre"
        elif t < time(15, 40):
            phase = "mid_gap"
        else:
            phase = "post"
    else:
        phase = "pre" if t < time(9, 30) else "post"
    return f"{now_local.strftime('%Y-%m-%d')}_{phase}"


@st.cache_data(ttl="10m", max_entries=200)
def _load_cached_ohlcv(_cache, market: str, symbol: str) -> pd.DataFrame:
    """Cache local OHLCV disk reads so 60s fragment reruns avoid repeated disk I/O."""
    return _cache.load_ohlcv(market, symbol)


@st.cache_data(ttl="1h", max_entries=500)
def _get_symbol_name_cached(_data_provider, symbol: str, market: str) -> str:
    return _data_provider.get_symbol_name(symbol, market)


def _extract_quote_info(quote: dict | None) -> tuple[float, float | None, float | None]:
    """Extract `(price, day_change, day_change_pct)` from a KIS/provider live quote dict."""
    if not quote:
        return 0.0, None, None
    price = float(quote.get("price", 0.0) or 0.0)
    if price <= 0:
        return 0.0, None, None

    prev_close = float(quote.get("prev_close", 0.0) or 0.0)
    raw_change = quote.get("day_change")
    raw_change_pct = quote.get("day_change_pct")

    day_change: float | None = float(raw_change) if raw_change is not None else None
    if day_change is None and prev_close > 0:
        day_change = price - prev_close

    day_change_pct: float | None = float(raw_change_pct) if raw_change_pct is not None else None
    if day_change_pct is None and day_change is not None:
        base = prev_close if prev_close > 0 else (price - day_change)
        if base > 0:
            day_change_pct = (day_change / base) * 100.0

    return price, day_change, day_change_pct

def render_dashboard(services: AppServices) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("대시보드", icon=":material/dashboard:", anchor=False)
        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            refresh_clicked = st.button(
                "새로고침",
                icon=":material/refresh:",
                help="Google Sheet 원장 캐시와 시세 캐시를 비우고 최신 데이터를 다시 불러옵니다.",
            )
            sync_clicked = st.button(
                "KIS 잔고 동기화",
                icon=":material/sync:",
                help="KIS 실제 잔고와 Sheet 원장을 대조하여 미등록 보유종목을 자동 감지합니다.",
            )
            add_clicked = st.button(
                "보유종목 수동 등록",
                icon=":material/add:",
                help="매수 히스토리가 없는 기존 보유 종목을 원장에 직접 등록합니다.",
            )

    if refresh_clicked:
        services.sheet.invalidate_cache()
        st.session_state.pop(_PRICE_CACHE_KEY, None)
        with _CLOSED_QUOTE_LOCK:
            _CLOSED_QUOTE_CACHE.clear()
        st.rerun()

    # Batch-fetch all 6 dashboard tabs in a single Sheets API call when uncached/expired
    try:
        services.sheet.prefetch_tabs(("Settings", "PendingOrders", "Lots", "Fills", "Algorithms", "Opinions"))
    except SheetQuotaError:
        st.error(
            "Google Sheets API 요청 한도(429)에 도달했습니다. 잠시 기다린 뒤 우측 상단 **새로고침**을 눌러 주세요.",
            icon=":material/error:",
        )
        st.stop()
    except Exception as exc:
        logger.warning("Dashboard batch prefetch skipped due to error: %s", exc)

    halt_settings = services.sheet.load_user_settings()
    if halt_settings.trading_halted:
        st.error(
            f"킬스위치 발동 중 — 신규 매수 및 자동 주문 차단 "
            f"(사유: {halt_settings.trading_halted_reason or '잔고 대사 불일치'}). 설정 화면에서 확인 후 해제하세요.",
            icon=":material/block:",
        )

    if sync_clicked:
        report = run_daily_reconciliation(
            services.ctx,
            services.sheet,
            services.kis,
            markets=("KR", "US"),
            notifier=services.notifier,
        )
        if report.skipped_reason:
            st.warning(report.skipped_reason, icon=":material/warning:")
        elif report.is_matched:
            st.success("KIS 잔고와 Google Sheet 보유 원장이 100% 일치합니다.", icon=":material/check_circle:")
        else:
            st.warning(
                f"{len(report.discrepancies)}건의 불일치가 감지되어 킬스위치가 발동되었습니다 "
                "(신규 매수·자동 주문 차단). 원장 확인 후 설정 화면에서 해제하세요.",
                icon=":material/warning:",
            )
            for d in report.discrepancies:
                sym_disp = services.data_provider.format_symbol_display(d.symbol, d.market)
                st.write(f"- **{sym_disp}** ({d.market}): KIS {d.kis_qty}주 vs Sheet {d.sheet_qty}주 → {d.action_taken}")

    if add_clicked:
        open_lot_editor_dialog(services, manual_lot=None)

    pending_orders = [
        po for po in services.sheet.load_pending_orders()
        if po.status in _ACTIVE_PENDING_STATUSES
    ]
    pending_snapshot = _pending_snapshot(pending_orders)
    if pending_orders:
        with st.container(border=True):
            p_l, p_r = st.columns([4, 1])
            p_l.markdown(f"**⏳ 체결 대기 / 미정산 주문 ({len(pending_orders)}건)** — 시세 갱신 주기마다 자동으로 체결을 확인하며, 버튼으로 즉시 확인할 수도 있습니다.")
            if p_r.button("🔄 체결 정산 확인", key="sync_pending_btn", type="primary", width="stretch"):
                order_svc = OrderService(services.ctx, services.sheet, services.kis, notifier=services.notifier)
                settled = order_svc.sync_pending_orders(markets=("KR", "US"))
                st.session_state[_PENDING_AUTO_SYNC_KEY] = (datetime.now(_KST), order_svc.last_sync_had_errors)
                if order_svc.last_sync_had_errors:
                    err_detail = " / ".join(order_svc.last_sync_errors[:2])
                    st.toast(f"⚠️ 체결 조회 오류: {err_detail}" if err_detail else "⚠️ 일부 체결 조회 중 오류가 발생했습니다.")
                elif settled:
                    st.toast(f"✅ {len(settled)}건의 체결이 원장에 반영되었습니다.")
                else:
                    st.toast("ℹ️ 아직 새로 체결 확인된 주문이 없습니다.")
                st.rerun()
            for po in pending_orders:
                sym_disp = services.data_provider.format_symbol_display(po.symbol, po.market)
                side_icon = "🟢 매수" if po.side == "BUY" else "🔴 매도"
                # limit_price is the submitted reference price (broker-determined for 장후시간외종가 / 최유리 / 최우선 types)
                price_disp = f"{po.limit_price:,.0f}원" if po.market.upper() == "KR" else f"${po.limit_price:,.2f}"
                unconfirmed_tag = " · ⚠️ **접수 결과 미확인(재주문 금지)**" if po.metadata.get("unconfirmed") else ""
                st.caption(
                    f"- {side_icon} **{sym_disp}** ({po.market}) · `{po.algo_id}`{unconfirmed_tag} · "
                    f"체결 {po.recorded_filled_qty}/{po.req_qty}주 · 주문 기준가 {price_disp} · "
                    f"주문번호 `{po.order_no}` ({po.order_date})"
                )

    lots = services.sheet.load_lots()
    fills = services.sheet.load_fills()
    algo_configs = services.sheet.load_algorithm_configs()
    user_settings = services.sheet.load_user_settings()
    try:
        opinions_map = build_latest_opinions_by_symbol(services.sheet.load_opinions())
    except Exception as exc:
        logger.warning("Dashboard opinions load skipped due to error: %s", exc)
        opinions_map = {}
    open_lots = [l for l in lots if l.status == LotStatus.OPEN and l.qty > 0]
    manual_lots = [l for l in open_lots if l.algo_id == "manual"]

    if manual_lots:
        st.warning(
            f"⚠️ 알고리즘이 지정되지 않은 기존 보유 종목(manual)이 **{len(manual_lots)}건** 있습니다. "
            "아래 카드의 **[알고리즘 연결]** 버튼을 눌러 담당 알고리즘과 초기 단계를 설정해 주세요."
        )

    # Overall summary (compact single-line badges — KRW/USD amounts are never summed together)
    kr_open = [l for l in open_lots if l.market.upper() == "KR"]
    us_open = [l for l in open_lots if l.market.upper() == "US"]
    with st.container(horizontal=True, gap="small"):
        st.badge(f"전체 보유 {len(open_lots)}건", icon=":material/inventory_2:", color="gray")
        st.badge(f"한국 주식 {len(kr_open)}건", color="blue")
        st.badge(f"미국 주식 {len(us_open)}건", color="violet")

    any_session_open = (
        is_market_regular_session_open("KR")
        or (kr_after_hours_phase() is not None)
        or is_market_regular_session_open("US")
    )
    render_price_fn = _render_live_price_section_polling if any_session_open else _render_live_price_section_static
    render_price_fn(
        services,
        lots,
        fills,
        kr_open,
        us_open,
        algo_configs,
        user_settings.global_hard_stop_loss_pct,
        pending_snapshot,
        opinions_map,
    )

    # Dialogs requested from inside the auto-refresh fragment are opened here, at app scope,
    # so the 1-minute fragment rerun does not close a dialog the user is working in.
    pending_dialog: Callable[[], None] | None = st.session_state.pop(_PENDING_DIALOG_KEY, None)
    if pending_dialog is not None:
        pending_dialog()


def _request_dialog(opener: Callable[[], None]) -> None:
    """Queue a dialog to open at app scope and trigger a full rerun (escapes the fragment)."""
    st.session_state[_PENDING_DIALOG_KEY] = opener
    st.rerun()


@st.fragment(run_every=_PRICE_REFRESH_INTERVAL)
def _render_live_price_section_polling(
    services: AppServices,
    lots: list,
    fills: list,
    kr_open: list,
    us_open: list,
    algo_configs: dict,
    global_hard_stop_loss_pct: float,
    pending_snapshot: tuple = (),
    opinions_map: dict | None = None,
) -> None:
    """Partial rerun every minute while at least one market is open; auto-switches back to 5m once all close."""
    if not (
        is_market_regular_session_open("KR")
        or (kr_after_hours_phase() is not None)
        or is_market_regular_session_open("US")
    ):
        st.rerun(scope="app")
    _auto_sync_pending_orders(services, pending_snapshot)
    _render_live_price_section_body(services, lots, fills, kr_open, us_open, algo_configs, global_hard_stop_loss_pct, opinions_map)


@st.fragment(run_every=_OFF_HOURS_RECHECK_INTERVAL)
def _render_live_price_section_static(
    services: AppServices,
    lots: list,
    fills: list,
    kr_open: list,
    us_open: list,
    algo_configs: dict,
    global_hard_stop_loss_pct: float,
    pending_snapshot: tuple = (),
    opinions_map: dict | None = None,
) -> None:
    """Slow-polling fragment when both markets are closed; auto-switches to 1m polling once a market opens."""
    if (
        is_market_regular_session_open("KR")
        or (kr_after_hours_phase() is not None)
        or is_market_regular_session_open("US")
    ):
        st.rerun(scope="app")
    _auto_sync_pending_orders(services, pending_snapshot)
    _render_live_price_section_body(services, lots, fills, kr_open, us_open, algo_configs, global_hard_stop_loss_pct, opinions_map)


def _auto_sync_pending_orders(services: AppServices, rendered_snapshot: tuple) -> None:
    """
    On each price-refresh tick, settle SUBMITTED/PARTIAL orders via KIS inquire_ccnl (throttled) and
    rerun the whole page when the '체결 대기' panel or the ledger it feeds has changed.
    The panel and the lot cards live outside this fragment, so a fragment-only rerun would leave them stale.
    When no pending orders are rendered, skip Sheets/KIS polling entirely (0 API calls while idle).
    """
    if not rendered_snapshot:
        return

    now = datetime.now(_KST)
    changed = False
    settled_count = 0
    last = st.session_state.get(_PENDING_AUTO_SYNC_KEY)
    last_at, last_had_errors = (last if isinstance(last, tuple) else (last, False))
    min_gap = _PENDING_AUTO_SYNC_ERROR_BACKOFF_SECONDS if last_had_errors else _PENDING_AUTO_SYNC_MIN_SECONDS
    if not isinstance(last_at, datetime) or (now - last_at).total_seconds() >= min_gap:
        try:
            order_svc = OrderService(services.ctx, services.sheet, services.kis, notifier=services.notifier)
            settled = order_svc.sync_pending_orders(markets=("KR", "US"))
            settled_count = len(settled)
            st.session_state[_PENDING_AUTO_SYNC_KEY] = (now, order_svc.last_sync_had_errors)
            if order_svc.last_sync_had_errors:
                logger.warning("Dashboard auto pending sync errors: %s", order_svc.last_sync_errors[:3])
        except Exception as exc:
            st.session_state[_PENDING_AUTO_SYNC_KEY] = (now, True)
            logger.warning("Dashboard auto pending sync failed: %s", exc)

    try:
        # Also picks up status changes written by the scheduler / another session (cache TTL bound).
        current_snapshot = _pending_snapshot(services.sheet.load_pending_orders())
        changed = current_snapshot != rendered_snapshot
    except Exception as exc:
        logger.warning("Dashboard pending snapshot reload failed: %s", exc)

    if settled_count or changed:
        if settled_count:
            st.toast(f"✅ {settled_count}건의 체결이 자동으로 원장에 반영되었습니다.")
        # Fills/Lots/PendingOrders may have changed (locally or by scheduler/another session):
        # drop cached tabs so the full rerun re-reads all ledger tabs consistently in one batch.
        services.sheet.invalidate_cache()
        st.rerun(scope="app")


def _render_live_price_section_body(
    services: AppServices,
    lots: list,
    fills: list,
    kr_open: list,
    us_open: list,
    algo_configs: dict,
    global_hard_stop_loss_pct: float,
    opinions_map: dict | None = None,
) -> None:
    """Refresh live quotes (in parallel when multiple symbols) and render the price-dependent sections."""
    # Fetch live quotes only while each market is trading (KR regular 09:00~15:30 + after-hours
    # 15:40~20:00 KST, US regular 09:30~16:00 ET, holidays excluded). Outside the session the last
    # closing quote is reused (and shared across sessions via _CLOSED_QUOTE_CACHE).
    now = datetime.now(_KST)
    session_open = {
        "KR": is_market_regular_session_open("KR") or kr_after_hours_phase() is not None,
        "US": is_market_regular_session_open("US"),
    }
    closed_buckets = {
        mkt: _closed_market_bucket(mkt) for mkt, is_open in session_open.items() if not is_open
    }
    price_cache: dict[tuple[str, str], dict] = st.session_state.setdefault(_PRICE_CACHE_KEY, {})
    live_quotes: dict[tuple[str, str], dict] = {}
    to_fetch: list[tuple[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()

    for lot in [*kr_open, *us_open]:
        key = (lot.market.upper(), lot.symbol)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        raw_cached = price_cache.get(key)
        cached = raw_cached if isinstance(raw_cached, dict) else None
        is_open = session_open.get(key[0], False)

        if not is_open:
            bucket = closed_buckets.get(key[0], "")
            if (
                cached is not None
                and float(cached.get("price", 0.0) or 0.0) > 0
                and cached.get("bucket") == bucket
            ):
                live_quotes[key] = cached
                continue
            with _CLOSED_QUOTE_LOCK:
                shared_entry = _CLOSED_QUOTE_CACHE.get((key[0], key[1], bucket))
            if shared_entry is not None and float(shared_entry.get("price", 0.0) or 0.0) > 0:
                price_cache[key] = shared_entry
                live_quotes[key] = shared_entry
                continue
        to_fetch.append(key)

    fetched_quotes: dict[tuple[str, str], dict | None] = {}
    if len(to_fetch) > 1:
        max_workers = min(6, len(to_fetch))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {
                pool.submit(services.data_provider.get_live_quote, sym, mkt): (mkt, sym)
                for mkt, sym in to_fetch
            }
            for fut in as_completed(fut_map):
                key = fut_map[fut]
                try:
                    fetched_quotes[key] = fut.result()
                except Exception as exc:
                    logger.warning("Dashboard parallel live quote failed for %s (%s): %s", key[1], key[0], exc)
                    fetched_quotes[key] = None
    elif len(to_fetch) == 1:
        mkt, sym = to_fetch[0]
        try:
            fetched_quotes[(mkt, sym)] = services.data_provider.get_live_quote(sym, market=mkt)
        except Exception as exc:
            logger.warning("Dashboard live quote failed for %s (%s): %s", sym, mkt, exc)
            fetched_quotes[(mkt, sym)] = None

    failed = 0
    for key in to_fetch:
        quote = fetched_quotes.get(key)
        price, day_change, day_change_pct = _extract_quote_info(quote)
        if price > 0:
            bucket = closed_buckets.get(key[0], "") if not session_open.get(key[0], False) else ""
            entry = {
                "price": price,
                "volume": quote.get("volume") if isinstance(quote, dict) else None,
                # Keep the day range so a post-close gap-fill bar is not a flat O=H=L=C candle.
                "open": quote.get("open") if isinstance(quote, dict) else None,
                "high": quote.get("high") if isinstance(quote, dict) else None,
                "low": quote.get("low") if isinstance(quote, dict) else None,
                "day_change": day_change,
                "day_change_pct": day_change_pct,
                "fetched_at": now,
                "bucket": bucket,
            }
            price_cache[key] = entry
            live_quotes[key] = entry
            if not session_open.get(key[0], False):
                with _CLOSED_QUOTE_LOCK:
                    if len(_CLOSED_QUOTE_CACHE) >= _CLOSED_QUOTE_MAX_ENTRIES:
                        _CLOSED_QUOTE_CACHE.clear()
                    _CLOSED_QUOTE_CACHE[(key[0], key[1], bucket)] = entry
        else:
            failed += 1
            raw_cached = price_cache.get(key)
            cached = raw_cached if isinstance(raw_cached, dict) else None
            if cached is not None:
                # Fallback to a previous fetch (possibly an intraday quote from before the close): show its
                # price, but flag it so guidance never stitches it as today's bar with its stale volume/range.
                live_quotes[key] = {**cached, "is_fallback": True}
            elif isinstance(raw_cached, tuple) and raw_cached:
                live_quotes[key] = {"price": float(raw_cached[0] or 0.0), "day_change": None, "day_change_pct": None}
            else:
                live_quotes[key] = {"price": 0.0, "day_change": None, "day_change_pct": None}

    def _market_status(mkt: str, flag: str, lots_in_market: list) -> str:
        times = []
        for l in lots_in_market:
            entry = price_cache.get((mkt, l.symbol))
            if isinstance(entry, dict) and isinstance(entry.get("fetched_at"), datetime):
                times.append(entry["fetched_at"])
            elif isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[1], datetime):
                times.append(entry[1])
        last = max(times).strftime("%m-%d %H:%M:%S") if times else "-"
        state = "장중 · 1분마다 갱신" if session_open[mkt] else "장 마감 · 조회 중지"
        return f"{flag} {last} ({state})"

    fail_note = f" · ⚠️ 시세 조회 실패 {failed}종목 (직전 시세 표시)" if failed else ""
    # Rendered inside the fragment: writing to a container created outside it raises
    # StreamlitInvalidLayoutContextError whenever the last full run stopped before reaching the fragment.
    st.caption(
        "🕒 마지막 시세 업데이트 (KST): "
        f"{_market_status('KR', '🇰🇷', kr_open)} · {_market_status('US', '🇺🇸', us_open)}{fail_note}"
    )

    tab_kr, tab_us = st.tabs(
        [f"🇰🇷 한국 주식 ({len(kr_open)})", f"🇺🇸 미국 주식 ({len(us_open)})"],
        on_change="rerun",
    )
    if tab_kr.open:
        with tab_kr:
            _render_market_section(services, "KR", lots, fills, kr_open, live_quotes, algo_configs, global_hard_stop_loss_pct, opinions_map)
    if tab_us.open:
        with tab_us:
            _render_market_section(services, "US", lots, fills, us_open, live_quotes, algo_configs, global_hard_stop_loss_pct, opinions_map)


def _render_market_section(
    services: AppServices,
    market: str,
    all_lots: list,
    fills: list,
    open_lots: list,
    live_quotes: dict[tuple[str, str], dict],
    algo_configs: dict,
    global_hard_stop_loss_pct: float,
    opinions_map: dict | None = None,
) -> None:
    is_kr = market == "KR"
    unit = "원" if is_kr else "USD"
    amt_fmt = "{:,.0f}" if is_kr else "{:,.2f}"
    pnl_fmt = "{:+,.0f}" if is_kr else "{:+,.2f}"

    lot_metrics_list = [(lot, recalculate_lot_from_fills(lot, fills)) for lot in open_lots]
    total_invested = sum(m.remaining_qty * m.avg_price for _, m in lot_metrics_list)
    total_eval = sum(
        (float(live_quotes.get((lot.market.upper(), lot.symbol), {}).get("price", 0.0) or 0.0) or m.avg_price) * m.remaining_qty
        for lot, m in lot_metrics_list
    )
    total_unrealized = total_eval - total_invested
    unrealized_pct = (total_unrealized / total_invested * 100.0) if total_invested > 0 else 0.0

    market_lots = [l for l in all_lots if l.market.upper() == market]
    perf_map = calculate_algorithm_performance(market_lots, fills)
    total_realized = sum(p.total_realized_pnl for p in perf_map.values())

    k1, k2, k3, k4 = st.columns(4, gap="small")
    k1.metric("보유 건수", f"{len(open_lots)}건", border=True, height="stretch")
    k2.metric(f"총 매입원금 ({unit})", amt_fmt.format(total_invested), border=True, height="stretch")
    if abs(unrealized_pct) < 1e-9:
        k3.metric(
            f"총 평가손익 ({unit})",
            pnl_fmt.format(total_unrealized),
            delta=0,
            delta_description="0.00%",
            border=True,
            height="stretch",
        )
    else:
        k3.metric(
            f"총 평가손익 ({unit})",
            pnl_fmt.format(total_unrealized),
            delta=f"{unrealized_pct:+.2f}%",
            border=True,
            height="stretch",
        )
    k4.metric(f"누적 실현손익 ({unit})", pnl_fmt.format(total_realized), border=True, height="stretch")

    st.subheader("보유 건 현황")
    if not lot_metrics_list:
        st.info(
            f"보유 중인 {'한국' if is_kr else '미국'} 주식이 없습니다. "
            "추천 페이지에서 매수하거나 상단 **[➕ 기존 보유종목 수동 등록]** 으로 기존 잔고를 추가해 보세요."
        )
    else:
        for lot, metrics in lot_metrics_list:
            q_info = live_quotes.get((lot.market.upper(), lot.symbol), {})
            curr_price = float(q_info.get("price", 0.0) or 0.0)
            day_change = q_info.get("day_change")
            day_change_pct = q_info.get("day_change_pct")
            cached_df = _load_cached_ohlcv(services.data_provider.cache, lot.market, lot.symbol)
            guidance, live_status = compute_lot_guidance_with_status(
                lot=lot,
                avg_price=metrics.avg_price,
                current_price=curr_price if curr_price > 0 else None,
                algo_configs=algo_configs,
                global_hard_stop_loss_pct=global_hard_stop_loss_pct,
                cached_df=cached_df,
                # Only a quote fetched for the current session/bucket may carry volume & day range into the
                # stitch; a fallback entry stays price-only (allowed intraday, rejected as a post-close close).
                live_quote=None if q_info.get("is_fallback") else q_info,
            )

            def _open_lot_order(target_lot, target_metrics=metrics, target_price=curr_price) -> None:
                sig = build_lot_order_signal(
                    lot=target_lot,
                    metrics=target_metrics,
                    current_price=target_price if target_price > 0 else None,
                    algo_configs=algo_configs,
                    global_hard_stop_loss_pct=global_hard_stop_loss_pct,
                )
                _request_dialog(
                    lambda: open_order_confirmation_dialog(
                        services,
                        sig,
                        allow_action_switch=True,
                        max_sell_qty=target_metrics.remaining_qty,
                    )
                )

            render_lot_card(
                lot=lot,
                metrics=metrics,
                current_price=curr_price if curr_price > 0 else None,
                day_change=day_change,
                day_change_pct=day_change_pct,
                on_map_click=lambda target_lot: _request_dialog(
                    lambda: open_lot_editor_dialog(services, manual_lot=target_lot)
                ),
                on_order_click=_open_lot_order,
                symbol_name=_get_symbol_name_cached(services.data_provider, lot.symbol, lot.market),
                guidance_items=guidance,
                live_status=live_status,
                opinion=lookup_opinion_for_lot(opinions_map, lot.market, lot.symbol),
            )

    with st.container(border=True):
        st.subheader("알고리즘별 성과 비교", anchor=False)
        if perf_map:
            perf_rows = [
                {
                    "알고리즘": p.algo_id,
                    "전체 운영 건": p.total_lots,
                    "보유 중": p.open_lots,
                    "청산 완료": p.closed_lots,
                    "승률(%)": p.win_rate_pct,
                    "평균 수익률(%)": p.avg_return_pct,
                    f"실현손익({unit})": p.total_realized_pnl,
                    "평균 보유일": p.avg_holding_days,
                    "MDD(%)": p.max_drawdown_pct,
                }
                for p in perf_map.values()
            ]
            st.dataframe(
                pd.DataFrame(perf_rows),
                hide_index=True,
                alt=f"{'한국' if is_kr else '미국'} 시장 알고리즘별 성과 비교표",
            )
        else:
            st.caption("아직 집계된 알고리즘 거래 이력이 없습니다.")
