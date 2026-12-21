"""Page 2: Today's Buy/Sell Recommendations (KR 3 algos + US Infinite Buying preview) (R3.1, R4.3, R13, R15)."""
from __future__ import annotations

import time
from typing import Callable

import streamlit as st

from core.algorithms import Market, USInfiniteBuyingAlgorithm, default_registry
from core.execution.runner import run_kr_screening, run_us_screening
from core.ledger.models import LotStatus
from core.watchlist import (
    is_watchlisted,
    load_watchlist_items,
    toggle_watchlist_item,
)
from ui.auth import AppServices
from ui.components.order_dialog import is_signal_consumed, open_order_confirmation_dialog
from ui.components.responsive_cards import render_signal_card
from ui.components.screening_report import render_screening_report
from ui.components.tooltips import build_algorithm_tooltip

DEFAULT_KR_WATCHLIST = "005930,000660,035420,005380,051910,035720,068270,105560,055550,012330"
DEFAULT_US_WATCHLIST = "AAPL,MSFT,NVDA,AMZN,GOOGL,META,TSLA,QQQ,SPY,SCHD"
DEFAULT_US_SYMBOLS = "TQQQ,SOXL"


@st.cache_data(ttl="1h", max_entries=500)
def _get_symbol_name_cached(_data_provider, symbol: str, market: str) -> str:
    return _data_provider.get_symbol_name(symbol, market)


def _parse_symbols(raw: str, *, upper: bool = False) -> list[str]:
    seen: set[str] = set()
    symbols: list[str] = []
    for token in raw.split(","):
        sym = token.strip()
        if upper:
            sym = sym.upper()
        if sym and sym not in seen:
            seen.add(sym)
            symbols.append(sym)
    return symbols


def _make_throttled_progress(
    progress_bar,
    min_interval_sec: float = 0.2,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[float, str], None]:
    """Throttle st.progress updates so high-count screening adds negligible UI overhead."""
    state = {"last_ts": 0.0, "last_stage": ""}

    def _cb(ratio: float, text: str) -> None:
        now = clock()
        stage = text[:3]
        if (
            ratio <= 0.0
            or ratio >= 1.0
            or stage != state["last_stage"]
            or (now - state["last_ts"]) >= min_interval_sec
        ):
            progress_bar.progress(max(0.0, min(1.0, float(ratio))), text=text)
            state["last_ts"] = now
            state["last_stage"] = stage

    return _cb


def _visible_result(result):
    """Hide recommendation cards already ordered (or found stale) in this session's screening result."""
    if not result:
        return result
    visible = {side: [s for s in result.get(side, []) if not is_signal_consumed(s)] for side in ("buy", "sell")}
    visible["notes"] = list(result.get("notes", []))
    visible["diagnostics"] = list(result.get("diagnostics", []))
    if "selected_algo_ids" in result:
        visible["selected_algo_ids"] = list(result.get("selected_algo_ids", []))
    if "fundamental_unavailable_note" in result:
        visible["fundamental_unavailable_note"] = result["fundamental_unavailable_note"]
    return visible


def _algo_checkbox_key(user_id: str, algo_id: str) -> str:
    return f"rec_algo_{user_id}_{algo_id}"


def _algo_save_failed_key(user_id: str, scope: str) -> str:
    return f"rec_algo_save_failed_{user_id}_{scope}"


def _handle_watch_toggle(services: AppServices, signal) -> None:
    """Toggle watchlist membership in the personal Watchlist sheet tab."""
    try:
        added, _wid = toggle_watchlist_item(
            services.sheet,
            symbol=signal.symbol,
            market=signal.market.value,
            algo_id=signal.algo_id,
            added_price=signal.price,
        )
        if added:
            st.toast(f"★ {signal.symbol} ({signal.algo_id}) 관심종목에 등록했습니다.")
        else:
            st.toast(f"☆ {signal.symbol} ({signal.algo_id}) 관심종목에서 해제했습니다.")
    except Exception as exc:
        st.error(f"⚠️ 관심종목을 개인 Sheet에 저장하지 못했습니다: {exc}")


def _try_save_setting(services: AppServices, key: str, value: str) -> bool:
    """Persist a single setting to the personal Sheet without crashing fragment rendering."""
    try:
        services.sheet.save_setting(key, value)
        return True
    except Exception as exc:
        st.error(f"⚠️ 종목 목록을 개인 Sheet에 저장하지 못했습니다 (잠시 후 다시 시도해 주세요): {exc}")
        return False


def _try_save_algorithm_states(services: AppServices, enabled_map: dict[str, bool]) -> bool:
    """Persist algorithm enabled states to the personal Sheet without crashing fragment rendering."""
    try:
        services.sheet.save_algorithm_enabled_states(enabled_map)
        return True
    except Exception as exc:
        st.error(f"⚠️ 알고리즘 선택을 개인 Sheet에 저장하지 못했습니다 (잠시 후 다시 시도해 주세요): {exc}")
        return False


class AlgoSelection:
    """Result of the algorithm selector for one rerun."""

    def __init__(self, selected_ids: list[str], current_map: dict[str, bool], saved_map: dict[str, bool],
                 save_result: bool | None, failed_key: str) -> None:
        self.selected_ids = selected_ids
        self.current_map = current_map
        self.saved_map = saved_map
        self.save_result = save_result  # None = no save attempted this rerun
        self.failed_key = failed_key

    @property
    def dirty(self) -> bool:
        return self.current_map != self.saved_map


def _save_selection(services: AppServices, sel: AlgoSelection) -> bool:
    """Save the selection (explicit save button). Reuses this rerun's auto-save result instead of saving twice."""
    if sel.save_result is not None:
        return sel.save_result
    if not sel.dirty:
        return True
    ok = _try_save_algorithm_states(services, sel.current_map)
    if ok:
        st.session_state.pop(sel.failed_key, None)
    else:
        st.session_state[sel.failed_key] = dict(sel.current_map)
    sel.save_result = ok
    return ok


def _report_save(services: AppServices, setting_key: str, symbols: list[str], sel: AlgoSelection, label: str) -> None:
    """Explicit '종목·알고리즘 저장' handler: always tries the watchlist, saves algorithms only when 1+ selected."""
    syms_ok = _try_save_setting(services, setting_key, ",".join(symbols))
    if not sel.selected_ids:
        if syms_ok:
            st.success(f"✅ {label} 스크리닝 종목({len(symbols)}개)이 개인 Sheet에 저장되었습니다.")
        st.warning("알고리즘이 선택되지 않아 알고리즘 설정은 저장하지 않았습니다.")
        return
    algos_ok = _save_selection(services, sel)
    if syms_ok and algos_ok:
        st.success(
            f"✅ {label} 스크리닝 종목({len(symbols)}개) 및 선택 알고리즘({len(sel.selected_ids)}개)이 개인 Sheet에 저장되었습니다."
        )
    elif syms_ok:
        st.success(f"✅ {label} 스크리닝 종목({len(symbols)}개)은 개인 Sheet에 저장되었습니다.")
    elif algos_ok:
        st.success(f"✅ 선택 알고리즘({len(sel.selected_ids)}개)은 개인 Sheet에 저장되었습니다.")


def _render_algorithm_selector(services: AppServices, algos: list, scope: str) -> AlgoSelection:
    """
    Render multi-select checkboxes for screening algorithms and auto-persist changes to the personal Sheet.
    A failed auto-save is not retried on later reruns until the selection changes (avoids hammering a
    throttled Sheets API); the explicit save button always retries.
    """
    failed_key = _algo_save_failed_key(services.ctx.user_id, scope)
    if not algos:
        return AlgoSelection([], {}, {}, None, failed_key)

    algo_cfgs = services.sheet.load_algorithm_configs()
    saved_map: dict[str, bool] = {
        algo.id: bool(algo_cfgs.get(algo.id, {}).get("enabled", True))
        for algo in algos
    }

    st.caption(
        "매수 추천 알고리즘 선택 (복수 선택 가능 · 1개 이상 선택 시 개인 Sheet에 자동 저장 · "
        "설정 페이지의 '알고리즘 활성화'와 연동 · 보유 종목 매도 점검은 항상 유지)"
    )
    cols = st.columns(len(algos))
    current_map: dict[str, bool] = {}
    for col, algo in zip(cols, algos):
        checked = col.checkbox(
            algo.name,
            value=saved_map[algo.id],
            key=_algo_checkbox_key(services.ctx.user_id, algo.id),
            help=build_algorithm_tooltip(algo),
        )
        current_map[algo.id] = bool(checked)

    selected_ids = [algo.id for algo in algos if current_map[algo.id]]
    sel = AlgoSelection(selected_ids, current_map, saved_map, None, failed_key)

    if not sel.dirty:
        st.session_state.pop(failed_key, None)
    elif selected_ids:
        if st.session_state.get(failed_key) == current_map:
            st.caption("⚠️ 이 알고리즘 선택은 아직 저장되지 않았습니다. '💾 종목·알고리즘 저장'으로 다시 시도할 수 있습니다.")
        else:
            _save_selection(services, sel)

    if not selected_ids:
        if any(saved_map.values()):
            st.warning(
                "매수 추천에 사용할 알고리즘을 1개 이상 선택해 주세요. "
                "(모두 해제된 상태는 저장되지 않으며, 새로고침 시 이전 저장 상태로 복원됩니다.)"
            )
        else:
            st.warning(
                "모든 알고리즘이 비활성 상태입니다. 매수 추천에 사용할 알고리즘을 1개 이상 선택해 주세요."
            )

    return sel


@st.fragment
def _render_kr_screening_tab(services: AppServices) -> None:
    st.caption(
        "1단계에서 FinanceDataReader + 로컬 증분 캐시로 고속 스크리닝(KIS API 0회) 후, "
        "2단계에서 최종 후보 및 보유 종목만 KIS 실시간 현재가를 결합합니다. "
        "선택한 알고리즘으로만 매수 추천을 수행하며, 여러 알고리즘이 같은 종목을 추천하면 각각 별도 행으로 표시됩니다."
    )

    # Multi-select KR screening algorithms with auto-generated tooltips (R3.2), persisted per user
    kr_algos = default_registry.list_all(market=Market.KR)
    kr_sel = _render_algorithm_selector(services, kr_algos, "kr")
    selected_kr_algos = kr_sel.selected_ids

    raw_settings = services.sheet.load_raw_settings()
    saved_kr_syms = raw_settings.get("kr_watchlist", DEFAULT_KR_WATCHLIST)
    watchlist_input = st.text_input(
        "스크리닝 대상 국내 종목코드 (쉼표 구분)",
        value=saved_kr_syms,
        help="KOSPI/KOSDAQ 6자리 종목코드를 쉼표로 구분하여 입력합니다. 저장하거나 스크리닝 실행 시 개인 Sheet에 저장됩니다.",
    )

    btn_kr_run, btn_kr_save = st.columns([2, 1])
    run_kr_clicked = btn_kr_run.button(
        "🔍 국내 추천 스크리닝 실행",
        type="primary",
        width="stretch",
        disabled=not selected_kr_algos,
    )
    save_kr_clicked = btn_kr_save.button("💾 종목·알고리즘 저장", key="save_kr_scr_btn", width="stretch")

    if save_kr_clicked:
        symbols = _parse_symbols(watchlist_input)
        if not symbols:
            st.warning("종목코드를 1개 이상 입력해 주세요.")
        else:
            _report_save(services, "kr_watchlist", symbols, kr_sel, "국내")

    if run_kr_clicked:
        symbols = _parse_symbols(watchlist_input)
        if not symbols:
            st.warning("종목코드를 1개 이상 입력해 주세요.")
        elif not selected_kr_algos:
            st.warning("매수 추천에 사용할 알고리즘을 1개 이상 선택해 주세요.")
        else:
            normalized_kr = ",".join(symbols)
            if normalized_kr != saved_kr_syms:
                _try_save_setting(services, "kr_watchlist", normalized_kr)
            # Algorithm selection is auto-saved by the selector in this same rerun; no second save here
            progress_slot = st.empty()
            progress_bar = progress_slot.progress(
                0.0, text=f"1/3 단계 · 주가 데이터 로드 준비 중 (0/{len(symbols)}종목)"
            )
            try:
                result = run_kr_screening(
                    ctx=services.ctx,
                    sheet_manager=services.sheet,
                    data_provider=services.data_provider,
                    universe_symbols=symbols,
                    include_live_quotes_for_candidates=True,
                    selected_algo_ids=selected_kr_algos,
                    progress_callback=_make_throttled_progress(progress_bar),
                )
            finally:
                progress_slot.empty()
            st.session_state["kr_screening_result"] = result

    result = _visible_result(st.session_state.get("kr_screening_result"))
    if result:
        if (
            selected_kr_algos
            and "selected_algo_ids" in result
            and set(result["selected_algo_ids"]) != set(selected_kr_algos)
        ):
            st.info("ℹ️ 선택한 알고리즘이 변경되었습니다. 변경된 조합으로 결과를 보려면 국내 추천 스크리닝을 다시 실행하세요.")
        fund_note = result.get("fundamental_unavailable_note")
        fund_now_connected = getattr(services.data_provider, "fundamental_provider", None) is not None
        for note in result.get("notes", []):
            if fund_note and note == fund_note and fund_now_connected:
                # Stored result predates the fundamentals connection -> only this note is stale, ask for a fresh run
                st.info("ℹ️ 재무 데이터(네이버 금융)가 연결되었습니다. 3증 필터를 적용하려면 국내 추천 스크리닝을 다시 실행하세요.")
            else:
                st.warning(f"⚠️ {note}")
        st.subheader(f"🔴 매도 / 청산 제안 ({len(result['sell'])}건)")
        if not result["sell"]:
            st.caption("현재 청산 조건에 도달한 보유 건이 없습니다.")
        for idx, sig in enumerate(result["sell"]):
            render_signal_card(
                sig,
                idx,
                on_order_click=lambda s: open_order_confirmation_dialog(services, s),
                symbol_name=_get_symbol_name_cached(services.data_provider, sig.symbol, sig.market.value),
            )

        st.subheader(f"🟢 신규 / 추가 매수 제안 ({len(result['buy'])}건)")
        if not result["buy"]:
            st.caption("현재 진입 조건을 충족한 종목이 없습니다.")
        kr_watchlist_items = load_watchlist_items(services.sheet) if result["buy"] else []
        for idx, sig in enumerate(result["buy"]):
            render_signal_card(
                sig,
                idx + 1000,
                on_order_click=lambda s: open_order_confirmation_dialog(services, s),
                symbol_name=_get_symbol_name_cached(services.data_provider, sig.symbol, sig.market.value),
                is_watchlisted=is_watchlisted(kr_watchlist_items, sig.market.value, sig.symbol, sig.algo_id),
                on_watch_click=lambda s: _handle_watch_toggle(services, s),
            )

        st.divider()
        render_screening_report(
            result.get("diagnostics", []),
            "KR",
            services.data_provider.format_symbol_display,
            key_prefix="kr",
            data_provider=services.data_provider,
            sheet=services.sheet,
        )


@st.fragment
def _render_us_screening_tab(services: AppServices) -> None:
    st.caption(
        "1단계에서 FinanceDataReader + 로컬 증분 캐시로 미국 주식/ETF를 고속 스크리닝(KIS API 0회) 후, "
        "2단계에서 최종 후보 및 보유 종목만 KIS 실시간 현재가를 결합합니다. "
        "선택한 알고리즘으로만 매수 추천을 수행하며, 여러 알고리즘이 같은 종목을 추천하면 각각 별도 행으로 표시됩니다."
    )

    us_screen_algos = [
        a for a in default_registry.list_all(market=Market.US)
        if a.id != "us_infinite_buying"
    ]
    us_sel = _render_algorithm_selector(services, us_screen_algos, "us")
    selected_us_algos = us_sel.selected_ids

    raw_settings = services.sheet.load_raw_settings()
    saved_us_watchlist = raw_settings.get("us_watchlist", DEFAULT_US_WATCHLIST)
    us_watchlist_input = st.text_input(
        "스크리닝 대상 미국 티커 (쉼표 구분)",
        value=saved_us_watchlist,
        help="미국 주식/ETF 티커를 쉼표로 구분하여 입력합니다. 저장하거나 스크리닝 실행 시 개인 Sheet에 저장됩니다.",
    )

    btn_us_scr_run, btn_us_scr_save = st.columns([2, 1])
    run_us_scr_clicked = btn_us_scr_run.button(
        "🔍 미국 추천 스크리닝 실행",
        type="primary",
        width="stretch",
        disabled=not selected_us_algos,
    )
    save_us_scr_clicked = btn_us_scr_save.button("💾 종목·알고리즘 저장", key="save_us_scr_btn", width="stretch")

    if save_us_scr_clicked:
        us_watch_syms = _parse_symbols(us_watchlist_input, upper=True)
        if not us_watch_syms:
            st.warning("미국 티커를 1개 이상 입력해 주세요.")
        else:
            _report_save(services, "us_watchlist", us_watch_syms, us_sel, "미국")

    if run_us_scr_clicked:
        us_watch_syms = _parse_symbols(us_watchlist_input, upper=True)
        if not us_watch_syms:
            st.warning("미국 티커를 1개 이상 입력해 주세요.")
        elif not selected_us_algos:
            st.warning("매수 추천에 사용할 알고리즘을 1개 이상 선택해 주세요.")
        else:
            normalized_us_watch = ",".join(us_watch_syms)
            if normalized_us_watch != saved_us_watchlist:
                _try_save_setting(services, "us_watchlist", normalized_us_watch)
            # Algorithm selection is auto-saved by the selector in this same rerun; no second save here
            progress_slot = st.empty()
            progress_bar = progress_slot.progress(
                0.0, text=f"1/3 단계 · 주가 데이터 로드 준비 중 (0/{len(us_watch_syms)}종목)"
            )
            try:
                us_result = run_us_screening(
                    ctx=services.ctx,
                    sheet_manager=services.sheet,
                    data_provider=services.data_provider,
                    universe_symbols=us_watch_syms,
                    include_live_quotes_for_candidates=True,
                    selected_algo_ids=selected_us_algos,
                    progress_callback=_make_throttled_progress(progress_bar),
                )
            finally:
                progress_slot.empty()
            st.session_state["us_screening_result"] = us_result

    us_result = _visible_result(st.session_state.get("us_screening_result"))
    if us_result:
        if (
            selected_us_algos
            and "selected_algo_ids" in us_result
            and set(us_result["selected_algo_ids"]) != set(selected_us_algos)
        ):
            st.info("ℹ️ 선택한 알고리즘이 변경되었습니다. 변경된 조합으로 결과를 보려면 미국 추천 스크리닝을 다시 실행하세요.")
        for note in us_result.get("notes", []):
            st.warning(f"⚠️ {note}")
        st.subheader(f"🔴 미국 매도 / 청산 제안 ({len(us_result['sell'])}건)")
        if not us_result["sell"]:
            st.caption("현재 청산 조건에 도달한 미국 보유 건이 없습니다.")
        for idx, sig in enumerate(us_result["sell"]):
            render_signal_card(
                sig,
                idx + 3000,
                on_order_click=lambda s: open_order_confirmation_dialog(services, s),
                symbol_name=_get_symbol_name_cached(services.data_provider, sig.symbol, sig.market.value),
            )

        st.subheader(f"🟢 미국 신규 / 추가 매수 제안 ({len(us_result['buy'])}건)")
        if not us_result["buy"]:
            st.caption("현재 진입 조건을 충족한 미국 종목이 없습니다.")
        us_watchlist_items = load_watchlist_items(services.sheet) if us_result["buy"] else []
        for idx, sig in enumerate(us_result["buy"]):
            render_signal_card(
                sig,
                idx + 4000,
                on_order_click=lambda s: open_order_confirmation_dialog(services, s),
                symbol_name=_get_symbol_name_cached(services.data_provider, sig.symbol, sig.market.value),
                is_watchlisted=is_watchlisted(us_watchlist_items, sig.market.value, sig.symbol, sig.algo_id),
                on_watch_click=lambda s: _handle_watch_toggle(services, s),
            )

        st.divider()
        render_screening_report(
            us_result.get("diagnostics", []),
            "US",
            services.data_provider.format_symbol_display,
            key_prefix="us",
            data_provider=services.data_provider,
            sheet=services.sheet,
        )


@st.fragment
def _render_us_infinite_tab(services: AppServices) -> None:
    us_algo = default_registry.require("us_infinite_buying")
    assert isinstance(us_algo, USInfiniteBuyingAlgorithm)
    st.markdown(f"**{us_algo.name}** ⓘ", help=build_algorithm_tooltip(us_algo))
    st.caption("미국 무한매수 자동매매는 GitHub Actions에서 스케줄 실행되며, 아래에서 당일 예상 LOC/지정가 주문을 미리 확인하거나 수동 실행할 수 있습니다.")

    raw_settings = services.sheet.load_raw_settings()
    saved_us_syms = raw_settings.get("us_infinite_symbols", DEFAULT_US_SYMBOLS)
    us_syms_str = st.text_input(
        "미국 무한매수 대상 티커 (쉼표 구분)",
        value=saved_us_syms,
        help="미국 티커를 쉼표로 구분하여 입력합니다. 저장하거나 미리보기 실행 시 개인 Sheet에 저장됩니다.",
    )

    btn_us_run, btn_us_save = st.columns([2, 1])
    run_us_clicked = btn_us_run.button("🔎 미국 당일 LOC/익절 주문 미리보기", type="primary", width="stretch")
    save_us_clicked = btn_us_save.button("💾 티커 목록 저장", width="stretch")

    if save_us_clicked:
        us_syms = _parse_symbols(us_syms_str, upper=True)
        if not us_syms:
            st.warning("티커를 1개 이상 입력해 주세요.")
        else:
            if _try_save_setting(services, "us_infinite_symbols", ",".join(us_syms)):
                st.success(f"✅ 미국 무한매수 티커({len(us_syms)}개)가 개인 Sheet에 저장되었습니다.")

    if run_us_clicked:
        us_syms = _parse_symbols(us_syms_str, upper=True)
        if not us_syms:
            st.warning("티커를 1개 이상 입력해 주세요.")
        else:
            normalized_us = ",".join(us_syms)
            if normalized_us != saved_us_syms:
                _try_save_setting(services, "us_infinite_symbols", normalized_us)
            open_us_lots = {
                l.symbol.upper(): l
                for l in services.sheet.load_lots()
                if l.status == LotStatus.OPEN and l.qty > 0 and l.market == "US" and l.algo_id == us_algo.id
            }
            algo_cfgs = services.sheet.load_algorithm_configs()
            params = algo_cfgs.get(us_algo.id, {}).get("params", {})

            us_signals = []
            from core.market_calendar import market_now

            us_session_date = market_now("US").strftime("%Y-%m-%d")
            for sym in us_syms:
                df = services.data_provider.get_daily_ohlcv(sym, market="US", lookback_days=60, include_live_quote=True)
                if not df.empty:
                    us_signals.extend(
                        us_algo.generate_daily_signals(
                            sym,
                            df,
                            lot=open_us_lots.get(sym),
                            params=params,
                            extra={"session_date": us_session_date},
                        )
                    )
            st.session_state["us_preview_signals"] = us_signals

    for idx, sig in enumerate(st.session_state.get("us_preview_signals", [])):
        render_signal_card(
            sig,
            idx + 2000,
            on_order_click=lambda s: open_order_confirmation_dialog(services, s),
            symbol_name=_get_symbol_name_cached(services.data_provider, sig.symbol, sig.market.value),
        )


def render_recommendations(services: AppServices) -> None:
    st.title("🎯 오늘의 추천 (매수 / 매도)")

    tab_kr, tab_us_screen, tab_us_inf = st.tabs(
        [
            "🇰🇷 국내 주식 추천 (월간추세 · 컵앤핸들 · 후지모토 1:2:6)",
            "🇺🇸 미국 주식 추천 (월간추세 · 컵앤핸들 · 후지모토 1:2:6)",
            "🇺🇸 미국 무한매수 현황",
        ],
        on_change="rerun",
    )

    if tab_kr.open:
        with tab_kr:
            _render_kr_screening_tab(services)
    if tab_us_screen.open:
        with tab_us_screen:
            _render_us_screening_tab(services)
    if tab_us_inf.open:
        with tab_us_inf:
            _render_us_infinite_tab(services)
