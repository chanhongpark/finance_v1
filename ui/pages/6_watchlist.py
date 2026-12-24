"""Page 6: Watchlist — on-demand 10-trading-day recommendation change tracker (KR & US, excluding US Infinite Buying)."""
from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.algorithms import Condition, Market, PriceType, Signal, SignalAction, default_registry
from core.indicators import calculate_technical_indicators, resample_to_monthly
from core.watchlist import (
    DailyRecommendationPoint,
    WATCHLIST_LOOKBACK_DAYS,
    WATCHLIST_REPLAY_DAYS,
    load_watchlist_items,
    replay_last_n_days,
    summarize_change,
)
from ui.auth import AppServices
from ui.components.order_dialog import render_order_confirmation_body, round_to_tick
from ui.components.screening_report import (
    build_screening_daily_chart,
    build_screening_monthly_chart,
)

_SMC_ALGO_IDS = {"kr_smc", "us_smc"}
_CUP_ALGO_IDS = {"kr_cup_and_handle", "us_cup_and_handle"}
_FUJIMOTO_ALGO_IDS = {"kr_fujimoto_126", "us_fujimoto_126"}
_MONTHLY_ALGO_IDS = {"kr_monthly_trend", "us_monthly_trend"}


def _extract_algo_pattern(algo_id: str, sym: str, ohlcv_df: pd.DataFrame, algo_params: Dict[str, Any] | None, diag_key: str) -> Dict[str, Any] | None:
    algo = default_registry.get(algo_id)
    if algo is None:
        return None
    diag: Dict[str, Any] = {}
    try:
        algo.evaluate_entry(sym, ohlcv_df, params=algo_params, extra={"diagnostics": diag})
    except Exception:
        return None
    raw = diag.get(diag_key)
    return raw if isinstance(raw, dict) else None


@st.cache_data(ttl="1h", max_entries=500)
def _get_symbol_name_cached(_data_provider, symbol: str, market: str) -> str:
    try:
        return _data_provider.get_symbol_name(symbol, market)
    except Exception:
        return symbol


@st.cache_data(ttl="1h", max_entries=200)
def _load_ohlcv_cached(_data_provider, symbol: str, market: str) -> pd.DataFrame:
    try:
        df = _data_provider.get_daily_ohlcv(
            symbol,
            market=market,
            lookback_days=WATCHLIST_LOOKBACK_DAYS,
            include_live_quote=False,
        )
        return df if df is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl="1h", max_entries=200)
def _compute_replay_cached(
    _data_provider,
    symbol: str,
    market: str,
    algo_id: str,
    params_json: str,
    n_days: int = WATCHLIST_REPLAY_DAYS,
) -> List[DailyRecommendationPoint]:
    algo = default_registry.get(algo_id)
    if algo is None:
        return []
    df = _load_ohlcv_cached(_data_provider, symbol, market)
    if df.empty:
        return []
    params = json.loads(params_json) if params_json else {}
    return replay_last_n_days(algo, symbol, df, params=params, n_days=n_days)


def _fmt_price(val: float | None, market: str) -> str:
    if val is None or val <= 0:
        return "-"
    return f"{val:,.0f}원" if market.upper() == "KR" else f"${val:,.2f}"


def _build_replay_chart(points: List[DailyRecommendationPoint], market: str, title: str) -> go.Figure:
    dates = [p.date for p in points]
    closes = [p.close for p in points]
    scores = [p.score if p.has_signal else 0.0 for p in points]
    sig_dates = [p.date for p in points if p.has_signal]
    sig_closes = [p.close for p in points if p.has_signal]
    sig_texts = [f"{p.date}<br>점수: {p.score:.0f}<br>제시가: {_fmt_price(p.price, market)}" for p in points if p.has_signal]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.68, 0.32],
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=closes,
            mode="lines+markers",
            name="종가",
            line=dict(color="#3b82f6", width=2),
            marker=dict(size=6),
        ),
        row=1,
        col=1,
    )
    if sig_dates:
        fig.add_trace(
            go.Scatter(
                x=sig_dates,
                y=sig_closes,
                mode="markers",
                name="매수 추천일",
                text=sig_texts,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(color="#16a34a", size=12, symbol="triangle-up", line=dict(color="#ffffff", width=1)),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Bar(
            x=dates,
            y=scores,
            name="추천 점수",
            marker_color=["#16a34a" if p.has_signal else "#e5e7eb" for p in points],
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="종가", row=1, col=1)
    fig.update_yaxes(title_text="점수", range=[0, 105], row=2, col=1)
    fig.update_layout(
        title=title,
        height=420,
        margin=dict(l=12, r=12, t=40, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def _build_watchlist_buy_signal(
    item: Dict[str, Any],
    points: List[DailyRecommendationPoint],
    summary: Dict[str, Any],
) -> Signal:
    mkt = str(item["market"] or "KR").upper()
    market_enum = Market.US if mkt == "US" else Market.KR
    algo_id = str(item["algo_id"] or "")
    algo = default_registry.get(algo_id)
    algo_version = algo.version if algo is not None else "1.0.0"

    latest = points[-1] if points else None
    raw_price = 0.0
    if latest is not None and latest.has_signal and latest.price > 0:
        raw_price = float(latest.price)
    elif summary.get("latest_close"):
        raw_price = float(summary["latest_close"])
    elif latest is not None and latest.close > 0:
        raw_price = float(latest.close)
    ref_price = round_to_tick(raw_price, mkt) if raw_price > 0 else 0.0

    conditions: List[Condition] = []
    if latest is not None and latest.has_signal and latest.conditions:
        for c in latest.conditions:
            if isinstance(c, dict) and c.get("name"):
                conditions.append(
                    Condition(
                        name=str(c.get("name", "")),
                        value=c.get("value"),
                        threshold=c.get("threshold"),
                        op=str(c.get("op", "")),
                        passed=bool(c.get("passed", False)),
                        desc=str(c.get("desc", "")),
                    )
                )

    if latest is not None and latest.has_signal and latest.reason_text:
        reason_text = latest.reason_text
    else:
        reason_text = f"관심종목 상세에서 직접 매수 ({summary.get('label', '-')})"

    stable_ts = (
        latest.date
        if latest is not None and latest.date
        else (str(item.get("added_at") or "").strip() or "watchlist")
    )

    return Signal(
        action=SignalAction.BUY,
        algo_id=algo_id,
        algo_version=algo_version,
        symbol=str(item["symbol"]),
        market=market_enum,
        price_type=PriceType.LIMIT,
        price=ref_price,
        qty=1,
        conditions=conditions,
        score=float(summary.get("latest_score") or 0.0),
        reason_text=reason_text,
        ts=stable_ts,
    )


def _render_detail(
    item: Dict[str, Any],
    name: str,
    points: List[DailyRecommendationPoint],
    summary: Dict[str, Any],
    data_provider: Any = None,
    algo_params: Dict[str, Any] | None = None,
    sheet: Any = None,
    services: AppServices | None = None,
) -> None:
    mkt = item["market"]
    sym = item["symbol"]
    algo_id = item["algo_id"]
    wid = item["watch_id"]
    title = f"{name} ({sym})" if name and name != sym else sym

    show_buy = services is not None and bool(points)
    buy_open_key = f"wl_buy_open_{wid}"
    if sheet is not None or show_buy:
        if sheet is not None and show_buy:
            h_col, buy_col, del_col = st.columns([3.2, 1, 1.2], vertical_alignment="center")
        else:
            h_col, action_col = st.columns([4, 1], vertical_alignment="center")
            buy_col = action_col if show_buy else None
            del_col = action_col if sheet is not None else None
        h_col.subheader(f"📈 {title} · `{algo_id}` 최근 {len(points)}거래일 변화")
        if buy_col is not None:
            is_buy_open = bool(st.session_state.get(buy_open_key, False))
            btn_label = "매수 닫기" if is_buy_open else "🟢 매수 진행"
            if buy_col.button(
                btn_label,
                type="secondary" if is_buy_open else "primary",
                key=f"wl_buy_{wid}",
                width="stretch",
            ):
                st.session_state[buy_open_key] = not is_buy_open
                st.rerun(scope="fragment")
        if del_col is not None and del_col.button(
            "🗑️ 관심종목 해제",
            key=f"wl_del_{wid}",
            width="stretch",
        ):
            st.session_state.pop(buy_open_key, None)
            sheet.remove_watchlist_item(wid)
            st.toast("관심종목에서 해제했습니다.")
            st.rerun()
    else:
        st.subheader(f"📈 {title} · `{algo_id}` 최근 {len(points)}거래일 변화")

    if show_buy and st.session_state.get(buy_open_key, False):
        with st.container(border=True):
            st.markdown("##### 🟢 바로 매수 주문")

            def _close_inline_buy() -> None:
                st.session_state.pop(buy_open_key, None)
                st.rerun(scope="fragment")

            render_order_confirmation_body(
                services,
                _build_watchlist_buy_signal(item, points, summary),
                show_evidence_chart=False,
                on_cancel=_close_inline_buy,
                on_complete=lambda _o: st.session_state.pop(buy_open_key, None),
                key_prefix=f"wl_{wid}_",
            )
    if not points:
        st.info("일봉 데이터를 불러오지 못해 추이를 표시할 수 없습니다.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("최근 변화", summary["label"])
    close_delta = f"{summary['close_pct']:+.2f}%" if summary["close_pct"] is not None else None
    m2.metric("최근 종가", _fmt_price(summary["latest_close"], mkt), close_delta)
    score_txt = f"{summary['latest_score']:.0f}" if summary["latest_score"] is not None else "-"
    score_delta = f"{summary['score_delta']:+.0f}" if summary["score_delta"] is not None else None
    m3.metric("추천 점수", score_txt, score_delta)
    m4.metric("10일 중 추천일", f"{summary['signal_days']} / {len(points)}일")

    sma_period = int((algo_params or {}).get("sma_period", (algo_params or {}).get("monthly_sma_period", 10)) or 10)
    is_monthly_algo = algo_id in _MONTHLY_ALGO_IDS
    if algo_id in _SMC_ALGO_IDS:
        daily_tab_label = "🧲 일봉 · SMC 패턴 (OB · FVG · CHoCH)"
    elif algo_id in _CUP_ALGO_IDS:
        daily_tab_label = "☕ 일봉 · 컵앤핸들 패턴"
    elif algo_id in _FUJIMOTO_ALGO_IDS:
        daily_tab_label = "📊 일봉 · 후지모토 126 (일목 · RSI · MACD)"
    else:
        daily_tab_label = "📈 일봉 · 기술지표 (MA · 일목 · RSI · MACD)"
    monthly_tab_label = f"🗓️ 월봉 · SMA({sma_period}) 추세"

    if is_monthly_algo:
        tab_replay, tab_monthly, tab_daily = st.tabs(
            ["📅 10거래일 추천 변화", monthly_tab_label, daily_tab_label],
            on_change="rerun",
        )
    else:
        tab_replay, tab_daily, tab_monthly = st.tabs(
            ["📅 10거래일 추천 변화", daily_tab_label, monthly_tab_label],
            on_change="rerun",
        )

    if tab_replay.open:
        with tab_replay:
            st.plotly_chart(_build_replay_chart(points, mkt, f"{title} 종가 & 추천 점수"), width="stretch")

    if tab_daily.open or tab_monthly.open:
        ohlcv_df = _load_ohlcv_cached(data_provider, sym, mkt) if data_provider is not None else pd.DataFrame()
        if tab_daily.open:
            with tab_daily:
                if ohlcv_df.empty:
                    st.caption("일봉 기술지표 차트를 표시할 데이터가 없습니다.")
                else:
                    smc_pat = None
                    cup_pat = None
                    if algo_id in _SMC_ALGO_IDS:
                        raw_pat = _extract_algo_pattern(algo_id, sym, ohlcv_df, algo_params, "smc_pattern")
                        if raw_pat and raw_pat.get("sweep_date") and raw_pat.get("choch_date"):
                            smc_pat = raw_pat
                        if smc_pat is not None:
                            smc_parts: List[str] = [
                                f"진입가 **{_fmt_price(smc_pat.get('entry_price'), mkt)}**",
                                f"목표가 **{_fmt_price(smc_pat.get('target_price'), mkt)}**",
                                f"손절가 **{_fmt_price(smc_pat.get('stop_loss_price'), mkt)}**",
                                f"스윕 **{_fmt_price(smc_pat.get('sweep_low'), mkt)}** ({smc_pat.get('sweep_date')})",
                                f"CHoCH **{_fmt_price(smc_pat.get('choch_level'), mkt)}** ({smc_pat.get('choch_date')})",
                                f"R:R **{smc_pat.get('rr_ratio')}**",
                            ]
                            htf_label = smc_pat.get("htf_bos_label")
                            if htf_label:
                                smc_parts.append(f"주봉BOS **{htf_label}**")
                            st.caption("🧲 SMC 주요 값: " + " · ".join(smc_parts))
                        else:
                            st.caption("🧲 현재 일봉 기준으로 유효한 SMC 패턴이 검출되지 않았습니다.")
                    elif algo_id in _CUP_ALGO_IDS:
                        raw_pat = _extract_algo_pattern(algo_id, sym, ohlcv_df, algo_params, "cup_pattern")
                        if raw_pat and raw_pat.get("p1_date") and raw_pat.get("p2_date"):
                            cup_pat = raw_pat
                        if cup_pat is not None:
                            cup_parts: List[str] = [
                                f"피봇 **{_fmt_price(cup_pat.get('pivot_price'), mkt)}**",
                                f"목표가 **{_fmt_price(cup_pat.get('target_price'), mkt)}**",
                                f"손절가 **{_fmt_price(cup_pat.get('stop_loss_price'), mkt)}**",
                                f"좌측고점 **{_fmt_price(cup_pat.get('p1_price'), mkt)}** ({cup_pat.get('p1_date')})",
                                f"컵바닥 **{_fmt_price(cup_pat.get('cup_low_price'), mkt)}** ({cup_pat.get('cup_low_date')})",
                                f"우측고점 **{_fmt_price(cup_pat.get('p2_price'), mkt)}** ({cup_pat.get('p2_date')})",
                                f"핸들저점 **{_fmt_price(cup_pat.get('handle_low_price'), mkt)}** ({cup_pat.get('handle_low_date')})",
                            ]
                            st.caption("☕ 컵앤핸들 주요 값: " + " · ".join(cup_parts))
                        else:
                            st.caption("☕ 현재 일봉 기준으로 유효한 컵앤핸들 패턴이 검출되지 않았습니다.")
                    elif algo_id in _FUJIMOTO_ALGO_IDS:
                        ind_df = calculate_technical_indicators(ohlcv_df, min_bars=5)
                        if ind_df is not None and not ind_df.empty:
                            last = ind_df.iloc[-1]
                            fuj_parts: List[str] = [f"종가 **{_fmt_price(last.get('close'), mkt)}**"]
                            if pd.notna(last.get("rsi14")):
                                fuj_parts.append(f"RSI(14) **{float(last['rsi14']):.1f}**")
                            if pd.notna(last.get("tenkan_sen")):
                                fuj_parts.append(f"전환선 **{_fmt_price(last['tenkan_sen'], mkt)}**")
                            if pd.notna(last.get("kijun_sen")):
                                fuj_parts.append(f"기준선 **{_fmt_price(last['kijun_sen'], mkt)}**")
                            if pd.notna(last.get("cloud_bottom")) and pd.notna(last.get("cloud_top")):
                                fuj_parts.append(
                                    f"구름대 **{_fmt_price(last['cloud_bottom'], mkt)}~{_fmt_price(last['cloud_top'], mkt)}**"
                                )
                            if pd.notna(last.get("macd_hist")):
                                fuj_parts.append(f"MACD Hist **{float(last['macd_hist']):+.2f}**")
                            st.caption("📊 후지모토 126 주요 값: " + " · ".join(fuj_parts))
                    daily_fig = build_screening_daily_chart(ohlcv_df, mkt, cup_pattern=cup_pat, smc_pattern=smc_pat)
                    if daily_fig is not None:
                        st.plotly_chart(daily_fig, width="stretch", config={"displayModeBar": False})
                    else:
                        st.caption("일봉 기술지표 차트를 생성할 데이터가 부족합니다.")
        if tab_monthly.open:
            with tab_monthly:
                if ohlcv_df.empty:
                    st.caption("월봉 차트를 표시할 데이터가 없습니다.")
                else:
                    if is_monthly_algo:
                        monthly_df = resample_to_monthly(ohlcv_df)
                        if monthly_df is not None and len(monthly_df) >= sma_period:
                            m_close = float(monthly_df["close"].iloc[-1])
                            m_sma = float(monthly_df["close"].rolling(window=sma_period).mean().iloc[-1])
                            if pd.notna(m_sma) and m_sma > 0:
                                gap_pct = (m_close / m_sma - 1.0) * 100.0
                                st.caption(
                                    f"🗓️ 월봉 추세 주요 값: 종가 **{_fmt_price(m_close, mkt)}** · "
                                    f"월봉 SMA({sma_period}) **{_fmt_price(m_sma, mkt)}** ({gap_pct:+.1f}%)"
                                )
                    monthly_fig = build_screening_monthly_chart(ohlcv_df, sma_period=sma_period)
                    if monthly_fig is not None:
                        st.plotly_chart(monthly_fig, width="stretch", config={"displayModeBar": False})
                    else:
                        st.caption("월봉 차트를 생성할 데이터가 부족합니다.")

    added_conds = summary["added_conditions"]
    dropped_conds = summary["dropped_conditions"]
    if added_conds or dropped_conds:
        dc1, dc2 = st.columns(2)
        dc1.markdown("**➕ 직전일 대비 새로 충족된 조건**")
        if added_conds:
            dc1.markdown(" ".join(f"`{c}`" for c in added_conds))
        else:
            dc1.caption("없음")
        dc2.markdown("**➖ 직전일 대비 이탈한 조건**")
        if dropped_conds:
            dc2.markdown(" ".join(f"`{c}`" for c in dropped_conds))
        else:
            dc2.caption("없음")

    timeline_rows = []
    for p in reversed(points):
        timeline_rows.append(
            {
                "거래일": p.date,
                "종가": _fmt_price(p.close, mkt),
                "상태": "🟢 매수 추천" if p.has_signal else "⚪ 대기",
                "점수": f"{p.score:.0f}" if p.has_signal else "-",
                "제시가": _fmt_price(p.price, mkt) if p.has_signal else "-",
                "사유": p.reason_text if p.has_signal else "-",
            }
        )
    st.dataframe(pd.DataFrame(timeline_rows), hide_index=True, width="stretch")


@st.dialog("📋 관심종목 상세 (최근 10거래일)", width="large")
def _watchlist_detail_dialog(
    item: Dict[str, Any],
    name: str,
    points: List[DailyRecommendationPoint],
    summary: Dict[str, Any],
    data_provider: Any = None,
    algo_params: Dict[str, Any] | None = None,
    sheet: Any = None,
    services: AppServices | None = None,
) -> None:
    _render_detail(
        item,
        name,
        points,
        summary,
        data_provider=data_provider,
        algo_params=algo_params,
        sheet=sheet,
        services=services,
    )


def render_watchlist(services: AppServices) -> None:
    st.title("관심종목 (일별 추천 변화)", icon=":material/bookmark:")
    st.caption(
        f"추천 화면에서 등록한 국내·미국 관심종목(무한매수 제외)의 최근 {WATCHLIST_REPLAY_DAYS}거래일 "
        "추천 변화를 일봉(기술적 조건) 기준으로 온디맨드 재계산해 보여줍니다."
    )

    c_filter, c_refresh = st.columns([3, 1], vertical_alignment="bottom")
    market_filter = c_filter.segmented_control(
        "시장 필터",
        options=["ALL", "KR", "US"],
        default="ALL",
        format_func=lambda m: {"ALL": "전체", "KR": "국내 (KR)", "US": "미국 (US)"}[m],
        label_visibility="collapsed",
    ) or "ALL"
    if c_refresh.button("새로고침", icon=":material/refresh:", width="stretch", help="캐시를 비우고 최근 10거래일 변화를 다시 계산합니다."):
        _load_ohlcv_cached.clear()
        _compute_replay_cached.clear()
        services.sheet.invalidate_cache("Watchlist")
        st.rerun()

    items = load_watchlist_items(services.sheet)
    if market_filter != "ALL":
        items = [it for it in items if it["market"] == market_filter]

    if not items:
        st.info("등록된 관심종목이 없습니다. **추천** 메뉴에서 국내/미국 매수 추천 카드의 `☆ 관심등록` 버튼을 눌러 추가해 주세요.")
        return

    algo_cfgs = services.sheet.load_algorithm_configs()
    enriched: List[Dict[str, Any]] = []
    progress = st.progress(0.0, text="관심종목 일별 변화 계산 중...")
    try:
        for i, item in enumerate(items):
            progress.progress(i / max(1, len(items)), text=f"{item['symbol']} ({item['algo_id']}) 분석 중...")
            params = algo_cfgs.get(item["algo_id"], {}).get("params", {})
            params_json = json.dumps(params, sort_keys=True, ensure_ascii=False)
            points = _compute_replay_cached(
                services.data_provider,
                item["symbol"],
                item["market"],
                item["algo_id"],
                params_json,
                WATCHLIST_REPLAY_DAYS,
            )
            summary = summarize_change(points)
            name = _get_symbol_name_cached(services.data_provider, item["symbol"], item["market"])
            enriched.append({"item": item, "name": name, "points": points, "summary": summary})
    finally:
        progress.empty()

    summary_rows = []
    for entry in enriched:
        it = entry["item"]
        sm = entry["summary"]
        name = entry["name"]
        disp = f"{name} ({it['symbol']})" if name and name != it["symbol"] else it["symbol"]
        summary_rows.append(
            {
                "상세": "🔍 상세 ▸",
                "종목": disp,
                "시장": it["market"],
                "알고리즘": it["algo_id"],
                "등록일": it["added_at"] or "-",
                "최근 종가": _fmt_price(sm["latest_close"], it["market"]),
                "일별 변화": sm["label"],
                "점수": f"{sm['latest_score']:.0f}" if sm["latest_score"] is not None else "-",
                "10일 추이": sm["spark"] or "-",
                "삭제": "🗑️ 삭제",
            }
        )

    st.caption(
        "표의 **🔍 상세 ▸** (또는 행의 다른 칸)를 누르면 상세 팝업이 열리며, **🗑️ 삭제** 칸을 누르면 즉시 관심종목에서 해제됩니다."
    )
    watch_ids = [e["item"]["watch_id"] for e in enriched]
    summary_df = pd.DataFrame(summary_rows)
    delete_col_idx = list(summary_df.columns).index("삭제")
    open_key = "watchlist_detail_open"
    delete_key = "watchlist_delete_wid"
    ver_key = "watchlist_table_ver"
    table_key = f"watchlist_table_{int(st.session_state.get(ver_key, 0))}"

    def _on_table_select() -> None:
        state = st.session_state.get(table_key)
        cells = list(((state or {}).get("selection") or {}).get("cells") or [])
        if not cells:
            return
        row_idx, col_ref = cells[0][0], cells[0][1]
        if row_idx is None or not (0 <= int(row_idx) < len(watch_ids)):
            return
        is_delete_cell = (col_ref == "삭제") or (col_ref == delete_col_idx)
        target_wid = watch_ids[int(row_idx)]
        if is_delete_cell:
            st.session_state[delete_key] = target_wid
        else:
            st.session_state.pop(f"wl_buy_open_{target_wid}", None)
            st.session_state[open_key] = target_wid
        st.session_state[ver_key] = int(st.session_state.get(ver_key, 0)) + 1

    to_delete = st.session_state.pop(delete_key, None)
    if to_delete:
        services.sheet.remove_watchlist_item(to_delete)
        st.toast("관심종목에서 삭제했습니다.")
        st.rerun()

    st.dataframe(
        summary_df,
        hide_index=True,
        width="stretch",
        on_select=_on_table_select,
        selection_mode="single-cell",
        key=table_key,
        column_config={
            "상세": st.column_config.TextColumn(
                "상세",
                width="small",
                help="행의 아무 칸이나 누르면 최근 10거래일 상세와 차트가 팝업으로 열립니다.",
            ),
            "삭제": st.column_config.TextColumn(
                "삭제",
                width="small",
                help="누르면 해당 관심종목이 즉시 삭제됩니다.",
            ),
        },
    )

    to_open = st.session_state.pop(open_key, None)
    selected_entry = next((e for e in enriched if e["item"]["watch_id"] == to_open), None)
    if selected_entry is not None:
        sel_item = selected_entry["item"]
        _watchlist_detail_dialog(
            sel_item,
            selected_entry["name"],
            selected_entry["points"],
            selected_entry["summary"],
            data_provider=services.data_provider,
            algo_params=algo_cfgs.get(sel_item["algo_id"], {}).get("params", {}),
            sheet=services.sheet,
            services=services,
        )
