"""Page 4: Personal Settings — Algorithm on/off & parameter overrides, ExecutionMode, Risk Limits (R3.1, R6, R7)."""
from __future__ import annotations

import streamlit as st

from core.algorithms import Market, default_registry
from core.context import ExecutionMode
from core.execution.runner import release_kill_switch
from ui.auth import AppServices
from ui.components.tooltips import build_algorithm_tooltip


def render_settings(services: AppServices) -> None:
    st.title("설정", icon=":material/settings:")
    st.caption(f"모든 설정은 개인 Google Sheet(`{services.sheet.sheet_id}`)에 저장되며 타 사용자와 완전히 분리됩니다.")

    user_settings = services.sheet.load_user_settings()

    if user_settings.trading_halted:
        with st.container(border=True):
            st.error(
                f"⛔ 킬스위치 발동 중 — 신규 매수 및 자동 주문이 차단되어 있습니다.\n\n"
                f"사유: {user_settings.trading_halted_reason or '잔고 대사 불일치'}"
            )
            confirm_release = st.checkbox(
                "KIS 실제 잔고·미체결 내역과 Sheet 원장을 직접 대조했고, 불일치가 해소되었음을 확인했습니다.",
                key="confirm_release_kill_switch",
            )
            if st.button("킬스위치 해제", type="primary", disabled=not confirm_release):
                release_kill_switch(services.ctx, services.sheet, actor=f"user:{services.ctx.user_id}")
                st.success("✅ 킬스위치가 해제되었습니다.")
                st.rerun()

    st.subheader("1. 실행 모드 및 계좌 리스크 한도")
    with st.form("risk_settings_form"):
        mode_options = [ExecutionMode.PROPOSE_ONLY, ExecutionMode.SEMI_AUTO, ExecutionMode.FULL_AUTO]
        if getattr(services, "is_multi_user", False):
            # Multi-tenant: automatic stock selection + execution on others' accounts = 투자일임 risk (audit H-7)
            mode_options = [ExecutionMode.PROPOSE_ONLY, ExecutionMode.SEMI_AUTO]
            if user_settings.execution_mode == ExecutionMode.FULL_AUTO:
                user_settings.execution_mode = ExecutionMode.SEMI_AUTO
            st.caption("다중 사용자 모드에서는 무한매수 자동설정 모드를 선택할 수 없습니다 (본인 승인 주문만 허용).")
        mode_labels = {
            ExecutionMode.PROPOSE_ONLY: "제안만 (수동 승인 · 실주문 안 함)",
            ExecutionMode.SEMI_AUTO: "반자동 (UI 확인 모달 승인 후 주문)",
            ExecutionMode.FULL_AUTO: "무한매수 자동설정 (미국 무한매수 자동 주문 · 그 외 전략은 UI 승인)",
        }
        selected_mode = st.selectbox(
            "실행 모드",
            options=mode_options,
            index=mode_options.index(user_settings.execution_mode),
            format_func=lambda m: mode_labels[m],
            help="무한매수 자동설정(FULL_AUTO)은 GitHub Actions로 실행되는 미국 무한매수에만 자동 주문을 허용하며, 그 외 국내/미국 전략은 UI 확인 모달에서 직접 승인해야 주문됩니다.",
        )

        c1, c2 = st.columns(2)
        max_daily_krw = c1.number_input("일일 최대 매수금액 (KRW)", min_value=100_000.0, value=float(user_settings.max_daily_buy_amount_krw), step=500_000.0)
        max_daily_usd = c2.number_input("일일 최대 매수금액 (USD)", min_value=100.0, value=float(user_settings.max_daily_buy_amount_usd), step=250.0)

        c1b, c2b = st.columns(2)
        max_algo_krw = c1b.number_input(
            "알고리즘당 최대 투입금 (KRW)",
            min_value=100_000.0,
            value=float(user_settings.max_algo_budget_krw),
            step=1_000_000.0,
            help="같은 알고리즘의 국내 보유 원가 합계 + 이번 주문 금액이 이 한도를 초과하면 매수를 차단합니다.",
        )
        max_algo_usd = c2b.number_input(
            "알고리즘당 최대 투입금 (USD)",
            min_value=100.0,
            value=float(user_settings.max_algo_budget_usd),
            step=1_000.0,
            help="같은 알고리즘의 미국 보유 원가 합계 + 이번 주문 금액이 이 한도를 초과하면 매수를 차단합니다.",
        )

        c3, c4 = st.columns(2)
        max_weight = c3.slider("종목당 최대 비중 (%)", 5, 100, int(user_settings.max_symbol_weight_pct * 100)) / 100.0
        max_symbols = int(c4.number_input("최대 동시 보유 종목 수", min_value=1, max_value=50, value=int(user_settings.max_concurrent_symbols)))

        c5, c6 = st.columns(2)
        cb_loss = c5.number_input("일일 서킷브레이커 손실률 (%)", min_value=-30.0, max_value=-1.0, value=float(user_settings.circuit_breaker_daily_loss_pct * 100), step=1.0) / 100.0
        hard_sl = c6.number_input("공통 강제 손절률 risk_override (%)", min_value=-30.0, max_value=-2.0, value=float(user_settings.global_hard_stop_loss_pct * 100), step=1.0) / 100.0

        cash_buffer = st.slider(
            "매수 후 최소 현금 유보 비율 (%)",
            0,
            80,
            int(round(user_settings.min_cash_buffer_pct * 100)),
            help="매수 후 주문가능 현금이 총평가금액 대비 이 비율 미만이 되면 매수를 차단합니다 (계좌 파산 방지).",
        ) / 100.0

        if st.form_submit_button("리스크/실행 설정 저장", type="primary"):
            user_settings.min_cash_buffer_pct = cash_buffer
            user_settings.execution_mode = selected_mode
            user_settings.max_daily_buy_amount_krw = max_daily_krw
            user_settings.max_daily_buy_amount_usd = max_daily_usd
            user_settings.max_algo_budget_krw = max_algo_krw
            user_settings.max_algo_budget_usd = max_algo_usd
            user_settings.max_symbol_weight_pct = max_weight
            user_settings.max_concurrent_symbols = max_symbols
            user_settings.circuit_breaker_daily_loss_pct = cb_loss
            user_settings.global_hard_stop_loss_pct = hard_sl
            services.sheet.save_user_settings(user_settings)
            st.success("✅ 개인 Sheet에 저장되었습니다.")

    fund_status = str(getattr(services.data_provider, "fundamental_status", "") or "재무 데이터 소스 미연결")
    fund_ok = getattr(services.data_provider, "fundamental_provider", None) is not None
    (st.success if fund_ok else st.warning)(f"후지모토 3증 필터 데이터 소스: {fund_status}")

    _render_telegram_test_fragment(services)

    st.subheader("2. 알고리즘 활성화 및 파라미터 Override")
    algo_cfgs = services.sheet.load_algorithm_configs()
    raw_settings = services.sheet.load_raw_settings()
    all_lots = services.sheet.load_lots()

    kr_algos = default_registry.list_all(market=Market.KR)
    us_algos = default_registry.list_all(market=Market.US)
    tab_kr, tab_us = st.tabs(
        [f"🇰🇷 한국 주식 전략 ({len(kr_algos)})", f"🇺🇸 미국 주식 전략 ({len(us_algos)})"],
        on_change="rerun",
    )
    if tab_kr.open:
        with tab_kr:
            for algo in kr_algos:
                _render_algorithm_expander(services, algo, algo_cfgs, raw_settings, all_lots)
    if tab_us.open:
        with tab_us:
            for algo in us_algos:
                _render_algorithm_expander(services, algo, algo_cfgs, raw_settings, all_lots)


@st.fragment
def _render_telegram_test_fragment(services: AppServices) -> None:
    tg_configured = bool(getattr(services.notifier, "is_configured", False))
    t1, t2 = st.columns([3, 1])
    if tg_configured:
        t1.caption("텔레그램 알림이 연결되어 있습니다.")
    else:
        t1.caption("텔레그램 알림 미설정 (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` 확인 필요)")
    if t2.button("🔔 텔레그램 테스트 발송", width="stretch", disabled=not tg_configured):
        ok, detail = services.notifier.send_test_message()
        if ok:
            st.success(f"✅ {detail}")
        else:
            st.error(f"❌ {detail}")


def _render_algorithm_expander(
    services: AppServices,
    algo,
    algo_cfgs: dict,
    raw_settings: dict,
    all_lots: list,
) -> None:
    cfg = algo_cfgs.get(algo.id, {"enabled": True, "params": {}})
    raw_algo_params = dict(cfg.get("params", {}) or {})
    merged = algo.merge_params(raw_algo_params)
    is_cup = algo.id in ("kr_cup_and_handle", "us_cup_and_handle")
    cup_preset: str | None = None
    cup_preset_keys: frozenset[str] = frozenset()
    display_params = dict(merged)

    with st.expander(f"{algo.name} ({algo.market.value} · v{algo.version})", expanded=False):
        st.caption(algo.description, help=build_algorithm_tooltip(algo))
        if is_cup:
            from core.algorithms.kr_cup_and_handle import (
                CUP_PRESET_KEYS,
                CUP_PRESET_LABELS,
                CUP_PRESETS,
            )

            cup_preset_keys = CUP_PRESET_KEYS
            preset_opts = ["strict", "balanced", "aggressive", "manual"]
            saved_preset = str(merged.get("preset", "strict") or "strict").strip().lower()
            if saved_preset not in preset_opts:
                saved_preset = "strict"
            cup_preset = st.radio(
                "조건 프리셋",
                options=preset_opts,
                index=preset_opts.index(saved_preset),
                format_func=lambda k: CUP_PRESET_LABELS[k],
                horizontal=True,
                key=f"cup_preset_{algo.id}",
                help="엄격(현재 값) · 보통(균형안) · 적극(적극안) 중 선택하거나, 매뉴얼을 선택해 직전 설정값에서 원하는 항목만 직접 수정할 수 있습니다.",
            )
            last_key = f"cup_last_effective_{algo.id}"
            if cup_preset in CUP_PRESETS:
                display_params = dict(merged)
                display_params.update(CUP_PRESETS[cup_preset])
                display_params["preset"] = cup_preset
                st.session_state[last_key] = dict(display_params)
                st.caption(
                    f"ℹ️ **{CUP_PRESET_LABELS[cup_preset]}** 프리셋 값이 적용됩니다. "
                    "일부 항목만 조정하려면 **매뉴얼 (직접 설정)**을 선택하세요."
                )
            else:
                # manual: start from the last active/saved effective settings
                prev_eff = st.session_state.get(last_key)
                if isinstance(prev_eff, dict):
                    display_params = dict(prev_eff)
                else:
                    display_params = dict(merged)
                    st.session_state[last_key] = dict(display_params)
                display_params["preset"] = "manual"
                st.caption("✏️ **매뉴얼 모드**: 마지막 설정값을 기준으로 원하는 항목을 직접 변경한 뒤 저장하세요.")

        with st.form(f"algo_form_{algo.id}"):
            enabled_help = (
                "해제하면 미국 무한매수 자동 실행에서 제외됩니다."
                if algo.id == "us_infinite_buying"
                else "추천 페이지의 매수 알고리즘 선택 체크박스와 연동됩니다. 해제해도 기존 보유 종목의 매도/손절 점검은 유지됩니다."
            )
            enabled = st.toggle("알고리즘 활성화", value=bool(cfg.get("enabled", True)), help=enabled_help)
            updated_params = {}
            if is_cup and cup_preset:
                updated_params["preset"] = cup_preset
            if algo.id == "us_infinite_buying":
                st.caption("아래 전역 값은 개별 설정이 없는 신규 종목의 기본값으로 사용됩니다.")
            for spec in algo.params_schema:
                cur = display_params.get(spec.key, spec.default)
                field_disabled = is_cup and (cup_preset != "manual") and (spec.key in cup_preset_keys)
                field_key = f"cup_p_{algo.id}_{cup_preset}_{spec.key}" if is_cup else None
                if spec.param_type == "bool":
                    updated_params[spec.key] = st.checkbox(
                        spec.label, value=bool(cur), help=spec.description, disabled=field_disabled, key=field_key
                    )
                elif spec.param_type == "select" and spec.options:
                    coerced_cur = cur
                    if cur not in spec.options and all(isinstance(o, int) for o in spec.options):
                        try:
                            coerced_cur = int(float(cur))
                        except (TypeError, ValueError):
                            coerced_cur = cur
                    idx = spec.options.index(coerced_cur) if coerced_cur in spec.options else 0
                    updated_params[spec.key] = st.selectbox(
                        spec.label, options=spec.options, index=idx, help=spec.description, disabled=field_disabled, key=field_key
                    )
                elif spec.param_type == "int":
                    updated_params[spec.key] = int(
                        st.number_input(
                            spec.label,
                            min_value=int(spec.min_value) if spec.min_value is not None else None,
                            max_value=int(spec.max_value) if spec.max_value is not None else None,
                            value=int(cur),
                            step=int(spec.step or 1),
                            help=spec.description,
                            disabled=field_disabled,
                            key=field_key,
                        )
                    )
                else:
                    updated_params[spec.key] = float(
                        st.number_input(
                            spec.label,
                            min_value=float(spec.min_value) if spec.min_value is not None else None,
                            max_value=float(spec.max_value) if spec.max_value is not None else None,
                            value=float(cur),
                            step=float(spec.step or 0.01),
                            help=spec.description,
                            disabled=field_disabled,
                            key=field_key,
                        )
                    )

            # US Infinite Buying: per-symbol budget / division / target_roi overrides
            sym_configs_out = {}
            open_inf_lots_by_sym = {}
            if algo.id == "us_infinite_buying":
                from core.algorithms.us_infinite_buying import USInfiniteBuyingAlgorithm
                from core.ledger.models import LotStatus

                for l in all_lots:
                    if l.status == LotStatus.OPEN and l.qty > 0 and l.algo_id == "us_infinite_buying":
                        open_inf_lots_by_sym.setdefault(l.symbol.strip().upper(), []).append(l)
                saved_syms_csv = raw_settings.get("us_infinite_symbols", "TQQQ,SOXL")
                cfg_syms = [s.strip().upper() for s in saved_syms_csv.split(",") if s.strip()]
                existing_sc = raw_algo_params.get("symbol_configs") if isinstance(raw_algo_params.get("symbol_configs"), dict) else {}
                sym_list = list(dict.fromkeys(cfg_syms + list(open_inf_lots_by_sym.keys()) + [str(k).upper() for k in existing_sc.keys()]))

                if sym_list:
                    st.markdown("##### 종목별 무한매수 설정")
                    st.caption("종목마다 다른 예산 · 분할수 · 목표익절률을 지정합니다. 저장 시 진행 중인 보유 Lot에도 즉시 반영됩니다 (T값·리버스 상태 유지).")
                    div_opts = [20, 30, 40]
                    for sym in sym_list:
                        sym_lots = open_inf_lots_by_sym.get(sym, [])
                        lot_st = sym_lots[0].algo_state if sym_lots else {}
                        eff = USInfiniteBuyingAlgorithm.resolve_symbol_params(sym, state=lot_st, params=raw_algo_params)
                        sc1, sc2, sc3 = st.columns([2, 1, 1.5])
                        sym_budget = float(
                            sc1.number_input(
                                f"{sym} 총 예산 ($)",
                                min_value=500.0,
                                max_value=200_000.0,
                                value=float(eff["total_budget_usd"]),
                                step=500.0,
                                key=f"inf_budget_{sym}",
                            )
                        )
                        cur_div = int(eff["division_count"])
                        opts_for_sym = div_opts if cur_div in div_opts else sorted(set(div_opts + [cur_div]))
                        sym_div = int(
                            sc2.selectbox(
                                f"{sym} 분할수",
                                options=opts_for_sym,
                                index=opts_for_sym.index(cur_div),
                                key=f"inf_div_{sym}",
                            )
                        )
                        sym_roi_pct = float(
                            sc3.number_input(
                                f"{sym} 목표익절률 (%)",
                                min_value=3.0,
                                max_value=50.0,
                                value=round(float(eff["target_roi"]) * 100.0, 1),
                                step=1.0,
                                key=f"inf_roi_{sym}",
                            )
                        )
                        sym_configs_out[sym] = {
                            "total_budget_usd": sym_budget,
                            "division_count": sym_div,
                            "target_roi": round(sym_roi_pct / 100.0, 4),
                        }
                    updated_params["symbol_configs"] = sym_configs_out

            if st.form_submit_button(f"{algo.name} 설정 저장"):
                services.sheet.save_algorithm_config(algo.id, enabled=enabled, params=updated_params)
                if is_cup:
                    st.session_state[f"cup_last_effective_{algo.id}"] = dict(updated_params)
                st.session_state.pop(f"rec_algo_{services.ctx.user_id}_{algo.id}", None)
                if algo.id == "us_infinite_buying" and sym_configs_out:
                    lots_to_sync = []
                    for sym, sc in sym_configs_out.items():
                        for lot_obj in open_inf_lots_by_sym.get(sym, []):
                            lot_obj.algo_state["total_budget_usd"] = sc["total_budget_usd"]
                            lot_obj.algo_state["division_count"] = sc["division_count"]
                            lot_obj.algo_state["target_roi"] = sc["target_roi"]
                            lots_to_sync.append(lot_obj)
                    if lots_to_sync:
                        services.sheet.upsert_lots(lots_to_sync)
                st.success(f"✅ `{algo.id}` 설정이 저장되었습니다.")
