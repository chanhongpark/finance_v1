"""
Manual onboarding & existing holding algorithm mapping modal.

Allows users to:
1. Register pre-existing holdings with no prior history (symbol, buy_date, qty, avg_price, algo_id, algo_state).
2. Map an unassigned 'manual' lot (from KIS reconciliation) to a specific algorithm,
   with optional quantity splitting across multiple algorithms or merging into an existing OPEN lot.
3. Configure initial state for stateful algorithms:
   - Fujimoto 1:2:6: entry_stage (1/2/3), exit_stage (0/1/2)
   - US Infinite Buying: total_budget_usd, division_count, auto-calculated or manual T-round
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Callable, Dict, Optional

import streamlit as st

from core.algorithms import Market, default_registry
from core.ledger.calculator import recalculate_lot_from_fills
from core.ledger.models import (
    AuditRecord,
    Fill,
    FillSide,
    Lot,
    LotStatus,
    generate_id,
    normalize_symbol,
    parse_date_str,
    utc_now_iso,
)
from core.ledger.onboarding import (
    assign_algorithm_to_manual_lot,
    build_fujimoto_initial_state,
    build_infinite_buying_initial_state,
    merge_manual_lot_into_existing,
    register_existing_holding,
)
from ui.auth import AppServices


@st.dialog("기존 보유 종목 등록 / 알고리즘 연결")
def open_lot_editor_dialog(services: AppServices, manual_lot: Optional[Lot] = None) -> None:
    is_mapping = manual_lot is not None
    dialog_key = manual_lot.lot_id if manual_lot is not None else "new_manual"
    st.caption(
        "기존 계좌에 보유 중인 종목에 매수일·담당 알고리즘·진행 단계를 지정하면 "
        "앞으로 해당 알고리즘의 청산 및 추가매수 규칙이 자동 적용됩니다."
    )

    if is_mapping and manual_lot is not None:
        market_val = manual_lot.market
        symbol_val = normalize_symbol(manual_lot.symbol, market_val)
        max_qty = manual_lot.qty
        avg_price_val = manual_lot.avg_price
        symbol_display = services.data_provider.format_symbol_display(symbol_val, market_val)
        st.info(f"대상 보유 건: `{manual_lot.lot_id}` | **{symbol_display}** ({market_val}) | 현재 잔량 {max_qty:,}주 @ {avg_price_val:,.2f}")
    else:
        c_m, c_s = st.columns([1, 2])
        market_val = c_m.selectbox("시장", ["KR", "US"], index=0)
        symbol_val = normalize_symbol(c_s.text_input("종목코드 (예: 005930 또는 TQQQ)"), market_val)
        max_qty = 1_000_000
        avg_price_val = 0.0

    # Available algorithms for the chosen market (+ manual option)
    mkt_enum = Market.US if market_val == "US" else Market.KR
    algos = default_registry.list_all(market=mkt_enum)
    algo_options = {a.id: f"{a.name} ({a.id})" for a in algos}
    algo_options["manual"] = "수동 관리 유지 (manual — 공통 강제 손절만 적용)"

    selected_algo_id = st.selectbox(
        "담당 알고리즘",
        options=list(algo_options.keys()),
        format_func=lambda k: algo_options[k],
        help="선택한 알고리즘의 evaluate_exit 로직으로 향후 청산을 관리합니다.",
    )

    merge_target_lot: Optional[Lot] = None
    target_fills_preview = []
    if is_mapping and manual_lot is not None and selected_algo_id != "manual":
        norm_mkt = market_val.strip().upper()
        norm_sym = normalize_symbol(symbol_val, norm_mkt)
        matching_targets = [
            l for l in services.sheet.load_lots()
            if l.status == LotStatus.OPEN
            and l.qty > 0
            and l.lot_id != manual_lot.lot_id
            and l.market.strip().upper() == norm_mkt
            and normalize_symbol(l.symbol, l.market) == norm_sym
            and l.algo_id == selected_algo_id
        ]
        if matching_targets:
            merge_mode = st.radio(
                "기존 동일 알고리즘 보유 건이 있습니다",
                options=["merge", "separate"],
                index=0,
                format_func=lambda m: "🔗 기존 보유 건에 합치기 (추천)" if m == "merge" else "📄 별도 보유 건으로 분리 유지",
                horizontal=True,
                help="외부에서 추가 매수된 수량을 기존 알고리즘 Lot에 합산하면 평단가·수량·진행 회차가 하나로 통합 관리됩니다.",
            )
            if merge_mode == "merge":
                if len(matching_targets) == 1:
                    merge_target_lot = matching_targets[0]
                else:
                    merge_target_lot = st.selectbox(
                        "병합 대상 보유 건",
                        options=matching_targets,
                        format_func=lambda l: f"{l.lot_id} · {l.qty:,}주 @ {l.avg_price:,.2f} (매수일 {l.buy_date})",
                    )
                if merge_target_lot is not None:
                    all_fills_preview = services.sheet.load_fills()
                    target_fills_preview = [f for f in all_fills_preview if f.lot_id == merge_target_lot.lot_id]

    has_pending = services.sheet.has_pending_writes()
    if merge_target_lot is not None and has_pending:
        st.warning(
            "⚠️ 미반영 로컬 대기열(pending_writes)이 남아 있어 중복 병합 방지를 위해 병합 저장이 일시 차단됩니다. "
            "먼저 동기화를 완료한 뒤 다시 시도해 주세요."
        )

    c1, c2, c3 = st.columns(3)
    default_date = date.today()
    if is_mapping and manual_lot and manual_lot.buy_date:
        parsed_buy = parse_date_str(manual_lot.buy_date)
        if parsed_buy is not None:
            default_date = parsed_buy

    min_merge_date: Optional[date] = None
    if merge_target_lot is not None:
        prior_dates = [d for d in (parse_date_str(f.date) for f in target_fills_preview) if d is not None]
        if not prior_dates:
            t_buy_dt = parse_date_str(merge_target_lot.buy_date)
            if t_buy_dt is not None:
                prior_dates.append(t_buy_dt)
        if prior_dates:
            min_merge_date = max(prior_dates)
            if default_date < min_merge_date:
                default_date = min_merge_date

    buy_dt = c1.date_input(
        "추가 매수일" if merge_target_lot is not None else "최초 매수일",
        value=default_date,
        min_value=min_merge_date,
        help=(
            f"병합 시 추가 매수 체결일로 기록됩니다 (대상 건 마지막 체결일 {min_merge_date} 이후)."
            if min_merge_date is not None
            else "보유일수 계산에 사용됩니다."
        ),
    )
    qty_val = int(
        c2.number_input(
            "병합 수량" if merge_target_lot is not None else ("할당 수량" if is_mapping else "보유 수량"),
            min_value=1,
            max_value=max(1, max_qty),
            value=max_qty if is_mapping else 1,
            step=1,
            help="기존 보유 수량 일부만 입력하면 나머지 수량은 별도 보유 건으로 분할 유지됩니다." if is_mapping else "보유 주식 수량",
        )
    )
    price_val = float(
        c3.number_input(
            "병합 매수단가" if merge_target_lot is not None else "평균 매입단가",
            min_value=0.01,
            value=float(avg_price_val) if avg_price_val > 0 else (50000.0 if market_val == "KR" else 50.0),
            step=100.0 if market_val == "KR" else 0.5,
            disabled=(is_mapping and merge_target_lot is None),
            help="외부 체결 단가를 직접 입력할 수 있습니다." if merge_target_lot is not None else None,
        )
    )

    state_qty = qty_val
    state_avg_price = price_val
    existing_state = dict(merge_target_lot.algo_state or {}) if merge_target_lot is not None else {}
    if merge_target_lot is not None:
        if target_fills_preview:
            t_metrics = recalculate_lot_from_fills(merge_target_lot, target_fills_preview)
            base_target_qty = t_metrics.remaining_qty
            base_target_avg = t_metrics.avg_price
            if base_target_qty != int(merge_target_lot.qty):
                st.warning(
                    f"⚠️ 대상 보유 건(`{merge_target_lot.lot_id}`)의 시트 수량({merge_target_lot.qty:,}주)과 "
                    f"체결 장부 잔량({base_target_qty:,}주)이 다릅니다. 저장 시 체결 장부 기준으로 재계산됩니다."
                )
        else:
            base_target_qty = int(merge_target_lot.qty)
            base_target_avg = float(merge_target_lot.avg_price)

        state_qty = base_target_qty + qty_val
        state_avg_price = (
            (base_target_qty * base_target_avg + qty_val * price_val) / state_qty
            if state_qty > 0
            else price_val
        )
        st.info(
            f"🔗 병합 대상 `{merge_target_lot.lot_id}` ({base_target_qty:,}주 @ {base_target_avg:,.2f}) "
            f"+ {qty_val:,}주 @ {price_val:,.2f} → **합산 {state_qty:,}주 · 예상 평단 {state_avg_price:,.2f}**"
        )
        existing_status = str(existing_state.get("status", "")).upper()
        if existing_status and existing_status != "RUNNING":
            st.caption(f"ℹ️ 기존 보유 건 상태(`{existing_status}`)는 병합 후에도 그대로 유지됩니다.")

    algo_state: Dict[str, Any] = {}
    algo_state_builder: Optional[Callable[[int, float, Dict[str, Any]], Dict[str, Any]]] = None

    if selected_algo_id in {"kr_fujimoto_126", "us_fujimoto_126"}:
        st.markdown("##### 후지모토 1:2:6 진행 단계 설정")
        fc1, fc2 = st.columns(2)
        default_entry_stage = int(existing_state.get("entry_stage", 1) or 1)
        default_exit_stage = int(existing_state.get("exit_stage", 0) or 0)
        entry_stage = fc1.selectbox(
            "현재 매수 완료 단계",
            options=[1, 2, 3],
            index=[1, 2, 3].index(default_entry_stage) if default_entry_stage in {1, 2, 3} else 0,
            format_func=lambda x: {1: "1단계 (1/9 탐색 진입 완료)", 2: "2단계 (1+2/9 추가 매수 완료)", 3: "3단계 (1+2+6 풀매수 완료)"}[x],
        )
        exit_stage = fc2.selectbox(
            "기완료 청산 단계",
            options=[0, 1, 2],
            index=[0, 1, 2].index(default_exit_stage) if default_exit_stage in {0, 1, 2} else 0,
            format_func=lambda x: {0: "미청산 (0차)", 1: "1차 분할청산 완료", 2: "2차 분할청산 완료"}[x],
        )
        algo_state = build_fujimoto_initial_state(entry_stage=entry_stage, exit_stage=exit_stage, base_entry_price=state_avg_price)
        if merge_target_lot is not None:
            algo_state_builder = lambda _q, final_avg, _base: {
                "entry_stage": int(entry_stage),
                "exit_stage": int(exit_stage),
                "base_entry_price": round(float(final_avg), 4),
            }

    elif selected_algo_id == "us_infinite_buying":
        st.markdown("##### 미국 무한매수법 초기 상태 설정")
        ic1, ic2 = st.columns(2)
        default_budget = float(existing_state.get("total_budget_usd", 10000.0) or 10000.0)
        default_div = int(existing_state.get("division_count", 40) or 40)
        total_budget = ic1.number_input("종목 총 예산 ($)", min_value=100.0, value=default_budget, step=500.0)
        division_cnt = int(ic2.number_input("총 분할 횟수", min_value=10, max_value=100, value=default_div, step=5))

        if merge_target_lot is not None and "current_round" in existing_state:
            # Incremental T-round: preserve existing T (e.g. after quarter-sells or 0.5 adjustments) + added round
            one_round = total_budget / max(1, division_cnt)
            prev_t = float(existing_state.get("current_round", 0.0) or 0.0)
            added_t = round((qty_val * price_val) / one_round, 2) if one_round > 0 else 0.0
            default_t = round(prev_t + added_t, 2)
        else:
            auto_state = build_infinite_buying_initial_state(
                qty=state_qty,
                avg_price=state_avg_price,
                total_budget_usd=total_budget,
                division_count=division_cnt,
            )
            default_t = float(auto_state["current_round"])

        t_key = f"lot_t_{dialog_key}_{selected_algo_id}_{merge_target_lot.lot_id if merge_target_lot else 'sep'}"
        if t_key not in st.session_state:
            st.session_state[t_key] = default_t
        override_t = st.number_input(
            "현재 진행 회차 (T값 — 자동 계산됨, 필요 시 조정)",
            min_value=0.0,
            max_value=float(division_cnt * 2),
            step=0.5,
            key=t_key,
            help=(
                f"기존 T값 + 추가 투입분 기준 제안값: {default_t:.2f}"
                if merge_target_lot is not None
                else f"투입금 기준 제안값: {default_t:.2f}"
            ),
        )
        algo_state = build_infinite_buying_initial_state(
            qty=state_qty,
            avg_price=state_avg_price,
            total_budget_usd=total_budget,
            division_count=division_cnt,
            current_round_override=override_t,
        )
        if merge_target_lot is not None:
            # Only update budget/division/current_round; preserve existing status & per-lot params
            algo_state_builder = lambda _q, _avg, _base: {
                "total_budget_usd": float(total_budget),
                "division_count": int(division_cnt),
                "current_round": round(float(override_t), 2),
            }

    note = st.text_input(
        "메모 / 매수 사유",
        value="외부 추가매수 기존 Lot 병합" if merge_target_lot is not None else "기존 보유 종목 이관",
    )

    save_disabled = merge_target_lot is not None and has_pending
    if st.button("저장하기", type="primary", use_container_width=True, disabled=save_disabled):
        if not symbol_val:
            st.error("종목코드를 입력해 주세요.")
            return

        algo_obj = default_registry.get(selected_algo_id)
        algo_ver = algo_obj.version if algo_obj else "0.0.0"

        if is_mapping and manual_lot is not None and merge_target_lot is not None:
            if services.sheet.has_pending_writes():
                st.error("미반영 로컬 대기열이 있어 병합을 실행할 수 없습니다. 먼저 동기화를 완료해 주세요.")
                return

            fresh_lots = services.sheet.load_lots(use_cache=False)
            fresh_manual = next((l for l in fresh_lots if l.lot_id == manual_lot.lot_id), None)
            fresh_target = next((l for l in fresh_lots if l.lot_id == merge_target_lot.lot_id), None)
            if fresh_manual is None or fresh_manual.status != LotStatus.OPEN or fresh_manual.qty < qty_val:
                st.error("미할당 보유 건이 이미 처리되었거나 잔량이 부족합니다. 화면을 새로고침해 확인해 주세요.")
                return
            if fresh_target is None or fresh_target.status != LotStatus.OPEN or fresh_target.qty <= 0:
                st.error("병합 대상 보유 건이 더 이상 보유 중(OPEN) 상태가 아닙니다. 화면을 새로고침해 확인해 주세요.")
                return

            existing_fills = services.sheet.load_fills(use_cache=False)
            merge_order_tag = f"MERGE_FROM_{fresh_manual.lot_id}"
            already_merged = any(
                f.lot_id == fresh_target.lot_id and f.order_no == merge_order_tag
                for f in existing_fills
            )
            if already_merged and fresh_manual.qty == qty_val:
                st.warning(
                    f"⚠️ `{fresh_manual.lot_id}`에서 `{fresh_target.lot_id}`로의 병합 체결 기록({merge_order_tag})이 "
                    "이미 존재합니다. 중복 병합을 방지하기 위해 중단했습니다."
                )
                return

            try:
                updated_lots, new_fills, audit = merge_manual_lot_into_existing(
                    manual_lot=fresh_manual,
                    target_lot=fresh_target,
                    existing_fills=existing_fills,
                    merge_qty=qty_val,
                    merge_price=price_val,
                    buy_date=buy_dt.strftime("%Y-%m-%d"),
                    algo_state_builder=algo_state_builder,
                    algo_state_override=None if algo_state_builder is not None else (algo_state or None),
                    preserve_status=True,
                    note=note,
                    actor=services.ctx.user_id,
                )
            except ValueError as exc:
                st.error(f"병합할 수 없습니다: {exc}")
                return

            fills_written = services.sheet.append_fills(new_fills)
            lots_written = services.sheet.upsert_lots(updated_lots, queue_only=not fills_written)
            services.sheet.append_audit(audit)
            if fills_written and lots_written:
                st.toast(f"✅ 기존 `{fresh_target.algo_id}` 보유 건에 {qty_val:,}주가 병합되었습니다.")
            else:
                st.toast("⚠️ 시트 쓰기 지연으로 로컬 대기열에 저장되었습니다. 동기화 대기 중입니다.")
            st.rerun()

        elif is_mapping and manual_lot is not None:
            try:
                updated_lots, new_fills, audit = assign_algorithm_to_manual_lot(
                    manual_lot=manual_lot,
                    target_algo_id=selected_algo_id,
                    target_algo_version=algo_ver,
                    assign_qty=qty_val,
                    buy_date=buy_dt.strftime("%Y-%m-%d"),
                    algo_state=algo_state,
                    note=note,
                    actor=services.ctx.user_id,
                )
            except ValueError as exc:
                st.error(f"저장할 수 없습니다: {exc}")
                return
            fills_written = True
            if new_fills:
                fills_written = services.sheet.append_fills(new_fills)
            lots_written = services.sheet.upsert_lots(updated_lots, queue_only=not fills_written)
            services.sheet.append_audit(audit)
            if fills_written and lots_written:
                st.toast("✅ 기존 보유 건에 알고리즘이 연결되었습니다.")
            else:
                st.toast("⚠️ 시트 쓰기 지연으로 로컬 대기열에 저장되었습니다. 동기화 대기 중입니다.")
            st.rerun()

        else:
            try:
                lot, fill, audit = register_existing_holding(
                    symbol=symbol_val,
                    market=market_val,
                    qty=qty_val,
                    avg_price=price_val,
                    algo_id=selected_algo_id,
                    algo_version=algo_ver,
                    buy_date=buy_dt.strftime("%Y-%m-%d"),
                    algo_state=algo_state,
                    note=note,
                    actor=services.ctx.user_id,
                )
            except ValueError as exc:
                st.error(f"등록할 수 없습니다: {exc}")
                return
            fills_written = services.sheet.append_fills([fill])
            lots_written = services.sheet.upsert_lots([lot], queue_only=not fills_written)
            services.sheet.append_audit(audit)
            symbol_display = services.data_provider.format_symbol_display(symbol_val, market_val)
            if fills_written and lots_written:
                st.toast(f"✅ {symbol_display} ({qty_val}주) 보유 건이 등록되었습니다.")
            else:
                st.toast("⚠️ 시트 쓰기 지연으로 로컬 대기열에 저장되었습니다. 동기화 대기 중입니다.")
            st.rerun()

    if is_mapping and manual_lot is not None and manual_lot.algo_id == "manual":
        st.divider()
        if st.button(
            "🗑️ 이 미할당(manual) 보유 건 삭제(중복 정리)",
            use_container_width=True,
            help="중복 생성된 미할당 보유 건을 원장에서 청산(CLOSED, 잔량 0주) 처리합니다. 실제 계좌 주문은 발생하지 않습니다.",
        ):
            today_str = date.today().strftime("%Y-%m-%d")
            closed_lot = Lot(
                lot_id=manual_lot.lot_id,
                symbol=manual_lot.symbol,
                market=manual_lot.market,
                algo_id=manual_lot.algo_id,
                algo_version=manual_lot.algo_version,
                buy_date=manual_lot.buy_date,
                qty=0,
                avg_price=manual_lot.avg_price,
                status=LotStatus.CLOSED,
                params_snapshot=dict(manual_lot.params_snapshot),
                algo_state=dict(manual_lot.algo_state),
                entry_conditions=list(manual_lot.entry_conditions),
                note=f"{manual_lot.note} (사용자 수동 중복 정리)".strip(),
            )
            adj_fill = Fill(
                fill_id=generate_id("fill"),
                lot_id=manual_lot.lot_id,
                side=FillSide.SELL,
                date=max(today_str, manual_lot.buy_date or ""),
                qty=int(manual_lot.qty),
                price=float(manual_lot.avg_price),
                fee=0.0,
                tax=0.0,
                order_no="MANUAL_LOT_REMOVE",
                note="사용자 수동 미할당 보유 건 정리 (손익 0)",
            )
            audit = AuditRecord(
                ts=utc_now_iso(),
                actor=services.ctx.user_id,
                action="CLOSE_DUPLICATE_MANUAL_LOT",
                detail=f"lot_id={manual_lot.lot_id}, symbol={manual_lot.symbol}, qty={manual_lot.qty}",
            )
            fills_written = services.sheet.append_fills([adj_fill])
            services.sheet.upsert_lots([closed_lot], queue_only=not fills_written)
            services.sheet.append_audit(audit)
            st.toast(f"🗑️ 미할당 보유 건(`{manual_lot.lot_id}`)을 정리했습니다.")
            st.rerun()
