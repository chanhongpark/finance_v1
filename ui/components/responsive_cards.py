"""
Mobile-friendly card view renderer for Lots and Signals (R3.5).
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from core.algorithms import default_registry
from core.algorithms.base import Signal
from core.indicators import calculate_technical_indicators, resample_to_monthly
from core.ledger.models import Lot, LotMetrics

_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)\$")


def _escape_streamlit_md(text: str) -> str:
    """Escape literal '$' so Streamlit Markdown does not parse currency pairs as LaTeX math."""
    return _UNESCAPED_DOLLAR_RE.sub(r"\\$", text)


def _fmt_usd(amount: float) -> str:
    return f"-${abs(amount):,.2f}" if amount < 0 else f"${amount:,.2f}"


def _fmt_mkt_price(price: float, is_kr: bool) -> str:
    return f"{price:,.0f}원" if is_kr else _fmt_usd(price)


def compute_lot_guidance(
    lot: Lot,
    avg_price: float,
    current_price: Optional[float],
    algo_configs: Dict[str, Dict[str, Any]],
    global_hard_stop_loss_pct: float = -0.15,
    cached_df: Optional[pd.DataFrame] = None,
) -> List[str]:
    """
    Compute compact, algorithm-specific sell / add-buy price guidance badges for an OPEN lot.
    Uses only lot state, algorithm params, live price, and optional locally cached OHLCV (0 API calls).
    """
    if avg_price <= 0:
        return []

    is_kr = lot.market.upper() == "KR"
    algo_id = lot.algo_id
    algo = default_registry.get(algo_id)
    raw_params = algo_configs.get(algo_id, {}).get("params", {})
    p = algo.merge_params(raw_params) if algo is not None else {}
    state = lot.algo_state or {}
    items: List[str] = []

    if algo_id in {"kr_monthly_trend", "us_monthly_trend"}:
        tp_rate = float(p.get("target_profit_rate", 0.20))
        sl_rate = float(p.get("stop_loss_rate", -0.07))
        sma_period = int(p.get("monthly_sma_period", 10))
        tp_price = avg_price * (1.0 + tp_rate)
        sl_price = avg_price * (1.0 + sl_rate)
        items.append(f"🔴 익절: **{_fmt_mkt_price(tp_price, is_kr)}** ({tp_rate*100:+.0f}%)")
        items.append(f"🛑 손절: **{_fmt_mkt_price(sl_price, is_kr)}** ({sl_rate*100:.1f}%)")
        sma_val = None
        if cached_df is not None and not cached_df.empty:
            monthly = resample_to_monthly(cached_df)
            if len(monthly) >= sma_period:
                val = monthly["close"].rolling(window=sma_period).mean().iloc[-1]
                if pd.notna(val) and float(val) > 0:
                    sma_val = float(val)
        if sma_val is not None:
            items.append(f"📉 추세이탈: 월봉SMA{sma_period} **{_fmt_mkt_price(sma_val, is_kr)}**")
        else:
            items.append(f"📉 추세이탈: 월봉SMA{sma_period} 하향")

    elif algo_id in {"kr_cup_and_handle", "us_cup_and_handle"}:
        tp_rate = float(p.get("target_profit_rate", 0.10))
        sl_rate = float(p.get("stop_loss_rate", -0.05))
        custom_tp = float(state.get("target_price", 0.0) or 0.0)
        custom_sl = float(state.get("stop_loss_price", 0.0) or 0.0)
        tp_price = custom_tp if custom_tp > 0 else avg_price * (1.0 + tp_rate)
        sl_price = custom_sl if custom_sl > 0 else avg_price * (1.0 + sl_rate)
        tp_pct = (tp_price - avg_price) / avg_price * 100.0
        sl_pct = (sl_price - avg_price) / avg_price * 100.0
        items.append(f"🔴 익절: **{_fmt_mkt_price(tp_price, is_kr)}** ({tp_pct:+.1f}%)")
        items.append(f"🛑 손절: **{_fmt_mkt_price(sl_price, is_kr)}** ({sl_pct:+.1f}%)")

    elif algo_id in {"kr_fujimoto_126", "us_fujimoto_126"}:
        sl_rate = float(p.get("stop_loss_rate", -0.05))
        sl_price = avg_price * (1.0 + sl_rate)
        entry_stage = int(state.get("entry_stage", 0) or 0)
        exit_stage = int(state.get("exit_stage", 0) or 0)

        cloud_top = cloud_bottom = None
        if cached_df is not None and not cached_df.empty:
            ind = calculate_technical_indicators(cached_df, min_bars=5)
            if ind is not None and not ind.empty:
                ct = float(ind["cloud_top"].iloc[-1])
                cb = float(ind["cloud_bottom"].iloc[-1])
                if ct > 0:
                    cloud_top = ct
                if cb > 0:
                    cloud_bottom = cb

        if exit_stage > 0 and entry_stage < 3:
            items.append(f"⏸️ 추가매수 중단: 분할 청산 진행 중 ({entry_stage}/3단계에서 종료)")
        elif entry_stage == 0:
            items.append("🕒 추매대기(1단계): RSI≤30 반등 + 3증 충족 시 (1/9)")
        elif entry_stage == 1:
            ma_n = int(float(p.get("stage2_ma_period", 20) or 0))
            ma_txt = f" + {ma_n}일선 회복" if ma_n > 0 else ""
            items.append(f"🕒 추매대기(2단계): MACD 골든크로스{ma_txt} 시 (2/9)")
        elif entry_stage == 2:
            if cloud_top is not None:
                items.append(f"🕒 추매대기(3단계): 구름상단 **{_fmt_mkt_price(cloud_top, is_kr)}** 돌파 + 전환선>기준선 시 (6/9)")
            else:
                items.append("🕒 추매대기(3단계): 구름상단 돌파 + 전환선>기준선 시 (6/9)")
        else:
            items.append("✅ 매수완료 (3/3)")

        if exit_stage == 0:
            sell_txt = "(1차): RSI≥70 이탈 시(1/9)"
        elif exit_stage == 1:
            sell_txt = "(2차): MACD 데드크로스 시(2/9)"
        else:
            sell_txt = "(3차): 전량청산"
        if entry_stage < 3:
            # Cloud-bottom full exit only applies after the Stage 3 cloud-breakout entry
            items.append(f"🕒 매도대기{sell_txt} · 구름하단 청산은 3단계 매수 후 적용")
        elif cloud_bottom is not None:
            items.append(f"🕒 매도대기{sell_txt} · 구름하단 **{_fmt_mkt_price(cloud_bottom, is_kr)}**")
        else:
            items.append(f"🕒 매도대기{sell_txt} · 구름하단 이탈")
        items.append(f"🛑 손절: **{_fmt_mkt_price(sl_price, is_kr)}** ({sl_rate*100:.1f}%)")

    elif algo_id == "us_infinite_buying":
        from core.algorithms.us_infinite_buying import USInfiniteBuyingAlgorithm

        v4_state = USInfiniteBuyingAlgorithm.clean_v4_state(state)
        eff_p = USInfiniteBuyingAlgorithm.resolve_symbol_params(lot.symbol, state=state, params=raw_params)
        division = int(eff_p["division_count"])
        total_budget = float(eff_p["total_budget_usd"])
        target_roi = float(eff_p["target_roi"])
        max_loc_prem = float(eff_p["max_loc_premium_ratio"])
        if "current_round" in state:
            curr_round = float(state["current_round"] or 0.0)
        else:
            one_round_init = total_budget / max(1, division)
            curr_round = round((avg_price * lot.qty) / one_round_init, 2) if one_round_init > 0 else 0.0
        v4_state["current_round"] = curr_round
        v4_state["total_budget_usd"] = total_budget
        v4_state["division_count"] = division

        ref_curr = current_price if (current_price and current_price > 0) else avg_price
        eff_state, _ = USInfiniteBuyingAlgorithm.evaluate_v4_mode_transition(
            v4_state, total_qty=lot.qty, avg_price=avg_price,
            current_price=ref_curr, division=division, target_roi=target_roi,
        )
        is_rev = USInfiniteBuyingAlgorithm.is_reverse_mode(eff_state, lot.qty, division)
        cash = USInfiniteBuyingAlgorithm.available_cash(eff_state, lot.qty, avg_price, default_budget=total_budget)

        if is_rev:
            first_done = bool(eff_state.get("reverse_first_sell_done", False))
            sell_qty = USInfiniteBuyingAlgorithm.reverse_sell_qty(lot.qty, division)
            recovery_px = round(avg_price * (1.0 - target_roi), 2)
            stage_txt = "2일차~ (5일평균 LOC 매도 + 잔금/4 쿼터매수)" if first_done else f"1일차 무조건 매도 ({sell_qty}주)"
            items.append(f"🔁 리버스모드 (T={curr_round:g}/{division}) · {stage_txt}")
            items.append(
                f"📈 일반모드 복귀: **>{_fmt_usd(recovery_px)}** (평단 -{target_roi*100:.0f}%, T≤{division-1}) · 잔금 **{_fmt_usd(cash)}**"
            )
        else:
            star_pct = USInfiniteBuyingAlgorithm.star_percent(curr_round, division, target_roi)
            star_point = round(max(0.01, avg_price * (1.0 + star_pct / 100.0)), 2)
            target_price = round(avg_price * (1.0 + target_roi), 2)
            quarter_qty = lot.qty // 4
            if quarter_qty > 0:
                items.append(
                    f"🔴 매도(V4): 쿼터 1/4 별지점(☆{star_pct:+.2f}%) **${star_point:,.2f}** · 지정가 3/4 **${target_price:,.2f}** (+{target_roi*100:.1f}%)"
                )
            else:
                items.append(f"🔴 익절(지정가): **${target_price:,.2f}** (+{target_roi*100:.1f}%)")

            one_round = max(0.0, cash) / max(1.0, float(division) - curr_round)
            cap = round(ref_curr * (1.0 + max_loc_prem), 2)
            star_buy = round(min(max(0.01, star_point - 0.01), cap), 2)
            if curr_round < division / 2.0:
                avg_buy = round(min(round(avg_price, 2), cap), 2)
                if avg_buy >= star_buy:
                    avg_buy = round(max(0.01, star_buy - 0.01), 2)
                items.append(
                    f"🟢 추가매수 LOC(T={curr_round:g}/{division} · 1회 ${one_round:,.0f}): 별지점 **${star_buy:,.2f}** · 평단 **${avg_buy:,.2f}**"
                )
            else:
                items.append(
                    f"🟢 추가매수 LOC(T={curr_round:g}/{division} · 1회 ${one_round:,.0f}): 별지점(☆{star_pct:+.2f}%) **${star_buy:,.2f}**"
                )

    else:
        # manual or unregistered algorithm -> global hard stop-loss only
        hard_sl_price = avg_price * (1.0 + float(global_hard_stop_loss_pct))
        items.append(f"🛑 공통 강제손절: **{_fmt_mkt_price(hard_sl_price, is_kr)}** ({global_hard_stop_loss_pct*100:.1f}%)")

    return items


def _format_symbol_title(symbol: str, market: str, symbol_name: Optional[str]) -> str:
    sym = symbol.strip().upper()
    if market.upper() == "KR" and sym.isdigit() and len(sym) < 6:
        sym = sym.zfill(6)
    name = (symbol_name or "").strip()
    if not name or name.upper() == sym:
        return sym
    if market.upper() == "KR":
        return f"{name} ({sym})"
    return f"{sym} ({name})"


_UP_COLOR = "#d6334c"
_DOWN_COLOR = "#2f6fdb"
_FLAT_COLOR = "#6b7280"
_CHANGE_EPS = 1e-9


def format_current_price_display(
    current_price: Optional[float],
    is_kr: bool,
    day_change: Optional[float] = None,
    day_change_pct: Optional[float] = None,
) -> Tuple[str, str, Optional[str]]:
    """
    Format current price and previous-day change for a holding card.
    Returns `(price_text, change_text, color_hex_or_none)` using Korean market convention
    (red for up, blue for down, gray for flat).
    """
    if current_price is None or current_price <= 0:
        return "-", "", None

    price_fmt = "{:,.0f}" if is_kr else "{:,.2f}"
    price_text = price_fmt.format(current_price)

    if day_change is None and day_change_pct is None:
        return price_text, "", None

    ref = day_change if day_change is not None else float(day_change_pct or 0.0)
    if ref > _CHANGE_EPS:
        color, arrow = _UP_COLOR, "▲"
    elif ref < -_CHANGE_EPS:
        color, arrow = _DOWN_COLOR, "▼"
    else:
        color, arrow = _FLAT_COLOR, ""

    chg_part = ""
    if day_change is not None:
        amt = 0.0 if abs(day_change) <= _CHANGE_EPS else abs(day_change)
        chg_part = f"{arrow}{price_fmt.format(amt)}"

    pct_part = ""
    if day_change_pct is not None:
        if abs(day_change_pct) <= _CHANGE_EPS:
            pct_part = "(0.00%)"
        else:
            pct_part = f"({day_change_pct:+.2f}%)"

    if chg_part and pct_part:
        change_text = f"{chg_part} {pct_part}"
    elif chg_part:
        change_text = chg_part
    elif pct_part:
        change_text = f"{arrow}{pct_part}" if arrow else pct_part
    else:
        change_text = ""

    return price_text, change_text, color


def render_lot_card(
    lot: Lot,
    metrics: LotMetrics,
    current_price: Optional[float] = None,
    on_map_click: Optional[Callable[[Lot], None]] = None,
    on_order_click: Optional[Callable[[Lot], None]] = None,
    symbol_name: Optional[str] = None,
    guidance_items: Optional[List[str]] = None,
    day_change: Optional[float] = None,
    day_change_pct: Optional[float] = None,
) -> None:
    eval_price = current_price if (current_price and current_price > 0) else metrics.avg_price
    unrealized_pnl = (eval_price - metrics.avg_price) * metrics.remaining_qty
    unrealized_pct = ((eval_price - metrics.avg_price) / metrics.avg_price * 100.0) if metrics.avg_price > 0 else 0.0

    with st.container(border=True):
        show_map = lot.algo_id == "manual" and on_map_click is not None
        show_order = on_order_click is not None
        if show_map and show_order:
            top_l, top_m, top_r = st.columns([3, 1, 1])
        else:
            top_l, top_r = st.columns([4, 1])
            top_m = top_r

        algo_badge = "⚠️ 미할당(manual)" if lot.algo_id == "manual" else f"`{lot.algo_id}` v{lot.algo_version}"
        symbol_title = _format_symbol_title(lot.symbol, lot.market, symbol_name)
        top_l.markdown(f"**{symbol_title}** ({lot.market}) · {algo_badge} · 보유 {metrics.holding_days}일")
        if show_map:
            if top_m.button("알고리즘 연결", key=f"map_{lot.lot_id}", width="stretch"):
                on_map_click(lot)
        if show_order:
            if top_r.button("주문 확인", key=f"lot_ord_{lot.lot_id}", type="primary", width="stretch"):
                on_order_click(lot)

        is_kr = lot.market.upper() == "KR"
        price_fmt = "{:,.0f}" if is_kr else "{:,.2f}"
        pnl_fmt = "{:+,.0f}" if is_kr else "{:+,.2f}"
        has_live = current_price is not None and current_price > 0
        pnl_color = _UP_COLOR if unrealized_pnl > 0 else (_DOWN_COLOR if unrealized_pnl < 0 else _FLAT_COLOR)
        curr_txt, day_chg_txt, curr_color = format_current_price_display(
            current_price=current_price,
            is_kr=is_kr,
            day_change=day_change,
            day_change_pct=day_change_pct,
        )
        curr_style = f' style="color:{curr_color};"' if curr_color else ""
        curr_html = (
            f'<b{curr_style}>{curr_txt} <span style="font-size:0.80rem;font-weight:600;">{day_chg_txt}</span></b>'
            if day_chg_txt
            else f"<b{curr_style}>{curr_txt}</b>"
        )
        pnl_txt = f"{pnl_fmt.format(unrealized_pnl)} ({unrealized_pct:+.2f}%)" if has_live else "-"

        st.markdown(
            f"""
            <div style="display:flex;flex-wrap:wrap;gap:14px;align-items:baseline;font-size:0.86rem;line-height:1.4;margin:2px 0 4px 0;">
                <span><span style="color:#6b7280;">잔량</span> <b>{metrics.remaining_qty:,}주</b></span>
                <span><span style="color:#6b7280;">평단가</span> <b>{price_fmt.format(metrics.avg_price)}</b></span>
                <span><span style="color:#6b7280;">현재가</span> {curr_html}</span>
                <span><span style="color:#6b7280;">평가손익</span> <b style="color:{pnl_color};">{pnl_txt}</b></span>
                <span><span style="color:#6b7280;">실현손익</span> <b>{pnl_fmt.format(metrics.realized_pnl)}</b></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if guidance_items:
            st.caption(_escape_streamlit_md("  |  ".join(guidance_items)))


def render_signal_card(
    signal: Signal,
    idx: int,
    on_order_click: Callable[[Signal], None],
    symbol_name: Optional[str] = None,
) -> None:
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        action_icon = "🟢 매수" if signal.action.value == "BUY" else "🔴 매도"
        symbol_title = _format_symbol_title(signal.symbol, signal.market.value, symbol_name)
        c1.markdown(
            f"**{action_icon} {symbol_title}** ({signal.market.value}) · `{signal.algo_id}` (점수 {signal.score:.0f})"
        )
        if c2.button("주문 확인", key=f"ord_{signal.algo_id}_{signal.symbol}_{idx}", type="primary", width="stretch"):
            on_order_click(signal)

        st.caption(
            _escape_streamlit_md(
                f"가격: **{signal.price:,.2f}** ({signal.price_type.value}) | 수량: **{signal.qty or 0:,}주** | {signal.reason_text}"
            )
        )
        if signal.conditions:
            st.markdown(
                " ".join(f"`{c.format_badge()}`" for c in signal.conditions),
                help=signal.format_conditions_tooltip(),
            )
