"""
US Infinite Buying V4.0 helpers for the order confirmation dialog.

- Status panel: mode / T progress / star% / target / one-round amount / cash / realized PnL
- Today's recommended orders (the full daily set) with the T value expected after each fill
- Diff badge between the order being submitted and the selected recommendation
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from core.algorithms.base import PriceType, Signal, SignalAction
from core.algorithms.us_infinite_buying import USInfiniteBuyingAlgorithm
from core.ledger.models import Lot, LotStatus

INFINITE_ALGO_ID = "us_infinite_buying"
OHLCV_LOOKBACK_DAYS = 60

V4_KIND_LABELS: Dict[str, str] = {
    "SELL_QUARTER": "쿼터매도 (1/4 별지점 LOC)",
    "SELL_LIMIT": "목표가 지정가 매도",
    "SELL_PAUSED": "일시중지 전량 매도",
    "BUY_FIRST": "첫 매수 LOC",
    "BUY_STAR": "별지점 LOC 매수",
    "BUY_AVG": "평단 LOC 매수",
    "REV_SELL_FIRST": "리버스 1단계 무조건 매도",
    "REV_SELL": "리버스 5일평균 LOC 매도",
    "REV_BUY": "리버스 쿼터매수",
    "MANUAL_BUY": "직접 매수",
    "MANUAL_SELL": "직접 매도",
}

_STATUS_LABELS = {"RUNNING": "진행 중", "PAUSED": "일시중지", "STOPPED": "중단"}

# Tooltips (avoid '$' so Streamlit Markdown does not parse it as LaTeX)
_STAR_HELP = (
    "**쿼터매도 · 별지점 매수의 기준가**\n\n"
    "- 별% = 목표수익률 × (1 − 2T / 분할수)\n"
    "- 별지점 = 평단가 × (1 + 별%)\n\n"
    "**쓰이는 곳**\n"
    "- 쿼터매도: 보유 1/4을 별지점에 LOC 매도\n"
    "- 별지점 매수: 별지점 − 0.01 에 LOC 매수 (현재가 상한캡 적용)\n\n"
    "T가 커질수록 별%가 낮아집니다. T = 분할수/2 이면 0% (= 평단), 그 이후는 평단 아래로 내려가 "
    "매수는 하락 시에만 체결되고 쿼터매도로 현금을 회수합니다."
)
_TARGET_HELP = (
    "**목표가 = 평단가 × (1 + 목표수익률)**\n\n"
    "보유 3/4을 이 가격에 지정가 매도합니다 (보유 4주 미만이면 전량). "
    "별%와 달리 T값과 무관하게 고정됩니다."
)
_ONE_ROUND_HELP = (
    "**1회매수금 = 잔금 ÷ (분할수 − T)**\n\n"
    "전반전(T < 분할수/2)에는 절반은 별지점, 절반은 평단에 LOC 매수하고(각 T +0.5), "
    "후반전에는 전액을 별지점에 LOC 매수합니다(T +1). 직접 매수 시 T는 주문금액 ÷ 1회매수금만큼 증가합니다."
)
_CASH_HELP = (
    "**잔금 = 예산 + 현 사이클 실현손익 − 보유 원가**\n\n"
    "T가 분할수 − 1을 넘으면(원금 소진) 리버스모드로 전환됩니다."
)
_REVERSE_BASE_HELP = (
    "**직전 5거래일 종가 평균 (당일 진행 캔들 제외)**\n\n"
    "리버스 2단계 주문의 기준가입니다.\n"
    "- 매도: 보유수량 × 2/분할수 를 기준가에 LOC 매도\n"
    "- 매수: 잔금/4 를 (기준가 − 0.01) 에 LOC 쿼터매수\n\n"
    "리버스 1단계(첫 매도 전)에는 기준가 대신 무조건 매도만 실행됩니다."
)
_RECOVERY_HELP = (
    "**복귀 기준가 = 평단가 × (1 − 목표수익률)**\n\n"
    "아래 3가지를 모두 충족하면 일반모드로 복귀합니다.\n"
    "1. 리버스 1단계 무조건 매도 체결 완료\n"
    "2. T ≤ 분할수 − 1\n"
    "3. 현재가 > 복귀 기준가"
)


@dataclass
class InfiniteOrderContext:
    lot: Optional[Lot]
    rt: Dict[str, Any]
    recommendations: List[Signal] = field(default_factory=list)


def v4_kind_label(signal: Signal) -> str:
    kind = str((signal.metadata or {}).get("v4_kind", "") or "")
    base = V4_KIND_LABELS.get(kind, kind or "주문")
    if kind == "BUY_STAR":
        return f"{'전반전 0.5회' if (signal.metadata or {}).get('round_inc') == 0.5 else '1회'} {base}"
    if kind == "BUY_AVG":
        return f"전반전 0.5회 {base}"
    return base


def find_infinite_lot(lots: List[Lot], signal: Signal) -> Optional[Lot]:
    if signal.lot_id:
        lot = next((l for l in lots if l.lot_id == signal.lot_id), None)
        if lot is not None:
            return lot
    sym = signal.symbol.strip().upper()
    return next(
        (
            l for l in lots
            if l.status == LotStatus.OPEN and l.qty > 0 and l.algo_id == INFINITE_ALGO_ID
            and l.symbol.strip().upper() == sym
        ),
        None,
    )


def load_infinite_context(services: Any, signal: Signal) -> Optional[InfiniteOrderContext]:
    """Recompute today's V4.0 status and recommended orders for the dialog (None if data is unavailable)."""
    if signal.algo_id != INFINITE_ALGO_ID:
        return None
    try:
        from core.market_calendar import market_now

        lot = find_infinite_lot(services.sheet.load_lots(), signal)
        params = services.sheet.load_algorithm_configs().get(INFINITE_ALGO_ID, {}).get("params", {})
        df = services.data_provider.get_daily_ohlcv(
            signal.symbol, market="US", lookback_days=OHLCV_LOOKBACK_DAYS, include_live_quote=True
        )
        current_price = USInfiniteBuyingAlgorithm._latest_price(df) if df is not None and not df.empty else 0.0
        if current_price <= 0:
            current_price = float(signal.price or 0.0)
        if current_price <= 0:
            return None
        algo = USInfiniteBuyingAlgorithm()
        session_date = market_now("US").strftime("%Y-%m-%d")
        rt = algo.runtime_snapshot(signal.symbol, lot=lot, params=params, current_price=current_price)
        if rt["reverse"] and df is not None and not df.empty:
            rt["reverse_base_price"] = algo.reverse_base_price(df, session_date=session_date)
        recs: List[Signal] = []
        if df is not None and not df.empty:
            recs = algo.generate_daily_signals(
                signal.symbol, df, lot=lot, params=params,
                extra={"session_date": session_date, "current_price": current_price},
            )
        return InfiniteOrderContext(lot=lot, rt=rt, recommendations=recs)
    except Exception:  # evidence only: never block the order flow
        return None


def _usd(v: Optional[float]) -> str:
    if v is None:
        return "-"
    return f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}"


def _esc(text: str) -> str:
    return text.replace("$", "\\$")


def render_status_panel(rt: Dict[str, Any]) -> None:
    division = int(rt["division_count"])
    t_val = float(rt["t_val"])
    if rt["reverse"]:
        phase = "리버스 2단계 (5일평균 매도 · 쿼터매수)" if rt["reverse_first_sell_done"] else "리버스 1단계 (무조건 매도)"
        mode_badge = f"🔁 리버스모드 · {phase}"
    elif not rt["has_pos"]:
        mode_badge = "🆕 신규 진입 (보유 없음)"
    else:
        mode_badge = f"▶️ 일반모드 · {'전반전' if rt['first_half'] else '후반전'}"
    status = _STATUS_LABELS.get(rt["status"], rt["status"])

    with st.container(border=True):
        st.markdown(f"**📋 무한매수 V4.0 현황** · {mode_badge} · 상태: **{status}**")
        st.progress(
            min(1.0, max(0.0, t_val / max(1, division))),
            text=f"진행 회차 T = {t_val:g} / {division} ({t_val / max(1, division) * 100:.0f}%)",
        )
        c1, c2, c3, c4 = st.columns(4)
        if rt["reverse"]:
            c1.metric(
                "5일 평균 기준가",
                _usd(rt.get("reverse_base_price")),
                "리버스 2단계 LOC" if rt["reverse_first_sell_done"] else "1단계 무조건 매도",
                delta_color="off",
                help=_REVERSE_BASE_HELP,
            )
            c2.metric(
                "복귀 기준가",
                _usd(rt.get("recovery_price")),
                f"평단 -{rt['target_roi'] * 100:.0f}%",
                delta_color="off",
                help=_RECOVERY_HELP,
            )
        elif rt["has_pos"]:
            c1.metric(
                "별% · 별지점", f"{rt['star_pct']:+.2f}%", _usd(rt["star_point"]), delta_color="off", help=_STAR_HELP
            )
            c2.metric(
                "목표가", _usd(rt["target_price"]), f"+{rt['target_roi'] * 100:.1f}%", delta_color="off", help=_TARGET_HELP
            )
        else:
            c1.metric("별%", "-", help=_STAR_HELP)
            c2.metric("목표 익절률", f"+{rt['target_roi'] * 100:.1f}%", help=_TARGET_HELP)
        c3.metric("1회매수금", _usd(rt["one_round"]), help=_ONE_ROUND_HELP)
        c4.metric(
            "잔금 / 예산", _usd(rt["cash"]), f"예산 {_usd(rt['total_budget_usd'])}", delta_color="off", help=_CASH_HELP
        )
        extra = [f"보유 {rt['total_qty']:,}주 · 평단 {_usd(rt['avg_price'])}", f"현 사이클 실현손익 {_usd(rt['realized_pnl'])}"]
        if rt["reverse"] and rt["recovery_price"]:
            extra.append(f"일반모드 복귀: 현재가 > {_usd(rt['recovery_price'])} (T ≤ {division - 1})")
        st.caption(_esc(" · ".join(extra)))


def render_recommendation_table(ctx: InfiniteOrderContext, selected_idx: Optional[int]) -> None:
    if not ctx.recommendations:
        if ctx.rt["status"] in {"PAUSED", "STOPPED"}:
            st.caption("일시중지/중단 상태라 오늘 매수 추천은 없습니다.")
        else:
            st.caption("오늘 추천 주문이 없습니다.")
        return
    rows = []
    for i, rec in enumerate(ctx.recommendations):
        proj = USInfiniteBuyingAlgorithm.project_after_fill(
            ctx.rt, rec.action.value, int(rec.qty or 0), float(rec.price or 0.0), rec.metadata or {}
        )
        rows.append(
            {
                "선택": "👉" if i == selected_idx else "",
                "구분": ("🟢 " if rec.action == SignalAction.BUY else "🔴 ") + v4_kind_label(rec),
                "유형": rec.price_type.value,
                "가격": f"${float(rec.price or 0):,.2f}",
                "수량": f"{int(rec.qty or 0):,}주",
                "금액": f"${int(rec.qty or 0) * float(rec.price or 0):,.2f}",
                "체결 시 T": f"{proj['t_before']:g} → {proj['t_after']:g}",
            }
        )
    st.markdown("**🗓️ 오늘의 추천 주문 (V4.0 당일 세트)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def diff_vs_recommendation(
    rec: Signal, action: SignalAction, price_type: PriceType, price: float, qty: int
) -> List[str]:
    diffs: List[str] = []
    if action != rec.action:
        diffs.append(f"방향 {rec.action.value}→{action.value}")
    if price_type != rec.price_type:
        diffs.append(f"유형 {rec.price_type.value}→{price_type.value}")
    if price_type.requires_price and abs(float(price) - float(rec.price or 0.0)) >= 0.005:
        diffs.append(f"가격 ${float(rec.price or 0):,.2f}→${float(price):,.2f}")
    if int(qty) != int(rec.qty or 0):
        diffs.append(f"수량 {int(rec.qty or 0):,}주→{int(qty):,}주")
    return diffs


def render_recommendation_badge(
    rec: Optional[Signal],
    action: SignalAction,
    price_type: PriceType,
    price: float,
    qty: int,
    projection: Optional[Dict[str, float]],
) -> None:
    proj_txt = ""
    if projection is not None:
        proj_txt = (
            f" · 체결 시 T {projection['t_before']:g} → {projection['t_after']:g}"
            f" · 잔금 {_usd(projection['cash_before'])} → {_usd(projection['cash_after'])}"
        )
        if projection.get("mode_after") == "REVERSE" and action == SignalAction.BUY:
            proj_txt += " · ⚠️ 체결 시 리버스모드 진입"
    if rec is None:
        st.info(_esc(f"ℹ️ 직접 입력 주문 (알고리즘 추천 아님){proj_txt}"))
        return
    diffs = diff_vs_recommendation(rec, action, price_type, price, qty)
    if not diffs:
        st.success(_esc(f"✅ 알고리즘 추천 주문 그대로: {v4_kind_label(rec)}{proj_txt}"))
    else:
        st.warning(
            _esc(
                f"⚠️ 추천과 다름 ({v4_kind_label(rec)}): {', '.join(diffs)}{proj_txt}"
                " — T값은 추천 주문 규칙대로 반영됩니다."
            )
        )
