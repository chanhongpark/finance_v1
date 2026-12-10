"""Page 5: Cash / Deposit — KR & US Buyable Cash Overview and Per-Symbol Buying Power."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from ui.auth import AppServices

_KST = ZoneInfo("Asia/Seoul")
_CASH_CACHE_KEY = "_cash_overview_cache"


def _fmt_krw(val: float) -> str:
    return f"{val:,.0f}원"


def _fmt_usd(val: float) -> str:
    return f"-${abs(val):,.2f}" if val < 0 else f"${val:,.2f}"


def _fetch_overview(services: AppServices, force: bool = False) -> Dict[str, Any]:
    cache: Optional[Dict[str, Any]] = st.session_state.get(_CASH_CACHE_KEY)
    if cache is not None and not force:
        return cache
    data = services.kis.inquire_buyable_cash_overview()
    payload = {
        "data": data,
        "fetched_at": datetime.now(_KST),
    }
    st.session_state[_CASH_CACHE_KEY] = payload
    return payload


def _render_kr_section(kr: Optional[Dict[str, Any]], err: Optional[str]) -> None:
    st.subheader("🇰🇷 국내주식 예수금 (KRW)")
    if err:
        st.error(f"국내주식 예수금 조회 실패: {err}")
        return
    if not kr:
        st.info("국내주식 예수금 정보가 없습니다.")
        return

    if kr.get("psbl_error"):
        st.warning(
            f"⚠️ 매수가능조회(TTTC8908R) 일시 오류로 잔고 예수금 기준을 표시합니다: {kr['psbl_error']}"
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "매수가능현금",
        _fmt_krw(kr["ord_psbl_cash"]),
        help="KIS 주문가능현금 (미체결 주문 예약금 등이 반영된 실제 현금 매수 가능액)",
    )
    c2.metric(
        "미수없는 매수가능",
        _fmt_krw(kr["nrcvb_buy_amt"]),
        help="미수 발생 없이 100% 현금으로 매수 가능한 금액",
    )
    c3.metric(
        "D+2 예수금 (가수도정산)",
        _fmt_krw(kr["prvs_rcdl_excc_amt"]),
        help="체결 결제(T+2) 완료 기준 예상 예수금",
    )
    c4.metric(
        "총 평가금액",
        _fmt_krw(kr["tot_evlu_amt"]),
        help="국내 보유주식 평가금액 + 예수금 기준 계좌 총 평가금액",
    )

    rows = [
        {"항목": "주문가능현금 (매수가능)", "금액": _fmt_krw(kr["ord_psbl_cash"]), "설명": "현재 현금 주문 가능 금액"},
        {"항목": "미수없는 매수가능금액", "금액": _fmt_krw(kr["nrcvb_buy_amt"]), "설명": "미수 없이 100% 현금 매수 가능"},
        {"항목": "최대 매수가능금액", "금액": _fmt_krw(kr["max_buy_amt"]), "설명": "증거금률 반영 최대 매수 가능"},
        {"항목": "예수금 (D+0)", "금액": _fmt_krw(kr["dnca_tot_amt"]), "설명": "당일 예수금 총액"},
        {"항목": "익일정산금액 (D+1)", "금액": _fmt_krw(kr["nxdy_excc_amt"]), "설명": "D+1 결제 반영 예수금"},
        {"항목": "가수도정산금액 (D+2)", "금액": _fmt_krw(kr["prvs_rcdl_excc_amt"]), "설명": "D+2 결제 반영 예수금"},
        {"항목": "국내주식 평가금액", "금액": _fmt_krw(kr["stock_eval_amt"]), "설명": "보유 국내주식 평가액"},
    ]
    if kr.get("ruse_psbl_amt", 0.0) > 0:
        rows.append({"항목": "재사용가능금액", "금액": _fmt_krw(kr["ruse_psbl_amt"]), "설명": "매도대금 재사용 가능액"})
    if kr.get("cma_evlu_amt", 0.0) > 0:
        rows.append({"항목": "CMA 평가금액", "금액": _fmt_krw(kr["cma_evlu_amt"]), "설명": "주문가능 포함 CMA 잔고"})

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_us_section(us: Optional[Dict[str, Any]], err: Optional[str]) -> None:
    st.subheader("🇺🇸 미국주식 예수금 (USD)")
    if err:
        st.error(f"미국주식 예수금 조회 실패: {err}")
        return
    if not us:
        st.info("미국주식 예수금 정보가 없습니다.")
        return

    buyable_usd = float(us.get("buyable_usd", 0.0) or 0.0)
    pure_usd = float(us.get("ord_psbl_frcr_amt", 0.0) or 0.0)
    integrated_usd = float(us.get("frcr_ord_psbl_amt1", 0.0) or 0.0)
    exrt = float(us.get("exrt", 0.0) or 0.0)
    stock_eval_usd = float(us.get("stock_eval_usd", 0.0) or 0.0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "매수가능금액 (USD)",
        _fmt_usd(buyable_usd),
        help="해외주식 매수가능금액 (통합증거금 사용 시 원화 예수금 환산액 포함)",
    )
    c2.metric(
        "외화 주문가능 (순수 USD)",
        _fmt_usd(pure_usd),
        help="계좌에 보유 중인 순수 달러(USD) 예수금 기준 매수가능금액",
    )
    c3.metric(
        "적용 환율",
        f"{exrt:,.2f}원" if exrt > 0 else "-",
        help="KIS 해외주식 매수가능금액 산출 적용 환율 (KRW/USD)",
    )
    c4.metric(
        "미국주식 평가금액",
        _fmt_usd(stock_eval_usd),
        help="보유 미국주식 평가액 (USD)",
    )

    if integrated_usd > pure_usd + 0.01:
        pure_esc = _fmt_usd(pure_usd).replace("$", r"\$")
        integ_esc = _fmt_usd(integrated_usd).replace("$", r"\$")
        st.caption(
            f"ℹ️ 통합증거금이 활성화되어 있어 순수 외화 예수금({pure_esc}) 외에 원화 예수금이 포함된 "
            f"매수가능금액({integ_esc})이 표시됩니다."
        )

    rows = [
        {
            "항목": "매수가능금액 (최종 USD)",
            "금액": _fmt_usd(buyable_usd),
            "원화 환산": _fmt_krw(buyable_usd * exrt) if exrt > 0 else "-",
            "설명": "통합증거금 포함 실제 매수 가능 USD",
        },
        {
            "항목": "외화 주문가능금액 (순수 USD)",
            "금액": _fmt_usd(pure_usd),
            "원화 환산": _fmt_krw(pure_usd * exrt) if exrt > 0 else "-",
            "설명": "보유 달러 기준 주문 가능 금액",
        },
        {
            "항목": "미국주식 평가금액",
            "금액": _fmt_usd(stock_eval_usd),
            "원화 환산": _fmt_krw(stock_eval_usd * exrt) if exrt > 0 else "-",
            "설명": "보유 미국주식 평가액",
        },
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_symbol_buying_power_checker(services: AppServices) -> None:
    st.subheader("🧮 종목별 매수가능 수량 조회")
    st.caption("특정 종목과 주문 단가를 입력하면 KIS 기준으로 실제 매수 가능한 수량과 금액을 바로 확인할 수 있습니다.")

    col_m, col_s, col_p, col_b = st.columns([1, 2, 2, 1.5])
    market = col_m.selectbox("시장", options=["KR", "US"], key="cash_chk_market")
    default_sym = "005930" if market == "KR" else "TQQQ"
    symbol = col_s.text_input("종목코드", value=default_sym, key=f"cash_chk_sym_{market}").strip().upper()
    price = col_p.number_input(
        "주문 단가 (0이면 현재가 자동 조회)",
        min_value=0.0,
        value=0.0,
        step=100.0 if market == "KR" else 1.0,
        format="%.0f" if market == "KR" else "%.2f",
        key=f"cash_chk_price_{market}",
    )
    col_b.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    if not col_b.button("조회", key="cash_chk_btn", type="primary", width="stretch"):
        return

    if not symbol:
        st.warning("종목코드를 입력하세요.")
        return

    eff_price = float(price)
    if eff_price <= 0:
        try:
            q = services.kis.get_current_price(symbol, market=market)
            eff_price = float((q or {}).get("price", 0.0) or 0.0)
        except Exception:
            eff_price = 0.0

    if eff_price <= 0:
        st.warning("현재가를 조회할 수 없습니다. 주문 단가를 직접 입력해 주세요.")
        return

    try:
        if market == "KR":
            res = services.kis.inquire_kr_buyable_cash(symbol=symbol, price=eff_price)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("기준 단가", _fmt_krw(eff_price))
            r2.metric("주문가능현금", _fmt_krw(res["ord_psbl_cash"]))
            r3.metric("미수없는 매수가능수량", f"{res['nrcvb_buy_qty']:,}주")
            r4.metric("최대 매수가능수량", f"{res['max_buy_qty']:,}주")
        else:
            res = services.kis.inquire_us_buyable_cash_detail(symbol=symbol, price=eff_price)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("기준 단가", _fmt_usd(eff_price))
            r2.metric("매수가능금액", _fmt_usd(res["buyable_usd"]))
            r3.metric("매수가능수량 (외화)", f"{res['ord_psbl_qty']:,}주")
            r4.metric("최대 매수가능수량", f"{res['max_ord_psbl_qty']:,}주")
    except Exception as exc:
        st.error(f"종목별 매수가능 조회 실패: {exc}")


def render_cash(services: AppServices) -> None:
    st.title("💰 예수금 / 매수가능금액")
    if services.is_offline_demo:
        st.info("⚙️ 로컬/데모 모드입니다. 모의 예수금(MockKISClient) 기준으로 표시됩니다.")

    b1, b2 = st.columns([1.5, 4.5])
    force_refresh = b1.button("🔄 예수금 새로고침", type="primary", width="stretch")

    with st.spinner("KIS 계좌 예수금 및 매수가능금액을 조회 중입니다..."):
        payload = _fetch_overview(services, force=force_refresh)

    fetched_at: datetime = payload["fetched_at"]
    b2.caption(f"마지막 조회: {fetched_at.strftime('%Y-%m-%d %H:%M:%S KST')}")

    overview: Dict[str, Any] = payload["data"]
    _render_kr_section(overview.get("kr"), overview.get("kr_error"))
    st.divider()
    _render_us_section(overview.get("us"), overview.get("us_error"))
    st.divider()
    _render_symbol_buying_power_checker(services)
