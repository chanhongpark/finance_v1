"""Page 7: Pension Savings (연금저축) — HAA (50%) + LAA (50%) with dedicated Sheet & KIS account."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.ledger.models import utc_now_iso
from core.pension.defaults import (
    collect_mapped_kr_symbols,
    collect_required_us_tickers,
    default_asset_map_rows,
)
from core.pension.execution import wait_for_sell_fills
from core.pension.macro_data import (
    extract_close_series,
    fetch_unrate_series,
    fetch_us_signal_histories,
)
from core.pension.strategies import (
    build_rebalance_plan,
    calc_haa_momentum,
    combine_allocations,
    evaluate_haa,
    evaluate_laa,
    to_monthly_closes,
)
from ui.auth import AppServices


_ETF_LISTING_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "shared" / "listing_KRX_ETF.json"


@st.cache_data(ttl=3600)
def _load_krx_etf_name_map() -> Dict[str, str]:
    if not _ETF_LISTING_PATH.exists():
        return {}
    try:
        items = json.loads(_ETF_LISTING_PATH.read_text(encoding="utf-8"))
        return {
            str(it["symbol"]).strip(): str(it["name"]).strip()
            for it in items
            if isinstance(it, dict) and it.get("symbol")
        }
    except Exception:
        return {}


def _fmt_pct(val: Optional[float], signed: bool = False) -> str:
    if val is None:
        return "-"
    return f"{val * 100:+.2f}%" if signed else f"{val * 100:.1f}%"


def _build_fitted_line_chart(
    df: pd.DataFrame,
    *,
    y_title: str = "",
    y_suffix: str = "",
    dashed_cols: Optional[set[str]] = None,
    x_tickformat: str = "%Y-%m",
    height: int = 290,
) -> go.Figure:
    """Build a Plotly line chart with tight X/Y axis ranges fitted to the actual data."""
    dashed = dashed_cols or set()
    fig = go.Figure()
    palette = ["#2563EB", "#F59E0B", "#10B981", "#EF4444"]
    for idx, col in enumerate(df.columns):
        s = df[col].dropna()
        if s.empty:
            continue
        is_dashed = col in dashed
        line_color = "#64748B" if col == "기준선(0%)" else palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=s.index,
                y=s.values,
                mode="lines",
                name=str(col),
                line=dict(
                    color=line_color,
                    width=1.5 if is_dashed else 2.2,
                    dash="dash" if is_dashed else "solid",
                ),
                hovertemplate=f"{col}: %{{y:,.2f}}{y_suffix}<extra></extra>",
            )
        )

    valid_vals = pd.to_numeric(df.to_numpy().ravel(), errors="coerce")
    valid_vals = valid_vals[~pd.isna(valid_vals)]
    y_range = None
    if len(valid_vals) > 0:
        y_min = float(valid_vals.min())
        y_max = float(valid_vals.max())
        span = y_max - y_min
        pad = (span * 0.12) if span > 0 else max(abs(y_max) * 0.05, 0.5)
        low = y_min - pad
        if y_min >= 0 and low < 0:
            low = 0.0
        y_range = [low, y_max + pad]

    x_index = df.dropna(how="all").index
    x_range = [x_index.min(), x_index.max()] if len(x_index) > 0 else None

    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=28, b=16),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(
            range=x_range,
            tickformat=x_tickformat,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.2)",
        ),
        yaxis=dict(
            title=y_title,
            range=y_range,
            ticksuffix=y_suffix,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.2)",
        ),
    )
    return fig


def _parse_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


_HAA_INFO_MD = """
**HAA (Hybrid Asset Allocation) 지표 · 신호 해석**
- **카나리아 자산 (`TIP`)**: 미국 물가연동국채(TIP)의 모멘텀 점수로 시장 전체의 위험 선호 여부를 판단합니다.
  - 점수 **`> 0`** → **공격 모드 (ON)**
  - 점수 **`≤ 0`** 또는 데이터 부족 → **방어 모드 (OFF)**
- **모멘텀 점수 산식** (`연금저축 설정`에서 변경 가능, 월말 종가 13개월 이상 필요)
  - `avg_13612` (기본, 원본 HAA): `(1M + 3M + 6M + 12M) / 4`
  - `weighted_13612w` (가중 13612W): `12×1M + 4×3M + 2×6M + 1×12M`
- **배분 규칙**
  - **공격 모드**: 공격 자산(8개) 중 점수 **상위 4개** 균등 배분(각 25%). 단, 상위 4개 중 **점수 `≤ 0`**인 슬롯은 방어 자산 1위로 대체합니다.
  - **방어 모드**: 방어 자산(`IEF`, `BIL`) 중 점수 **1위** 자산에 100% 배분합니다.
- **비중 기준**: 이 탭의 `HAA 비중`은 HAA 내부(합 100%) 기준이며, `현황 · 리밸런싱`에서는 설정 비율(기본 50%)을 곱해 LAA와 합산(Netting)합니다.
"""

_LAA_INFO_MD = """
**LAA (Lethargic Asset Allocation) 지표 · 신호 해석**
- **기본 자산 구성**
  - **고정 75%**: `IWD`(S&P500) · `GLD`(금) · `IEF`(미국채10년) 각 **25%**
  - **타이밍 25%**: 거시 국면에 따라 **`QQQ`**(확장/성장) 또는 **`SHY`**(침체/방어) 선택
- **핵심 지표**
  - **SPY 추세 필터**: 현재가가 이동평균(기본 `200일`, 설정 시 `10개월`) **상회 / 하회** 여부
  - **미국 실업률 (`UNRATE`)**: 최신 실업률이 `12개월 이동평균(12MA)` **하회 / 상회** 여부
    - 조회 순서: 설정의 **수동 입력값** → **BLS 공개 API**(`LNS14000000`) → **FRED CSV**(`UNRATE`)
- **국면 판정 규칙**
  - **`SPY < MA` 이면서 동시에 `UNRATE > 12MA`** (하락 추세 + 실업률 상승)일 때만 **`침체/방어 (SHY)`**
  - 둘 중 하나라도 양호하면 **`확장/성장 (QQQ)`**
  - 단, `SPY`나 `UNRATE` 데이터가 부족하면 보수적으로 **`침체/방어 (SHY)`** 처리
"""


def _sync_pension_kis_holdings(
    services: AppServices,
    kr_names: Dict[str, str],
) -> tuple[List[Dict[str, Any]], float, str]:
    """Fetch holdings and buyable cash from dedicated pension KIS client and persist to pension Sheet."""
    pension_kis = services.pension_kis
    pension_sheet = services.pension_sheet
    if pension_kis is None or pension_sheet is None:
        return [], 0.0, "연금저축 KIS/시트 서비스가 초기화되지 않았습니다."

    etf_names = _load_krx_etf_name_map()
    raw_holdings = pension_kis.inquire_balance(market="KR")
    cash_info = pension_kis.inquire_kr_buyable_cash()
    cash_krw = float(
        cash_info.get("orderable_cash")
        or cash_info.get("cash")
        or cash_info.get("nrcvb_buy_amt")
        or 0.0
    )

    now_iso = utc_now_iso()
    synced: List[Dict[str, Any]] = []
    for h in raw_holdings:
        sym = str(h.get("symbol", "")).strip()
        qty = int(float(h.get("qty", 0) or 0))
        if not sym or qty <= 0:
            continue
        is_mapped = sym in kr_names
        name = kr_names.get(sym) or etf_names.get(sym) or str(h.get("name", "")).strip() or sym
        synced.append({
            "symbol": sym,
            "name": name,
            "qty": qty,
            "avg_price": float(h.get("avg_price", 0) or 0),
            "current_price": float(h.get("current_price", 0) or h.get("avg_price", 0) or 0),
            "classification": "STRATEGY" if is_mapped else "EXISTING",
            "updated_at": now_iso,
            "note": "KIS 잔고 동기화",
        })

    pension_sheet.replace_holdings(synced)
    pension_sheet.save_settings({"manual_cash_krw": str(round(cash_krw, 0))})
    pension_sheet.append_audit(
        actor=f"user:{services.ctx.user_id}",
        action="SYNC_KIS_BALANCE",
        detail=f"holdings={len(synced)}, cash={cash_krw:,.0f}",
    )
    return synced, cash_krw, f"KIS 잔고 동기화 완료: {len(synced)}종목 (예수금 {cash_krw:,.0f}원)"


def _compute_signal_bundle(
    services: AppServices,
    asset_map: List[Dict[str, Any]],
    settings: Dict[str, str],
) -> Dict[str, Any]:
    tickers = collect_required_us_tickers(asset_map)
    histories, errors = fetch_us_signal_histories(services.data_provider, tickers, lookback_days=1150)
    daily_closes = {t: extract_close_series(df) for t, df in histories.items()}
    unrate_series = fetch_unrate_series()

    haa_method = str(settings.get("haa_momentum_method", "avg_13612"))
    laa_trend = str(settings.get("laa_trend_method", "sma200"))
    haa_w = float(settings.get("haa_weight", "0.5") or 0.5)
    laa_w = float(settings.get("laa_weight", "0.5") or 0.5)
    manual_unrate = _parse_float(settings.get("manual_unrate_value"))
    manual_unrate_ma12 = _parse_float(settings.get("manual_unrate_ma12"))

    haa_res = evaluate_haa(daily_closes, asset_map, method=haa_method)
    laa_res = evaluate_laa(
        daily_closes,
        unrate_series,
        asset_map,
        trend_method=laa_trend,
        manual_unrate_value=manual_unrate,
        manual_unrate_ma12=manual_unrate_ma12,
    )
    combined, haa_contrib, laa_contrib = combine_allocations(
        haa_res, laa_res, haa_weight=haa_w, laa_weight=laa_w
    )

    return {
        "computed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "haa": haa_res,
        "laa": laa_res,
        "combined": combined,
        "haa_contrib": haa_contrib,
        "laa_contrib": laa_contrib,
        "unrate_series": unrate_series,
        "spy_closes": daily_closes.get("SPY", pd.Series(dtype=float)),
        "canary_closes": daily_closes.get(haa_res.canary_ticker, pd.Series(dtype=float)),
        "fetch_errors": errors,
    }


def _fetch_kr_live_prices(
    services: AppServices,
    symbols: List[str],
    holdings: List[Dict[str, Any]],
) -> Dict[str, float]:
    prices: Dict[str, float] = {}
    for h in holdings:
        sym = str(h.get("symbol", "")).strip()
        px = float(h.get("current_price") or h.get("avg_price") or 0)
        if sym and px > 0:
            prices[sym] = px

    pension_kis = services.pension_kis
    if pension_kis is None:
        return prices

    for sym in sorted(set(s for s in symbols if s)):
        try:
            q = pension_kis.get_current_price(sym, market="KR")
            if q and float(q.get("price", 0) or 0) > 0:
                prices[sym] = float(q["price"])
        except Exception:
            continue
    return prices


def render_pension(services: AppServices) -> None:
    st.title("연금저축", icon=":material/savings:")

    if not services.ctx.has_pension_access or services.pension_sheet is None:
        st.error(
            "연금저축 메뉴가 활성화되어 있지 않습니다. "
            "Secrets/`.env`에 `ENABLE_PENSION=true`와 별도 `PENSION_SHEET_ID`를 설정해 주세요."
        )
        return

    pension_sheet = services.pension_sheet
    pension_ctx = services.ctx.build_pension_kis_context()
    kis_mode = "실전투자(REAL)" if not pension_ctx.is_mock else "모의/Mock"
    acct_tail = pension_ctx.credentials.account_prefix[-4:] if pension_ctx.credentials.account_prefix else "미설정"
    kis_conn_label = (
        f"연금 KIS 연결됨 ({kis_mode}, 계좌 끝자리 `{acct_tail}`)"
        if services.ctx.credentials.has_pension_kis_credentials
        else "연금 KIS 키 미설정 (Mock 클라이언트 사용 중)"
    )
    st.caption(
        f"HAA(50%) + LAA(50%) 통합 자산배분 · 전용 시트 `{pension_sheet.sheet_id}` · {kis_conn_label}"
    )

    settings = pension_sheet.load_settings()
    asset_map = pension_sheet.load_asset_map() or default_asset_map_rows()
    kr_names = collect_mapped_kr_symbols(asset_map)
    holdings = pension_sheet.load_holdings()
    cash_krw = float(settings.get("manual_cash_krw", "0") or 0)

    tab_overview, tab_signals, tab_history, tab_settings = st.tabs([
        "현황 · 리밸런싱",
        "전략 상세 (HAA / LAA)",
        "거래 이력 · 보유 관리",
        "연금저축 설정",
    ])

    # ------------------------------------------------------------------
    # Tab 1: Overview & Rebalance
    # ------------------------------------------------------------------
    with tab_overview:
        c_btn1, c_btn2, c_btn3 = st.columns([1.2, 1.2, 2.6])
        if c_btn1.button("KIS 잔고 동기화", icon=":material/sync:", width="stretch", type="primary"):
            with st.spinner("연금저축 KIS 계좌 잔고와 예수금을 불러오는 중..."):
                try:
                    holdings, cash_krw, msg = _sync_pension_kis_holdings(services, kr_names)
                    st.session_state["pension_last_sync_msg"] = msg
                    st.success(msg)
                    st.rerun()
                except Exception as exc:
                    st.error(f"KIS 잔고 동기화 실패: {type(exc).__name__}: {exc}")

        if c_btn2.button("시그널 계산 / 새로고침", icon=":material/analytics:", width="stretch"):
            with st.spinner("미국 원본 ETF 및 실업률(UNRATE) 데이터를 조회하는 중..."):
                bundle = _compute_signal_bundle(services, asset_map, settings)
                needed_kr_syms = list(bundle["combined"].keys()) + [str(h.get("symbol", "")) for h in holdings]
                st.session_state["pension_live_prices"] = _fetch_kr_live_prices(services, needed_kr_syms, holdings)
                st.session_state["pension_signal_bundle"] = bundle
                st.rerun()

        bundle = st.session_state.get("pension_signal_bundle")
        if bundle:
            c_btn3.caption(f"최근 시그널 계산 시각: `{bundle['computed_at']}`")
        else:
            c_btn3.info("먼저 **시그널 계산 / 새로고침** 버튼을 눌러 HAA/LAA 목표 비중을 계산하세요.")

        if bundle:
            haa_res = bundle["haa"]
            laa_res = bundle["laa"]
            combined = bundle["combined"]
            haa_contrib = bundle["haa_contrib"]
            laa_contrib = bundle["laa_contrib"]
            live_prices = st.session_state.get("pension_live_prices", {})

            for w in haa_res.warnings + laa_res.warnings:
                st.warning(w)
            if bundle.get("fetch_errors"):
                err_txt = ", ".join(f"{k}({v})" for k, v in bundle["fetch_errors"].items())
                st.warning(f"일부 미국 시그널 티커 조회 실패: {err_txt}")

            include_existing = str(settings.get("include_existing_in_equity", "false")).lower() == "true"
            min_trade_krw = float(settings.get("min_trade_krw", "100000") or 100_000)

            rows, summary = build_rebalance_plan(
                combined_weights=combined,
                haa_contrib=haa_contrib,
                laa_contrib=laa_contrib,
                kr_names=kr_names,
                holdings=holdings,
                cash_krw=cash_krw,
                live_prices=live_prices,
                include_existing_in_equity=include_existing,
                min_trade_krw=min_trade_krw,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("총 계좌 평가금액", f"{summary['total_account_value']:,.0f}원")
            m2.metric("전략 편입 평가", f"{summary['strategy_stock_value']:,.0f}원")
            m3.metric("기존 보유(미편입)", f"{summary['existing_stock_value']:,.0f}원")
            m4.metric("주문가능 예수금", f"{summary['cash_krw']:,.0f}원")

            s1, s2, s3, s4, s_info = st.columns([1.1, 1.1, 1.1, 1.1, 0.55])
            s1.metric(
                "HAA 모드",
                haa_res.mode_label,
                help="카나리아(TIP) 모멘텀 > 0이면 공격 모드(상위 4개), ≤ 0이면 방어 모드(방어 1위 100%)입니다.",
            )
            s2.metric(
                f"카나리아 ({haa_res.canary_ticker})",
                _fmt_pct(haa_res.canary_score, signed=True),
                help="TIP 1/3/6/12M 모멘텀 점수. 0% 초과 시 위험자산 선호(공격), 0% 이하 시 안전자산 선호(방어).",
            )
            s3.metric(
                "LAA 국면",
                laa_res.regime_label,
                help="SPY < MA 이면서 UNRATE > 12MA가 동시 충족될 때만 침체/방어(SHY), 그 외는 확장/성장(QQQ)입니다.",
            )
            unrate_txt = (
                f"{laa_res.unrate_value:.1f}% / {laa_res.unrate_ma12:.2f}%"
                if laa_res.unrate_value is not None and laa_res.unrate_ma12 is not None
                else "-"
            )
            s4.metric(
                "UNRATE / 12MA",
                unrate_txt,
                help="미국 최신 실업률(UNRATE)과 12개월 이동평균(12MA). 실업률이 12MA보다 낮으면 고용 양호 신호입니다.",
            )
            with s_info:
                st.write("")
                with st.popover("해석", icon=":material/info:", width="stretch"):
                    st.markdown(_HAA_INFO_MD)
                    st.divider()
                    st.markdown(_LAA_INFO_MD)

            st.subheader("통합 목표 비중 및 현재 보유 현황")
            st.caption(
                "기존에 매수한 알고리즘 미편입 종목은 **기존보유(유지)**로 함께 표시되며 자동 매도 대상에서 제외됩니다."
            )
            table_data = []
            for r in rows:
                table_data.append({
                    "구분": "전략" if r.classification == "STRATEGY" else "기존보유",
                    "종목코드": r.symbol,
                    "종목명": r.name,
                    "HAA 비중": f"{r.haa_target_weight * 100:.1f}%" if r.classification == "STRATEGY" else "-",
                    "LAA 비중": f"{r.laa_target_weight * 100:.1f}%" if r.classification == "STRATEGY" else "-",
                    "목표 비중": f"{r.target_weight * 100:.1f}%" if r.classification == "STRATEGY" else "-",
                    "현재 비중": f"{r.current_weight * 100:.1f}%",
                    "보유수량": r.qty,
                    "현재가": f"{r.price:,.0f}",
                    "평가금액": f"{r.current_value_krw:,.0f}",
                    "괴리금액": f"{r.diff_value_krw:+,.0f}" if r.classification == "STRATEGY" else "-",
                    "제안": f"{r.order_side} {r.order_qty}주" if r.order_side != "HOLD" else "유지",
                })
            if table_data:
                st.dataframe(pd.DataFrame(table_data), hide_index=True, width="stretch")

            # Actionable order proposals via dedicated pension KIS client
            proposals = [r for r in rows if r.order_side in {"BUY", "SELL"} and r.order_qty > 0]
            st.subheader("리밸런싱 주문 실행 (연금저축 KIS)")
            if not proposals:
                st.info("최소 주문 금액 이상의 리밸런싱 주문 제안이 없습니다.")
            else:
                prop_df = pd.DataFrame([
                    {
                        "선택": True,
                        "매매": r.order_side,
                        "종목코드": r.symbol,
                        "종목명": r.name,
                        "주문수량": r.order_qty,
                        "기준가격": int(round(r.price)),
                        "예상금액(원)": round(r.order_amount_krw),
                    }
                    for r in proposals
                ])
                # Execute SELLs before BUYs by default for cash availability
                prop_df = prop_df.sort_values(by=["매매"], ascending=[False]).reset_index(drop=True)
                edited_props = st.data_editor(
                    prop_df,
                    hide_index=True,
                    width="stretch",
                    key="pension_order_editor",
                    column_config={
                        "선택": st.column_config.CheckboxColumn("선택"),
                        "매매": st.column_config.TextColumn("매매", disabled=True),
                        "종목코드": st.column_config.TextColumn("종목코드", disabled=True),
                        "종목명": st.column_config.TextColumn("종목명", disabled=True),
                        "주문수량": st.column_config.NumberColumn("주문수량", min_value=1, step=1),
                        "기준가격": st.column_config.NumberColumn("기준가격", min_value=1, step=1),
                        "예상금액(원)": st.column_config.NumberColumn("예상금액(원)", disabled=True),
                    },
                )
                opt_c1, opt_c2 = st.columns([1.4, 1.0])
                order_type = opt_c1.radio(
                    "주문 유형",
                    options=["지정가", "시장가"],
                    horizontal=True,
                    key="pension_order_type",
                )
                sell_wait_timeout = float(
                    opt_c2.number_input(
                        "SELL 체결 대기(초)",
                        min_value=5,
                        max_value=300,
                        value=60,
                        step=5,
                        key="pension_sell_wait_timeout",
                        help="SELL과 BUY를 함께 선택하면 모든 SELL 체결이 확인될 때까지 대기한 뒤 BUY를 전송합니다.",
                    )
                )
                confirm_exec = st.checkbox(
                    "선택한 종목을 연금저축 계좌(KIS)로 주문 전송하고 전용 Google Sheet에 기록함을 확인합니다.",
                    key="pension_confirm_exec",
                )
                col_exec, col_snap = st.columns([1.2, 1.2])
                if col_exec.button("선택 주문 KIS 전송", type="primary", disabled=not confirm_exec, width="stretch"):
                    selected_rows = edited_props[edited_props["선택"] == True]  # noqa: E712
                    if selected_rows.empty:
                        st.warning("선택된 주문이 없습니다.")
                    else:
                        sell_rows = selected_rows[selected_rows["매매"].astype(str).str.upper() == "SELL"]
                        buy_rows = selected_rows[selected_rows["매매"].astype(str).str.upper() == "BUY"]
                        results_msg: List[str] = []
                        recorded_trades: List[Dict[str, Any]] = []
                        placed_sells: List[Dict[str, Any]] = []
                        trade_by_ord_no: Dict[str, Dict[str, Any]] = {}
                        sell_submit_failed = False

                        # Step 1: Submit SELL orders first
                        for _, row in sell_rows.iterrows():
                            sym = str(row["종목코드"]).strip()
                            name = str(row["종목명"]).strip()
                            qty = int(row["주문수량"])
                            price = float(row["기준가격"])
                            try:
                                res = services.pension_kis.place_order(
                                    symbol=sym,
                                    side="SELL",
                                    qty=qty,
                                    price=price,
                                    market="KR",
                                    price_type=order_type,
                                )
                                ok = bool(res.get("success"))
                                ord_no = str(res.get("order_no", ""))
                                msg = str(res.get("message", ""))
                                results_msg.append(f"{'✅' if ok else '❌'} SELL {name}({sym}) {qty}주 — {ord_no or msg}")
                                if ok:
                                    trade_rec = {
                                        "trade_date": utc_now_iso()[:10],
                                        "symbol": sym,
                                        "name": name,
                                        "side": "SELL",
                                        "qty": qty,
                                        "price": price,
                                        "amount": qty * price,
                                        "order_no": ord_no,
                                        "strategy_source": "HAA+LAA",
                                        "note": f"KIS {order_type} 주문 ({msg})",
                                    }
                                    recorded_trades.append(trade_rec)
                                    placed_sells.append({"order_no": ord_no, "symbol": sym, "name": name, "qty": qty})
                                    if ord_no:
                                        trade_by_ord_no[ord_no] = trade_rec
                                else:
                                    sell_submit_failed = True
                            except Exception as exc:
                                sell_submit_failed = True
                                results_msg.append(f"❌ SELL {name}({sym}) {qty}주 — 오류: {type(exc).__name__}: {exc}")

                        # Step 2: Poll SELL fills before submitting BUY orders
                        proceed_buy = not buy_rows.empty
                        rebalance_status = "ORDERED"
                        rebalance_note_suffix = ""
                        if not buy_rows.empty and not sell_rows.empty:
                            if sell_submit_failed:
                                proceed_buy = False
                                rebalance_status = "SELL_PARTIAL_FAILED"
                                rebalance_note_suffix = " (SELL 전송 실패로 BUY 보류)"
                                results_msg.append("⚠️ 일부 SELL 주문 전송에 실패하여 BUY 주문을 보류했습니다.")
                            elif placed_sells:
                                with st.status("매도(SELL) 체결 확인 대기 중...", expanded=True) as status_box:
                                    progress_text = st.empty()

                                    def _on_poll_progress(done: int, total: int, elapsed: float, statuses: Dict[str, Any]) -> None:
                                        lines = [f"체결 완료: **{done}/{total}건** ({elapsed:.0f}초 / 최대 {sell_wait_timeout:.0f}초)"]
                                        for s in statuses.values():
                                            state_icon = "✅" if s.is_filled else "⏳"
                                            err_txt = f" (조회오류: {s.error})" if s.error else ""
                                            lines.append(f"- {state_icon} {s.name}({s.symbol}) `{s.filled_qty}/{s.ord_qty}주`{err_txt}")
                                        progress_text.markdown("\n".join(lines))

                                    all_filled, poll_results = wait_for_sell_fills(
                                        services.pension_kis,
                                        placed_sells,
                                        timeout_sec=sell_wait_timeout,
                                        poll_interval_sec=2.0,
                                        on_progress=_on_poll_progress,
                                    )
                                    for ord_no, fr in poll_results.items():
                                        if fr.avg_price > 0 and ord_no in trade_by_ord_no:
                                            trade_by_ord_no[ord_no]["price"] = fr.avg_price
                                            trade_by_ord_no[ord_no]["amount"] = fr.filled_qty * fr.avg_price
                                    if all_filled:
                                        status_box.update(label="매도(SELL) 전량 체결 확인 완료 — BUY 주문 진행", state="complete")
                                        try:
                                            cash_info = services.pension_kis.inquire_kr_buyable_cash()
                                            refreshed_cash = float(
                                                cash_info.get("orderable_cash")
                                                or cash_info.get("cash")
                                                or cash_info.get("nrcvb_buy_amt")
                                                or 0.0
                                            )
                                            pension_sheet.save_settings({"manual_cash_krw": str(round(refreshed_cash, 0))})
                                            results_msg.append(f"💰 매도 체결 후 주문가능 예수금 갱신: {refreshed_cash:,.0f}원")
                                        except Exception as exc:
                                            results_msg.append(f"⚠️ 매도 후 예수금 재조회 실패 (BUY는 계속 진행): {type(exc).__name__}: {exc}")
                                    else:
                                        proceed_buy = False
                                        rebalance_status = "SELL_PENDING"
                                        rebalance_note_suffix = " (SELL 미체결로 BUY 보류)"
                                        status_box.update(label="매도(SELL) 체결 대기 시간 초과 — BUY 주문 보류", state="error")
                                        unfilled_desc = ", ".join(
                                            f"{fr.name}({fr.filled_qty}/{fr.ord_qty}주)"
                                            + (f" [{fr.error}]" if fr.error else "")
                                            for fr in poll_results.values()
                                            if not fr.is_filled
                                        )
                                        results_msg.append(
                                            f"⏸️ SELL 미체결로 BUY 주문을 전송하지 않았습니다: {unfilled_desc}. "
                                            "체결 확인 후 BUY 종목만 선택해 다시 전송해 주세요."
                                        )

                        # Step 3: Submit BUY orders only after SELL execution is confirmed
                        if proceed_buy:
                            for _, row in buy_rows.iterrows():
                                sym = str(row["종목코드"]).strip()
                                name = str(row["종목명"]).strip()
                                qty = int(row["주문수량"])
                                price = float(row["기준가격"])
                                try:
                                    res = services.pension_kis.place_order(
                                        symbol=sym,
                                        side="BUY",
                                        qty=qty,
                                        price=price,
                                        market="KR",
                                        price_type=order_type,
                                    )
                                    ok = bool(res.get("success"))
                                    ord_no = str(res.get("order_no", ""))
                                    msg = str(res.get("message", ""))
                                    results_msg.append(f"{'✅' if ok else '❌'} BUY {name}({sym}) {qty}주 — {ord_no or msg}")
                                    if ok:
                                        recorded_trades.append({
                                            "trade_date": utc_now_iso()[:10],
                                            "symbol": sym,
                                            "name": name,
                                            "side": "BUY",
                                            "qty": qty,
                                            "price": price,
                                            "amount": qty * price,
                                            "order_no": ord_no,
                                            "strategy_source": "HAA+LAA",
                                            "note": f"KIS {order_type} 주문 ({msg})",
                                        })
                                except Exception as exc:
                                    results_msg.append(f"❌ BUY {name}({sym}) {qty}주 — 오류: {type(exc).__name__}: {exc}")

                        if recorded_trades:
                            pension_sheet.append_trades(recorded_trades)
                            pension_sheet.append_rebalance({
                                "canary_score": f"{haa_res.canary_score:.6f}" if haa_res.canary_score is not None else "",
                                "haa_mode": haa_res.mode_label,
                                "laa_regime": laa_res.regime_label,
                                "unrate_value": laa_res.unrate_value if laa_res.unrate_value is not None else "",
                                "unrate_ma12": laa_res.unrate_ma12 if laa_res.unrate_ma12 is not None else "",
                                "haa_weights_json": haa_contrib,
                                "laa_weights_json": laa_contrib,
                                "combined_weights_json": combined,
                                "total_equity_krw": summary["total_account_value"],
                                "status": rebalance_status,
                                "note": f"{len(recorded_trades)}건 주문 전송{rebalance_note_suffix}",
                            })
                        for line in results_msg:
                            st.write(line)
                if col_snap.button("시그널 스냅샷만 저장", width="stretch"):
                    pension_sheet.append_rebalance({
                        "canary_score": f"{haa_res.canary_score:.6f}" if haa_res.canary_score is not None else "",
                        "haa_mode": haa_res.mode_label,
                        "laa_regime": laa_res.regime_label,
                        "unrate_value": laa_res.unrate_value if laa_res.unrate_value is not None else "",
                        "unrate_ma12": laa_res.unrate_ma12 if laa_res.unrate_ma12 is not None else "",
                        "haa_weights_json": haa_contrib,
                        "laa_weights_json": laa_contrib,
                        "combined_weights_json": combined,
                        "total_equity_krw": summary["total_account_value"],
                        "status": "SNAPSHOT",
                        "note": "수동 스냅샷",
                    })
                    st.success("리밸런싱 시그널 스냅샷을 저장했습니다.")
        else:
            # Even before running US signal calculations, show all current KIS/Sheet holdings
            st.subheader("현재 연금저축 보유 종목 (기존 보유 포함)")
            if not holdings:
                st.info("보유 종목이 없습니다. **KIS 잔고 동기화**를 눌러 계좌 잔고를 불러오세요.")
            else:
                h_rows = []
                for h in holdings:
                    sym = str(h.get("symbol", ""))
                    qty = int(float(h.get("qty", 0) or 0))
                    avg_p = float(h.get("avg_price", 0) or 0)
                    cur_p = float(h.get("current_price", 0) or avg_p)
                    h_rows.append({
                        "구분": "전략" if sym in kr_names else "기존보유",
                        "종목코드": sym,
                        "종목명": h.get("name") or kr_names.get(sym, sym),
                        "수량": qty,
                        "평단가": f"{avg_p:,.0f}",
                        "현재가": f"{cur_p:,.0f}",
                        "평가금액": f"{qty * cur_p:,.0f}",
                    })
                st.dataframe(pd.DataFrame(h_rows), hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # Tab 2: Strategy Details (HAA / LAA)
    # ------------------------------------------------------------------
    with tab_signals:
        bundle = st.session_state.get("pension_signal_bundle")
        if not bundle:
            st.info("먼저 **현황 · 리밸런싱** 탭에서 **시그널 계산 / 새로고침**을 실행해 주세요.")
        else:
            haa_res = bundle["haa"]
            laa_res = bundle["laa"]
            h_title, h_info = st.columns([5.2, 0.8])
            h_title.subheader(f"HAA 상세 — {haa_res.mode_label} (카나리아 `{haa_res.canary_ticker}`: {_fmt_pct(haa_res.canary_score, signed=True)})")
            with h_info:
                with st.popover("해석", icon=":material/info:", width="stretch"):
                    st.markdown(_HAA_INFO_MD)
            def _to_mom_df(details: list) -> pd.DataFrame:
                return pd.DataFrame([
                    {
                        "US 티커": d.us_ticker,
                        "국내 ETF": f"{d.kr_symbol} {d.kr_name}".strip(),
                        "1M": _fmt_pct(d.r1m, signed=True),
                        "3M": _fmt_pct(d.r3m, signed=True),
                        "6M": _fmt_pct(d.r6m, signed=True),
                        "12M": _fmt_pct(d.r12m, signed=True),
                        "점수": _fmt_pct(d.score, signed=True),
                        "선정": "✅" if d.selected else "",
                        "HAA 비중": f"{d.allocated_weight * 100:.1f}%",
                        "비고": d.note,
                    }
                    for d in details
                ])
            st.markdown("**공격 자산 (상위 4개 균등 배분, 모멘텀 ≤ 0은 방어 대체)**")
            st.dataframe(_to_mom_df(haa_res.offensive_details), hide_index=True, width="stretch")
            st.markdown("**방어 자산 (상위 1개 배분)**")
            st.dataframe(_to_mom_df(haa_res.defensive_details), hide_index=True, width="stretch")

            canary_s = bundle.get("canary_closes")
            if isinstance(canary_s, pd.Series) and not canary_s.empty:
                m_canary = to_monthly_closes(canary_s)
                c_left, c_right = st.columns(2)
                with c_left:
                    st.markdown(f"**카나리아 ({haa_res.canary_ticker}) 가격 추이 (월말 종가)**")
                    canary_price_df = m_canary.tail(24).to_frame(name=haa_res.canary_ticker)
                    st.plotly_chart(
                        _build_fitted_line_chart(canary_price_df, y_title="종가($)", x_tickformat="%Y-%m"),
                        width="stretch",
                    )
                    st.caption(f"최근 최대 24개월 `{haa_res.canary_ticker}` 월말 종가 흐름입니다.")
                with c_right:
                    if len(m_canary) >= 13:
                        score_points: Dict[pd.Timestamp, float] = {}
                        for idx in range(12, len(m_canary)):
                            sc, _ = calc_haa_momentum(m_canary.iloc[: idx + 1], method=haa_res.method)
                            if sc is not None:
                                score_points[m_canary.index[idx]] = sc * 100.0
                        if score_points:
                            score_df = pd.DataFrame({
                                "모멘텀 점수": pd.Series(score_points).tail(24),
                            })
                            score_df["기준선(0%)"] = 0.0
                            method_label = "1/3/6/12M 평균" if haa_res.method == "avg_13612" else "13612W 가중"
                            st.markdown(f"**카나리아 ({haa_res.canary_ticker}) 모멘텀 점수 추이 ({method_label})**")
                            st.plotly_chart(
                                _build_fitted_line_chart(
                                    score_df,
                                    y_title="점수",
                                    y_suffix="%",
                                    dashed_cols={"기준선(0%)"},
                                    x_tickformat="%Y-%m",
                                ),
                                width="stretch",
                            )
                            st.caption("점수가 `0%` 위면 **공격 모드(ON)**, `0%` 이하이면 **방어 모드(OFF)**입니다.")
                    else:
                        st.info("모멘텀 점수 추이를 그리려면 최소 13개월 데이터가 필요합니다.")
            else:
                st.info("`시그널 계산 / 새로고침`을 다시 실행하면 카나리아 추세 그래프가 표시됩니다.")

            st.divider()
            l_title, l_info = st.columns([5.2, 0.8])
            l_title.subheader(f"LAA 상세 — {laa_res.regime_label}")
            with l_info:
                with st.popover("해석", icon=":material/info:", width="stretch"):
                    st.markdown(_LAA_INFO_MD)
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "SPY 추세 필터",
                f"{laa_res.sp500_price:.2f}" if laa_res.sp500_price is not None else "-",
                delta=f"MA {laa_res.sp500_ma:.2f} ({'상회' if laa_res.sp500_above_ma else '하회'})" if laa_res.sp500_ma else None,
                help="SPY 현재가가 이동평균(200일 또는 10개월)을 하회하고 실업률까지 12MA를 상회하면 침체/방어(SHY)로 전환됩니다.",
            )
            c2.metric(
                "미국 실업률 (UNRATE)",
                f"{laa_res.unrate_value:.1f}%" if laa_res.unrate_value is not None else "-",
                delta=f"12MA {laa_res.unrate_ma12:.2f}% ({'하회' if laa_res.unrate_below_ma12 else '상회'})" if laa_res.unrate_ma12 else None,
                help="최신 미국 실업률과 12개월 이동평균 비교입니다. 조회 순서: 수동 입력 → BLS API → FRED CSV.",
            )
            c3.metric(
                "타이밍 자산 (25%)",
                laa_res.timing_ticker or "-",
                help="LAA 고정 75%(IWD/GLD/IEF 각 25%) 외 나머지 25%가 배정되는 자산입니다. 확장 시 QQQ, 침체 시 SHY.",
            )

            laa_rows_map = [
                r for r in asset_map
                if r.get("strategy") == "LAA"
                and str(r.get("enabled", "true")).strip().lower() in {"true", "1", "yes", "y", "on"}
            ]
            if laa_rows_map:
                role_order = {"FIXED": 0, "TIMING_ON": 1, "TIMING_OFF": 2}
                role_label_map = {
                    "FIXED": "고정 (75%)",
                    "TIMING_ON": "타이밍 (확장)",
                    "TIMING_OFF": "타이밍 (방어)",
                }
                laa_table = []
                for r in sorted(laa_rows_map, key=lambda x: (role_order.get(str(x.get("role", "")), 9), str(x.get("us_ticker", "")))):
                    role = str(r.get("role", "")).strip().upper()
                    us_t = str(r.get("us_ticker", "")).strip().upper()
                    kr_sym = str(r.get("kr_symbol", "")).strip()
                    kr_name = str(r.get("kr_name", "")).strip() or kr_sym
                    if role == "FIXED":
                        w = float(laa_res.weights_by_us_ticker.get(us_t, 0.0))
                        selected = w > 0
                        note = f"고정 배분 ({w * 100:.1f}%)" if selected else "고정 자산"
                    elif role == "TIMING_ON":
                        selected = bool(laa_res.is_risk_on)
                        w = float(laa_res.weights_by_us_ticker.get(us_t, 0.0)) if selected else 0.0
                        note = "확장/성장 국면 선정" if selected else "침체/방어 국면으로 미선정"
                    elif role == "TIMING_OFF":
                        selected = not bool(laa_res.is_risk_on)
                        w = float(laa_res.weights_by_us_ticker.get(us_t, 0.0)) if selected else 0.0
                        note = "침체/방어 국면 선정" if selected else "확장/성장 국면으로 미선정"
                    else:
                        selected = False
                        w = 0.0
                        note = f"미정의 역할 ({role or '-'})"
                    laa_table.append({
                        "역할": role_label_map.get(role, role),
                        "US 티커": us_t,
                        "국내 ETF": f"{kr_sym} {kr_name}".strip(),
                        "선정": "✅" if selected else "",
                        "LAA 비중": f"{w * 100:.1f}%",
                        "비고": note,
                    })
                st.markdown("**LAA 자산 구성 (고정 75% + 타이밍 25%)**")
                st.dataframe(pd.DataFrame(laa_table), hide_index=True, width="stretch")

            chart_left, chart_right = st.columns(2)
            with chart_left:
                spy_s = bundle.get("spy_closes")
                if isinstance(spy_s, pd.Series) and not spy_s.empty:
                    spy_s = spy_s.dropna().sort_index()
                    if laa_res.trend_method == "monthly_sma10":
                        m_spy = to_monthly_closes(spy_s)
                        if len(m_spy) >= 10:
                            st.markdown("**SPY 추세 필터 (월말 종가 vs 10개월 이동평균)**")
                            spy_df = m_spy.to_frame(name="SPY")
                            spy_df["10M MA"] = m_spy.rolling(10).mean()
                            st.plotly_chart(
                                _build_fitted_line_chart(
                                    spy_df.tail(24),
                                    y_title="종가($)",
                                    dashed_cols={"10M MA"},
                                    x_tickformat="%Y-%m",
                                ),
                                width="stretch",
                            )
                            st.caption("SPY가 10M MA 위면 상승/유지, 아래로 이탈 + UNRATE > 12MA 동시 충족 시 방어(SHY).")
                        else:
                            st.info("SPY 10개월 이동평균 그래프를 그리려면 최소 10개월 데이터가 필요합니다.")
                    else:
                        if len(spy_s) >= 200:
                            st.markdown("**SPY 추세 필터 (종가 vs 200일 이동평균)**")
                            spy_df = spy_s.to_frame(name="SPY")
                            spy_df["200D MA"] = spy_s.rolling(200).mean()
                            st.plotly_chart(
                                _build_fitted_line_chart(
                                    spy_df.tail(250),
                                    y_title="종가($)",
                                    dashed_cols={"200D MA"},
                                    x_tickformat="%Y-%m",
                                ),
                                width="stretch",
                            )
                            st.caption("SPY가 200D MA 위면 상승/유지, 아래로 이탈 + UNRATE > 12MA 동시 충족 시 방어(SHY).")
                        else:
                            st.info("SPY 200일 이동평균 그래프를 그리려면 최소 200거래일 데이터가 필요합니다.")
                else:
                    st.info("`시그널 계산 / 새로고침`을 다시 실행하면 SPY 추세 그래프가 표시됩니다.")

            with chart_right:
                unrate_s = bundle.get("unrate_series")
                if isinstance(unrate_s, pd.Series) and len(unrate_s) >= 12:
                    st.markdown("**미국 실업률 (최근 36개월 UNRATE vs 12개월 이동평균)**")
                    recent_u = unrate_s.tail(36).to_frame(name="UNRATE")
                    recent_u["12M MA"] = unrate_s.rolling(12).mean().tail(36)
                    st.plotly_chart(
                        _build_fitted_line_chart(
                            recent_u,
                            y_title="실업률",
                            y_suffix="%",
                            dashed_cols={"12M MA"},
                            x_tickformat="%Y-%m",
                        ),
                        width="stretch",
                    )
                    st.caption("UNRATE(%)가 12M MA 아래면 고용 양호(QQQ 유지), 위면 고용 악화 경고(SPY 하회 시 SHY).")

    # ------------------------------------------------------------------
    # Tab 3: History & Holdings Management
    # ------------------------------------------------------------------
    with tab_history:
        st.subheader("거래 이력 (`Trades` 시트)")
        trades = pension_sheet.load_trades()
        if trades:
            st.dataframe(pd.DataFrame(trades), hide_index=True, width="stretch")
        else:
            st.info("기록된 연금저축 거래 이력이 없습니다.")

        with st.expander("수동 거래 기록 추가"):
            with st.form("pension_manual_trade_form"):
                tc1, tc2, tc3, tc4 = st.columns(4)
                t_date = tc1.date_input("거래일")
                t_sym = tc2.text_input("종목코드", placeholder="예: 360750")
                t_side = tc3.selectbox("매매", ["BUY", "SELL"])
                t_qty = int(tc4.number_input("수량", min_value=1, value=1, step=1))
                tc5, tc6, tc7 = st.columns(3)
                t_name = tc5.text_input("종목명 (선택)")
                t_price = float(tc6.number_input("단가(원)", min_value=0.0, value=0.0, step=100.0))
                t_note = tc7.text_input("메모")
                if st.form_submit_button("거래 기록 저장"):
                    sym_clean = t_sym.strip()
                    if not sym_clean:
                        st.error("종목코드를 입력해 주세요.")
                    else:
                        pension_sheet.append_trades([{
                            "trade_date": t_date.isoformat(),
                            "symbol": sym_clean,
                            "name": t_name.strip() or kr_names.get(sym_clean, sym_clean),
                            "side": t_side,
                            "qty": t_qty,
                            "price": t_price,
                            "amount": t_qty * t_price,
                            "strategy_source": "MANUAL",
                            "note": t_note.strip(),
                        }])
                        st.success("거래 기록을 저장했습니다.")
                        st.rerun()

        st.divider()
        st.subheader("리밸런싱 스냅샷 이력 (`Rebalances` 시트)")
        rebalances = pension_sheet.load_rebalances()
        if rebalances:
            st.dataframe(pd.DataFrame(rebalances), hide_index=True, width="stretch")
        else:
            st.info("저장된 리밸런싱 스냅샷이 없습니다.")

    # ------------------------------------------------------------------
    # Tab 4: Settings & AssetMap Editor
    # ------------------------------------------------------------------
    with tab_settings:
        st.subheader("전략 파라미터 설정")
        with st.form("pension_settings_form"):
            sc1, sc2 = st.columns(2)
            haa_w = sc1.number_input("HAA 비중", min_value=0.0, max_value=1.0, value=float(settings.get("haa_weight", "0.5")), step=0.05)
            laa_w = sc2.number_input("LAA 비중", min_value=0.0, max_value=1.0, value=float(settings.get("laa_weight", "0.5")), step=0.05)

            sc3, sc4 = st.columns(2)
            mom_opts = ["avg_13612", "weighted_13612w"]
            mom_curr = settings.get("haa_momentum_method", "avg_13612")
            mom_method = sc3.selectbox(
                "HAA 모멘텀 산식",
                options=mom_opts,
                index=mom_opts.index(mom_curr) if mom_curr in mom_opts else 0,
                format_func=lambda x: "단순 평균 1/3/6/12M (원본 HAA)" if x == "avg_13612" else "13612W 가중 모멘텀",
            )
            trend_opts = ["sma200", "monthly_sma10"]
            trend_curr = settings.get("laa_trend_method", "sma200")
            trend_method = sc4.selectbox(
                "LAA S&P500 추세 기준",
                options=trend_opts,
                index=trend_opts.index(trend_curr) if trend_curr in trend_opts else 0,
                format_func=lambda x: "200일 이동평균" if x == "sma200" else "10개월 이동평균",
            )

            sc5, sc6 = st.columns(2)
            min_trade = sc5.number_input(
                "최소 리밸런싱 주문 금액(원)",
                min_value=0.0,
                value=float(settings.get("min_trade_krw", "100000")),
                step=10000.0,
            )
            include_existing = sc6.checkbox(
                "기존(미편입) 보유 평가액을 리밸런싱 기준 총액에 포함",
                value=str(settings.get("include_existing_in_equity", "false")).lower() == "true",
                help="체크 해제 시 (전략 대상 평가액 + 예수금)만 기준으로 목표 금액을 계산하여 기존 종목을 건드리지 않습니다.",
            )

            sc7, sc8 = st.columns(2)
            manual_u = sc7.text_input("UNRATE 수동 입력 (선택, FRED 실패 시)", value=settings.get("manual_unrate_value", ""))
            manual_u_ma = sc8.text_input("UNRATE 12MA 수동 입력 (선택)", value=settings.get("manual_unrate_ma12", ""))

            if st.form_submit_button("연금저축 설정 저장", type="primary"):
                pension_sheet.save_settings({
                    "haa_weight": str(haa_w),
                    "laa_weight": str(laa_w),
                    "haa_momentum_method": mom_method,
                    "laa_trend_method": trend_method,
                    "min_trade_krw": str(min_trade),
                    "include_existing_in_equity": str(include_existing).lower(),
                    "manual_unrate_value": manual_u.strip(),
                    "manual_unrate_ma12": manual_u_ma.strip(),
                })
                st.session_state.pop("pension_signal_bundle", None)
                st.success("연금저축 설정을 저장했습니다.")
                st.rerun()

        st.divider()
        st.subheader("국내 연금저축 ETF 매핑 (`AssetMap` 시트)")
        st.caption("미국 원본 시그널 티커와 실제 매매할 국내 상장 연금저축 ETF를 매핑합니다.")
        etf_names = _load_krx_etf_name_map()
        edited_map = st.data_editor(
            pd.DataFrame(asset_map),
            hide_index=True,
            width="stretch",
            key="pension_asset_map_editor",
        )
        mc1, mc2 = st.columns([1.2, 1.2])
        if mc1.button("ETF 매핑 저장", type="primary", width="stretch"):
            rows_to_save = edited_map.to_dict(orient="records")
            unknown_syms = []
            for r in rows_to_save:
                sym = str(r.get("kr_symbol", "")).strip()
                if sym and sym.isdigit() and len(sym) < 6:
                    sym = sym.zfill(6)
                    r["kr_symbol"] = sym
                if sym and etf_names and sym not in etf_names:
                    unknown_syms.append(sym)
                elif sym and sym in etf_names and not str(r.get("kr_name", "")).strip():
                    r["kr_name"] = etf_names[sym]
            pension_sheet.save_asset_map(rows_to_save)
            st.session_state.pop("pension_signal_bundle", None)
            if unknown_syms:
                st.warning(f"저장 완료 (단, KRX ETF 목록에서 확인되지 않은 코드: {', '.join(unknown_syms)})")
            else:
                st.success("ETF 매핑을 저장했습니다.")
            st.rerun()

        if mc2.button("기본 ETF 매핑으로 복원", width="stretch"):
            pension_sheet.save_asset_map(default_asset_map_rows())
            st.session_state.pop("pension_signal_bundle", None)
            st.success("기본 매핑으로 복원했습니다.")
            st.rerun()
