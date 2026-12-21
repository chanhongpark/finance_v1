"""Page 3: Trade History — Lots, Append-only Fills, Signals, and Audit Log (R3.1)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.auth import AppServices


def _sort_latest_first(rows: list[dict], time_col: str) -> list[dict]:
    """Sort records by `time_col` descending (latest first), breaking ties by reverse row order."""
    return [
        row
        for _, row in sorted(
            enumerate(rows),
            key=lambda item: (str(item[1].get(time_col, "") or ""), item[0]),
            reverse=True,
        )
    ]


@st.cache_data(ttl="2m", max_entries=32, show_spinner="운영 건(Lots) 불러오는 중...")
def _load_lots_df(_sheet, _data_provider, user_id: str, sheet_id: str) -> pd.DataFrame:
    del user_id, sheet_id
    lots = _sheet.load_lots()
    if not lots:
        return pd.DataFrame()
    lot_rows = []
    for l in lots:
        row = l.to_sheet_row()
        sym_name = _data_provider.get_symbol_name(l.symbol, l.market)
        ordered = {"lot_id": row["lot_id"], "symbol": row["symbol"], "종목명": sym_name}
        ordered.update({k: v for k, v in row.items() if k not in {"lot_id", "symbol"}})
        lot_rows.append(ordered)
    return pd.DataFrame(_sort_latest_first(lot_rows, "buy_date"))


@st.cache_data(ttl="2m", max_entries=32, show_spinner="체결 원장(Fills) 불러오는 중...")
def _load_fills_df(_sheet, user_id: str, sheet_id: str) -> pd.DataFrame:
    del user_id, sheet_id
    fills = _sheet.load_fills()
    if not fills:
        return pd.DataFrame()
    return pd.DataFrame(_sort_latest_first([f.to_sheet_row() for f in fills], "date"))


@st.cache_data(ttl="2m", max_entries=32, show_spinner="시그널 이력(Signals) 불러오는 중...")
def _load_signals_df(_sheet, _data_provider, user_id: str, sheet_id: str) -> pd.DataFrame:
    del user_id, sheet_id
    signals = _sheet.load_signals()
    if not signals:
        return pd.DataFrame()
    sig_df = pd.DataFrame(_sort_latest_first(signals, "ts"))
    if "symbol" in sig_df.columns:
        def _normalize_sig_symbol(row: pd.Series) -> str:
            sym = str(row.get("symbol", "")).strip()
            algo_id = str(row.get("algo_id", "")).lower()
            is_kr = not algo_id.startswith("us_") and sym.isdigit()
            return sym.zfill(6) if (is_kr and len(sym) < 6) else sym

        sig_df["symbol"] = sig_df.apply(_normalize_sig_symbol, axis=1)

        def _resolve_sig_name(row: pd.Series) -> str:
            sym = str(row.get("symbol", "")).strip()
            algo_id = str(row.get("algo_id", "")).lower()
            mkt = "US" if algo_id.startswith("us_") or (sym and not sym.isdigit()) else "KR"
            return _data_provider.get_symbol_name(sym, mkt)

        sig_df.insert(
            sig_df.columns.get_loc("symbol") + 1,
            "종목명",
            sig_df.apply(_resolve_sig_name, axis=1),
        )
    return sig_df


@st.cache_data(ttl="2m", max_entries=32, show_spinner="감사 로그(Audit) 불러오는 중...")
def _load_audits_df(_sheet, user_id: str, sheet_id: str) -> pd.DataFrame:
    del user_id, sheet_id
    audits = _sheet.load_audits()
    if not audits:
        return pd.DataFrame()
    return pd.DataFrame(_sort_latest_first(audits, "ts"))


@st.fragment
def _render_lots_tab(services: AppServices) -> None:
    st.info(
        "**운영 건 (Lots)** — 알고리즘이 관리하는 포지션 단위 원장입니다. "
        "한 번의 진입(분할매수 포함)부터 청산까지를 하나의 건(lot)으로 묶어 "
        "종목·담당 알고리즘·평단가·잔량·상태(OPEN/CLOSED)·알고리즘 진행 단계를 보여줍니다. "
        "같은 종목이라도 알고리즘이 다르면 별도의 건으로 관리됩니다.",
        icon=":material/inventory_2:",
    )
    if st.button("새로고침", key="refresh_hist_lots", icon=":material/refresh:"):
        _load_lots_df.clear(services.sheet, services.data_provider, services.ctx.user_id, services.ctx.sheet_id)
    df = _load_lots_df(services.sheet, services.data_provider, services.ctx.user_id, services.ctx.sheet_id)
    if not df.empty:
        st.dataframe(df, hide_index=True)
    else:
        st.info("기록된 운영 건이 없습니다.")


@st.fragment
def _render_fills_tab(services: AppServices) -> None:
    st.info(
        "**Fills (체결 원장)** — 증권사(KIS)에서 실제로 체결이 확인된 매수/매도 내역입니다. "
        "수정·삭제 없이 추가만 되는(append-only) 기록이며, 각 체결은 소속 운영 건(lot_id)과 주문번호로 연결됩니다. "
        "운영 건의 평단가·잔량·실현손익은 이 체결 내역으로부터 재계산됩니다.",
        icon=":material/receipt_long:",
    )
    if st.button("새로고침", key="refresh_hist_fills", icon=":material/refresh:"):
        _load_fills_df.clear(services.sheet, services.ctx.user_id, services.ctx.sheet_id)
    df = _load_fills_df(services.sheet, services.ctx.user_id, services.ctx.sheet_id)
    if not df.empty:
        st.dataframe(df, hide_index=True)
    else:
        st.info("기록된 체결(Fill)이 없습니다.")


@st.fragment
def _render_signals_tab(services: AppServices) -> None:
    st.info(
        "**Signals (시그널 근거)** — 알고리즘이 생성한 매수/매도 신호와 그 판단 근거(조건별 통과 여부·점수·사유)입니다. "
        "실제 주문 여부와 관계없이 기록되며, decision 컬럼으로 처리 결과를 확인할 수 있습니다 "
        "(EXECUTED: 체결, PROPOSED: 제안/승인대기, REJECTED_RISK: 리스크 한도로 거부, ORDER_FAILED: 주문 실패, UNFILLED: 미체결).",
        icon=":material/insights:",
    )
    if st.button("새로고침", key="refresh_hist_signals", icon=":material/refresh:"):
        _load_signals_df.clear(services.sheet, services.data_provider, services.ctx.user_id, services.ctx.sheet_id)
    df = _load_signals_df(services.sheet, services.data_provider, services.ctx.user_id, services.ctx.sheet_id)
    if not df.empty:
        st.dataframe(df, hide_index=True)
    else:
        st.info("기록된 시그널 이력이 없습니다.")


@st.fragment
def _render_audit_tab(services: AppServices) -> None:
    st.info(
        "**Audit (감사 로그)** — 주문 실행·리스크 거부·잔고 동기화·수동 등록/수정 등 "
        "원장에 영향을 준 모든 시스템/사용자 행위를 시간순으로 남긴 이력입니다. 문제 발생 시 추적용으로 사용합니다.",
        icon=":material/history:",
    )
    if st.button("새로고침", key="refresh_hist_audit", icon=":material/refresh:"):
        _load_audits_df.clear(services.sheet, services.ctx.user_id, services.ctx.sheet_id)
    df = _load_audits_df(services.sheet, services.ctx.user_id, services.ctx.sheet_id)
    if not df.empty:
        st.dataframe(df, hide_index=True)
    else:
        st.info("감사 로그가 없습니다.")


def render_history(services: AppServices) -> None:
    st.title("거래 기록 (원장)", icon=":material/receipt_long:")

    t_lots, t_fills, t_signals, t_audit = st.tabs(
        ["운영 건 (Lots)", "Fills (체결 원장)", "Signals (시그널 근거)", "Audit (감사 로그)"],
        on_change="rerun",
    )
    if t_lots.open:
        with t_lots:
            _render_lots_tab(services)
    if t_fills.open:
        with t_fills:
            _render_fills_tab(services)
    if t_signals.open:
        with t_signals:
            _render_signals_tab(services)
    if t_audit.open:
        with t_audit:
            _render_audit_tab(services)
