"""
Per-symbol screening report: shows every algorithm's verdict and the evaluated conditions
for each screened symbol, including symbols that produced no recommendation.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

import pandas as pd
import streamlit as st

_VERDICT_ICON = {"SIGNAL": "✅", "PENDING": "⏳", "NO_SIGNAL": "❌", "NO_DATA": "⚠️", "ERROR": "⚠️"}

# Progress notes that describe *what* was evaluated rather than *why* it failed
_CONTEXT_NOTE_MARKERS = ("진입 조건 평가", "패턴 검출:")


def _md(text: Any) -> str:
    """Escape `$` so US prices are not rendered as LaTeX by Streamlit markdown."""
    return str(text).replace("$", "\\$")


def short_reason(row: Dict[str, Any]) -> str:
    """One-line verdict for the summary table."""
    verdict = row.get("verdict", "NO_SIGNAL")
    if verdict == "SIGNAL":
        sig = row.get("signal") or {}
        return f"✅ 신호 ({sig.get('qty', 0)}주)"
    if verdict == "PENDING":
        return "⏳ 미체결 주문 대기"
    if verdict == "NO_DATA":
        return "⚠️ 데이터 없음"
    if verdict == "ERROR":
        return "⚠️ 평가 오류"
    failed = [c for c in row.get("conditions", []) if not c.get("passed")]
    if failed:
        more = f" 외 {len(failed) - 1}건" if len(failed) > 1 else ""
        return f"❌ {failed[0].get('name')}{more}"
    notes = [n for n in row.get("notes", []) if not any(m in n for m in _CONTEXT_NOTE_MARKERS)]
    if notes:
        return f"❌ {notes[-1]}"
    return "❌ 조건 미충족"


def _fmt_price(price: Any, market: str) -> str:
    if price is None:
        return "-"
    return f"{float(price):,.0f}원" if market.upper() == "KR" else f"${float(price):,.2f}"


def _symbol_has_signal(item: Dict[str, Any]) -> bool:
    return any(r.get("verdict") == "SIGNAL" for r in item.get("algos", []))


def render_screening_report(
    report: List[Dict[str, Any]],
    market: str,
    format_symbol: Callable[[str, str], str],
    key_prefix: str,
) -> None:
    if not report:
        return

    n_signal = sum(1 for item in report if _symbol_has_signal(item))
    st.subheader(f"📋 종목별 스크리닝 결과 ({len(report)}종목 · 신호 {n_signal}종목)")
    st.caption(
        "추천 여부와 관계없이 모든 대상 종목의 알고리즘별 판정과 미충족 사유를 보여줍니다. "
        "아래 종목을 펼치면 각 조건의 실제 값과 기준값을 확인할 수 있습니다."
    )

    view = st.radio(
        "표시 범위",
        ["전체", "신호 있음", "신호 없음"],
        horizontal=True,
        key=f"{key_prefix}_report_filter",
        label_visibility="collapsed",
    )
    if view == "신호 있음":
        items = [i for i in report if _symbol_has_signal(i)]
    elif view == "신호 없음":
        items = [i for i in report if not _symbol_has_signal(i)]
    else:
        items = list(report)
    if not items:
        st.caption("해당하는 종목이 없습니다.")
        return

    rows: List[Dict[str, Any]] = []
    for item in items:
        row: Dict[str, Any] = {
            "종목": format_symbol(item["symbol"], market),
            "기준일": (item.get("last_date") or "-") + (" (실시간)" if item.get("live") else ""),
            "현재가": _fmt_price(item.get("last_close"), market),
        }
        for algo_row in item.get("algos", []):
            row[algo_row.get("algo_name", algo_row.get("algo_id", ""))] = short_reason(algo_row)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    for item in items:
        display = format_symbol(item["symbol"], market)
        icons = "".join(_VERDICT_ICON.get(r.get("verdict", ""), "❌") for r in item.get("algos", []))
        label = f"{icons} {display} · {_fmt_price(item.get('last_close'), market)} · {item.get('bars', 0)}봉"
        with st.expander(_md(label), expanded=False):
            for algo_row in item.get("algos", []):
                phase = " · 실시간 시세 반영" if algo_row.get("phase") == "live" else ""
                st.markdown(f"**{_md(algo_row.get('algo_name', ''))}** — {_md(short_reason(algo_row))}{phase}")
                holding = algo_row.get("holding")
                if holding:
                    state = holding.get("algo_state") or {}
                    stage_txt = (
                        f" · 매수 {state.get('entry_stage')}/3단계 · 청산 {state.get('exit_stage', 0)}차"
                        if "entry_stage" in state
                        else ""
                    )
                    st.caption(f"보유 중: {holding.get('qty', 0)}주{stage_txt}")
                sig = algo_row.get("signal")
                if sig:
                    st.caption(_md(f"추천: {_fmt_price(sig.get('price'), market)} × {sig.get('qty')}주 — {sig.get('reason', '')}"))
                conds = algo_row.get("conditions", [])
                if conds:
                    lines = [
                        f"- {'✅' if c.get('passed') else '❌'} {c.get('name')}: "
                        f"`{c.get('value')}` {c.get('op')} `{c.get('threshold')}` — {c.get('desc', '')}"
                        for c in conds
                    ]
                    st.markdown(_md("\n".join(lines)))
                for note in algo_row.get("notes", []):
                    st.caption(_md(f"• {note}"))
