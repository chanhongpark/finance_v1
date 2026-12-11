"""
Per-symbol screening report: shows every algorithm's verdict and the evaluated conditions
for each screened symbol, including symbols that produced no recommendation.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import streamlit as st

DETAIL_COL = "상세"
DETAIL_LABEL = "🔍 상세 ▸"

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


def pass_ratio(row: Dict[str, Any]) -> Optional[float]:
    """Share of evaluated conditions that passed (None when nothing was evaluated)."""
    conds = row.get("conditions", []) or []
    if not conds:
        return None
    return sum(1 for c in conds if c.get("passed")) / len(conds)


def table_cell(row: Dict[str, Any]) -> str:
    """Summary-table verdict: like short_reason, plus 'passed/total' for evaluated-but-unmet conditions."""
    conds = row.get("conditions", []) or []
    if row.get("verdict", "NO_SIGNAL") == "NO_SIGNAL" and conds:
        failed = [c for c in conds if not c.get("passed")]
        if failed:
            more = f" 외 {len(failed) - 1}건" if len(failed) > 1 else ""
            return f"❌ {len(conds) - len(failed)}/{len(conds)} · {failed[0].get('name')}{more}"
    return short_reason(row)


def _symbol_sort_key(item: Dict[str, Any]) -> tuple:
    """Signals first, then symbols closest to triggering (highest pass ratio), then no-data last."""
    algos = item.get("algos", [])
    ratios = [r for r in (pass_ratio(a) for a in algos) if r is not None]
    has_data = int(item.get("bars", 0) or 0) > 0
    return (not _symbol_has_signal(item), not has_data, -(max(ratios) if ratios else -1.0))


_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _last_number(v: Any) -> Optional[float]:
    """Numeric value of a condition field ('55.0→54.0' -> 54.0, '70,000' -> 70000.0); None if not numeric."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    found = _NUM_RE.findall(str(v or ""))
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def condition_gap(cond: Dict[str, Any]) -> str:
    """For an unmet numeric inequality, the % change in value still needed to reach the threshold."""
    if cond.get("passed") or str(cond.get("op", "")).strip() not in ("<", "<=", ">", ">="):
        return ""
    val = _last_number(cond.get("value"))
    thr = _last_number(cond.get("threshold"))
    if val is None or thr is None or val == 0:
        return ""
    return f"{(thr - val) / abs(val) * 100:+.1f}%"


CONDITION_COLUMNS = ("판정", "조건", "실제값", "기준", "기준까지", "설명")
_GAP_HELP = "기준까지: 미충족 조건이 기준값에 도달하려면 실제값이 몇 % 변해야 하는지 (+ 상승 필요 / − 하락 필요)"


def _cell(text: Any) -> str:
    """Markdown-table-safe cell: escape '$' (LaTeX) and '|' (column separator), flatten newlines."""
    return _md(text).replace("|", "\\|").replace("\n", " ")


def conditions_markdown_table(conds: List[Dict[str, Any]]) -> str:
    header = "| " + " | ".join(CONDITION_COLUMNS) + " |"
    sep = "|:-:|---|---:|---|---:|---|"
    lines = [header, sep]
    for c in conds:
        cells = (
            "✅" if c.get("passed") else "❌",
            str(c.get("name", "")),
            f"`{c.get('value', '')}`",
            f"{c.get('op', '')} {c.get('threshold', '')}".strip(),
            condition_gap(c),
            str(c.get("desc", "")),
        )
        lines.append("| " + " | ".join(_cell(x) for x in cells) + " |")
    return "\n".join(lines)


@st.dialog("📋 종목 스크리닝 상세", width="large")
def _symbol_detail_dialog(item: Dict[str, Any], market: str, format_symbol: Callable[[str, str], str]) -> None:
    _render_symbol_detail(item, market, format_symbol)


def _render_symbol_detail(item: Dict[str, Any], market: str, format_symbol: Callable[[str, str], str]) -> None:
    display = format_symbol(item["symbol"], market)
    live = " (실시간)" if item.get("live") else ""
    with st.container():
        st.markdown(
            _md(
                f"**🔎 {display}** · {_fmt_price(item.get('last_close'), market)} · "
                f"기준일 {item.get('last_date') or '-'}{live} · {item.get('bars', 0)}봉"
            )
        )
        for algo_row in item.get("algos", []):
            name = algo_row.get("algo_name", algo_row.get("algo_id", ""))
            phase = " · 실시간 시세 반영" if algo_row.get("phase") == "live" else ""
            st.markdown(f"**{_md(name)}** — {_md(table_cell(algo_row))}{phase}")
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
            conds = algo_row.get("conditions", []) or []
            if conds:
                # Static Markdown table: far cheaper to mount in the browser than one data-grid per algorithm
                st.markdown(conditions_markdown_table(conds))
            notes = algo_row.get("notes", []) or []
            if notes:
                st.caption(_md(" · ".join(notes)))
        st.caption(_GAP_HELP)


@st.fragment
def render_screening_report(
    report: List[Dict[str, Any]],
    market: str,
    format_symbol: Callable[[str, str], str],
    key_prefix: str,
) -> None:
    """Runs as its own fragment: filter changes / table clicks rerun only this report, not the whole tab."""
    if not report:
        return

    n_signal = sum(1 for item in report if _symbol_has_signal(item))
    st.subheader(f"📋 종목별 스크리닝 결과 ({len(report)}종목 · 신호 {n_signal}종목)")
    st.caption(
        "추천 여부와 관계없이 모든 대상 종목의 알고리즘별 판정을 보여줍니다 (신호 → 조건 충족률 높은 순). "
        "표의 **🔍 상세 ▸** (또는 행의 아무 칸)를 누르거나 아래에서 종목을 고르면 "
        "조건별 실제값·기준값·기준까지 남은 차이가 팝업으로 열립니다."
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
    items = sorted(items, key=_symbol_sort_key)

    rows: List[Dict[str, Any]] = []
    for item in items:
        row: Dict[str, Any] = {
            DETAIL_COL: DETAIL_LABEL,
            "종목": format_symbol(item["symbol"], market),
            "기준일": (item.get("last_date") or "-") + (" (실시간)" if item.get("live") else ""),
            "현재가": _fmt_price(item.get("last_close"), market),
        }
        for algo_row in item.get("algos", []):
            row[algo_row.get("algo_name", algo_row.get("algo_id", ""))] = table_cell(algo_row)
        rows.append(row)

    symbols = [i["symbol"] for i in items]
    open_key = f"{key_prefix}_report_open"
    pick_key = f"{key_prefix}_report_pick"
    ver_key = f"{key_prefix}_report_table_ver"
    # The table key is versioned: bumping it after each click clears the cell selection so clicking the
    # same cell again re-opens the popup. (Clearing the selection in place via session_state was measured
    # in a real browser: re-clicking the same cell then reported the wrong row, so it is not used.)
    table_key = f"{key_prefix}_report_table_{int(st.session_state.get(ver_key, 0))}"

    def _on_table_select() -> None:
        state = st.session_state.get(table_key)
        cells = list(((state or {}).get("selection") or {}).get("cells") or [])
        row_idx = cells[0][0] if cells else None
        if row_idx is not None and 0 <= int(row_idx) < len(symbols):
            st.session_state[open_key] = symbols[int(row_idx)]
            st.session_state[ver_key] = int(st.session_state.get(ver_key, 0)) + 1

    def _on_pick() -> None:
        sym = st.session_state.get(pick_key)
        if sym is not None:
            st.session_state[open_key] = sym
            st.session_state[pick_key] = None  # reset so the same symbol can be picked again

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        on_select=_on_table_select,
        # Cell selection (Streamlit >= 1.49) avoids the row-selection checkbox column, which reads like a
        # form checkbox; clicking any cell (e.g. the "🔍 상세" button-like column) opens the popup.
        selection_mode="single-cell",
        key=table_key,
        column_config={
            DETAIL_COL: st.column_config.TextColumn(
                DETAIL_COL, width="small", help="행의 아무 칸이나 누르면 조건별 상세가 팝업으로 열립니다."
            ),
        },
    )
    st.selectbox(
        "종목 상세",
        options=symbols,
        index=None,
        format_func=lambda s: format_symbol(s, market),
        placeholder="상세를 볼 종목을 선택하세요 (표의 🔍 상세를 눌러도 팝업으로 열립니다)",
        key=pick_key,
        on_change=_on_pick,
        label_visibility="collapsed",
    )

    to_open = st.session_state.pop(open_key, None)
    item = next((i for i in items if i["symbol"] == to_open), None)
    if item is not None:
        _symbol_detail_dialog(item, market, format_symbol)
