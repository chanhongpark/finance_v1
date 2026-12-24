"""
Per-symbol screening report: shows every algorithm's verdict and the evaluated conditions
for each screened symbol, including symbols that produced no recommendation.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import logging
import math
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
import weakref

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.indicators import calculate_technical_indicators, normalize_ohlcv, resample_to_monthly
from core.watchlist import (
    is_watchlist_supported,
    is_watchlisted,
    load_watchlist_items,
    toggle_watchlist_item,
)

logger = logging.getLogger(__name__)

DETAIL_COL = "상세"
DETAIL_LABEL = "🔍 상세 ▸"
_DAILY_CHART_BARS = 120
# Cup & Handle level lines within this fraction of the candle range beyond the bars are drawn (and widen
# the price axis); levels farther away are shown as an off-scale corner label instead.
_CUP_LEVEL_SLACK = 0.10
_MONTHLY_CHART_BARS = 24
_DEFAULT_MONTHLY_SMA = 10
_POPUP_LIVE_QUOTE_TIMEOUT_SEC = 3.0

class _InflightPopupQuote:
    """Tracks one in-flight quote Future, its originating provider identity, and active waiter count."""

    __slots__ = ("future", "provider_ref", "_strong_provider", "waiters")

    def __init__(self, future: Future, provider: Any) -> None:
        self.future = future
        self._strong_provider: Any = None
        try:
            self.provider_ref: Optional[Callable[[], Any]] = weakref.ref(provider)
        except TypeError:
            self.provider_ref = None
            self._strong_provider = provider
        self.waiters = 0

    def matches_provider(self, provider: Any) -> bool:
        if self.provider_ref is not None:
            return self.provider_ref() is provider
        return self._strong_provider is provider

    def release_provider(self) -> None:
        self._strong_provider = None


# Bounded shared executor & per-(provider, market, symbol) in-flight quote map.
# In-flight futures fetch ONLY the raw quote dict (never a caller's DataFrame), so reusing
# a future always stitches onto the current caller's fresh cached bars.
_POPUP_QUOTE_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="popup-quote")
_POPUP_INFLIGHT_LOCK = threading.RLock()
_POPUP_INFLIGHT_FUTURES: Dict[Tuple[int, str, str], _InflightPopupQuote] = {}


def _clear_popup_inflight(key: Tuple[int, str, str], entry: _InflightPopupQuote) -> None:
    with _POPUP_INFLIGHT_LOCK:
        if _POPUP_INFLIGHT_FUTURES.get(key) is entry:
            _POPUP_INFLIGHT_FUTURES.pop(key, None)
        entry.release_provider()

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


def _extract_monthly_sma_period(item: Dict[str, Any]) -> int:
    """Infer the configured monthly SMA period from evaluated conditions, defaulting to 10."""
    for algo_row in item.get("algos", []):
        for cond in algo_row.get("conditions", []) or []:
            m = re.search(r"SMA\((\d+)\)", str(cond.get("name", "")))
            if m:
                try:
                    val = int(m.group(1))
                    if val >= 2:
                        return val
                except ValueError:
                    pass
    return _DEFAULT_MONTHLY_SMA


def _safe_positive_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if (math.isfinite(num) and num > 0) else None


def _load_symbol_ohlcv_on_demand(
    data_provider: Any,
    symbol: str,
    market: str,
    item: Dict[str, Any],
    *,
    now: Optional[Any] = None,
    quote_timeout_sec: float = _POPUP_LIVE_QUOTE_TIMEOUT_SEC,
) -> Tuple[pd.DataFrame, str]:
    """
    Load OHLCV for a single symbol ONLY when the user opens the detail popup.
    Reads the local disk cache first (0 network calls for history); when `resolve_live_stitch_plan`
    indicates an active regular session or un-cached post-close bar, fetches a single KIS quote via
    `get_live_quote` with a hard UI timeout and stitches it onto this caller's fresh bars.
    When an in-flight quote future for the same provider/symbol is reused, it inherits the initiating
    caller's `max_wait_seconds`.
    Returns `(ohlcv_df, stitch_mode)` where `stitch_mode` is `"intraday"`, `"post_close"`, or `""`.
    """
    df: Optional[pd.DataFrame] = None
    cache = getattr(data_provider, "cache", None)
    if cache is not None and hasattr(cache, "load_ohlcv"):
        try:
            df = cache.load_ohlcv(market, symbol)
        except Exception as exc:
            logger.warning("Detail popup cache load failed for %s (%s): %s", symbol, market, exc)
            df = None
    if (df is None or df.empty) and hasattr(data_provider, "get_daily_ohlcv"):
        try:
            df = data_provider.get_daily_ohlcv(symbol, market=market, lookback_days=750, include_live_quote=False)
        except Exception as exc:
            logger.warning("Detail popup OHLCV fetch failed for %s (%s): %s", symbol, market, exc)
            df = None
    if df is None or df.empty:
        return pd.DataFrame(), ""

    norm = normalize_ohlcv(df)
    stitch_mode = ""
    plan_mode = ""
    require_vol = False
    rejected_zero_vol = False
    plan_fn = getattr(data_provider, "resolve_live_stitch_plan", None)
    quote_fn = getattr(data_provider, "get_live_quote", None)
    stitch_fn = getattr(data_provider, "stitch_live_quote", None)
    if getattr(data_provider, "kis_client", None) is not None:
        if callable(plan_fn) and callable(quote_fn) and callable(stitch_fn):
            stitch_day: Optional[str] = None
            try:
                stitch_day, require_vol, plan_mode = plan_fn(norm, market=market, now=now)
            except Exception as exc:
                logger.warning("Detail popup stitch plan failed for %s (%s): %s", symbol, market, exc)
                stitch_day = None

            if stitch_day is not None:
                key = (id(data_provider), market.upper(), str(symbol).strip().upper())
                entry: Optional[_InflightPopupQuote] = None
                newly_created: Optional[_InflightPopupQuote] = None
                try:
                    with _POPUP_INFLIGHT_LOCK:
                        existing = _POPUP_INFLIGHT_FUTURES.get(key)
                        if (
                            existing is not None
                            and not existing.future.done()
                            and existing.matches_provider(data_provider)
                        ):
                            entry = existing
                        else:
                            submitted = _POPUP_QUOTE_EXECUTOR.submit(
                                quote_fn,
                                symbol,
                                market=market,
                                max_wait_seconds=min(1.5, max(0.0, float(quote_timeout_sec) * 0.5)),
                            )
                            newly_created = _InflightPopupQuote(submitted, data_provider)
                            _POPUP_INFLIGHT_FUTURES[key] = newly_created
                            entry = newly_created
                        entry.waiters += 1
                    # Register done callback OUTSIDE the lock so immediate synchronous execution
                    # on an already-completed future can never re-enter the lock.
                    if newly_created is not None:
                        newly_created.future.add_done_callback(
                            lambda _f, k=key, e=newly_created: _clear_popup_inflight(k, e)
                        )

                    quote = entry.future.result(timeout=max(0.05, float(quote_timeout_sec)))
                    if quote and float(quote.get("price", 0.0) or 0.0) > 0:
                        vol_rule_fn = getattr(data_provider, "quote_passes_volume_rule", None)
                        vol_ok = (
                            vol_rule_fn(quote, require_vol, plan_mode)
                            if callable(vol_rule_fn)
                            else (not require_vol or float(quote.get("volume", 0.0) or 0.0) > 0)
                        )
                        if not vol_ok:
                            rejected_zero_vol = True
                        else:
                            norm = stitch_fn(norm, quote, today_str=stitch_day)
                            stitch_mode = plan_mode
                except FuturesTimeoutError:
                    if entry is not None:
                        with _POPUP_INFLIGHT_LOCK:
                            entry.waiters = max(0, entry.waiters - 1)
                            # Atomic check-and-cancel inside RLock: whoever drops waiters to 0 cancels queued work.
                            if entry.waiters == 0:
                                entry.future.cancel()
                            entry = None  # already decremented
                    logger.warning(
                        "Detail popup live quote timed out after %.1fs for %s (%s); showing cached bars",
                        quote_timeout_sec,
                        symbol,
                        market,
                    )
                except Exception as exc:
                    logger.warning("Detail popup live quote stitch failed for %s (%s): %s", symbol, market, exc)
                finally:
                    if entry is not None:
                        with _POPUP_INFLIGHT_LOCK:
                            entry.waiters = max(0, entry.waiters - 1)
        else:
            logger.debug("Data provider %s does not expose resolve_live_stitch_plan/get_live_quote", type(data_provider).__name__)

    # The fallback snapshot carries no volume, so apply the same strict rule as `quote_passes_volume_rule`
    # without `allow_missing_volume`: skip it whenever the live plan requires volume (post-close gap fill,
    # or >= 5 minutes into the regular session) so a halted stock never gets a flat synthetic candle.
    if not stitch_mode and not rejected_zero_vol and plan_mode != "post_close" and not require_vol:
        last_close = _safe_positive_float(item.get("last_close"))
        last_date = str(item.get("last_date") or "").strip()[:10]
        cache_last_date = str(norm["date"].iloc[-1])[:10] if (not norm.empty and "date" in norm.columns) else ""
        # Strict `>`: never overwrite an already-cached official bar of the same date with an earlier screening snapshot.
        if item.get("live") and last_close is not None and last_date and (not cache_last_date or last_date > cache_last_date):
            if callable(stitch_fn):
                try:
                    norm = stitch_fn(norm, {"price": last_close}, today_str=last_date)
                except Exception as exc:
                    logger.warning("Detail popup fallback stitch failed for %s (%s): %s", symbol, market, exc)
    return norm, stitch_mode


def _extract_cup_pattern(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return detected Cup & Handle pattern payload from an item's algorithm diagnostics, if any."""
    for algo_row in item.get("algos", []):
        pat = algo_row.get("cup_pattern")
        if isinstance(pat, dict) and pat.get("p1_date") and pat.get("p2_date"):
            return pat
    return None


def _extract_smc_pattern(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return detected SMC setup payload from an item's algorithm diagnostics, if any."""
    for algo_row in item.get("algos", []):
        pat = algo_row.get("smc_pattern")
        if isinstance(pat, dict) and pat.get("sweep_date") and pat.get("choch_date"):
            return pat
    return None


def _add_smc_chart_overlay(
    fig: go.Figure,
    data: pd.DataFrame,
    smc_pattern: Dict[str, Any],
    market: str,
    *,
    draw_price_lines: bool = True,
) -> None:
    """Draw SMC Liquidity Sweep, CHoCH, Order Block (OB), FVG boxes, and Entry/SL/TP levels."""
    if data is None or data.empty or not isinstance(smc_pattern, dict):
        return
    first_bar_dt = data["date"].iloc[0]
    last_bar_dt = data["date"].iloc[-1]

    def _in_range(dt: Any) -> bool:
        return pd.notna(dt) and first_bar_dt <= dt <= last_bar_dt

    def _finite_pos(val: Any) -> bool:
        return isinstance(val, (int, float)) and float(val) > 0 and math.isfinite(float(val))

    support_dt = pd.to_datetime(smc_pattern.get("support_date"), errors="coerce")
    sweep_dt = pd.to_datetime(smc_pattern.get("sweep_date"), errors="coerce")
    lh_dt = pd.to_datetime(smc_pattern.get("lh_date"), errors="coerce")
    choch_dt = pd.to_datetime(smc_pattern.get("choch_date"), errors="coerce")
    ob_dt = pd.to_datetime(smc_pattern.get("ob_date"), errors="coerce")
    fvg_start_dt = pd.to_datetime(smc_pattern.get("fvg_start_date"), errors="coerce")

    support_low = smc_pattern.get("support_low")
    sweep_low = smc_pattern.get("sweep_low")
    choch_level = smc_pattern.get("choch_level")
    ob_low = smc_pattern.get("ob_low")
    ob_high = smc_pattern.get("ob_high")
    fvg_low = smc_pattern.get("fvg_low")
    fvg_high = smc_pattern.get("fvg_high")

    # 1) Support line & Liquidity Sweep point
    if _in_range(sweep_dt) and _finite_pos(support_low):
        x0 = max(support_dt, first_bar_dt) if pd.notna(support_dt) else first_bar_dt
        if sweep_dt >= x0:
            fig.add_trace(
                go.Scatter(
                    x=[x0, sweep_dt],
                    y=[float(support_low), float(support_low)],
                    mode="lines",
                    name="직전 저점(지지)",
                    line=dict(color="#64748b", width=1.2, dash="dot"),
                ),
                row=1, col=1,
            )
    if _in_range(sweep_dt) and _finite_pos(sweep_low):
        fig.add_trace(
            go.Scatter(
                x=[sweep_dt],
                y=[float(sweep_low)],
                text=[f"스윕 {_fmt_chart_price(float(sweep_low), market)}"],
                textposition="bottom center",
                mode="markers+text",
                name="유동성 스윕",
                marker=dict(size=9, color="#dc2626", symbol="triangle-up"),
            ),
            row=1, col=1,
        )

    # 2) CHoCH breakout dashed line
    if _in_range(choch_dt) and _finite_pos(choch_level):
        x0 = max(lh_dt, first_bar_dt) if pd.notna(lh_dt) else first_bar_dt
        if choch_dt >= x0:
            fig.add_trace(
                go.Scatter(
                    x=[x0, choch_dt],
                    y=[float(choch_level), float(choch_level)],
                    text=["", f"CHoCH {_fmt_chart_price(float(choch_level), market)}"],
                    textposition="top left",
                    mode="lines+text",
                    name="CHoCH 돌파",
                    line=dict(color="#7c3aed", width=1.8, dash="dash"),
                ),
                row=1, col=1,
            )

    # 3) Order Block (OB) translucent box
    if pd.notna(ob_dt) and _finite_pos(ob_low) and _finite_pos(ob_high) and float(ob_high) > float(ob_low):
        x0 = max(ob_dt, first_bar_dt)
        if last_bar_dt >= x0:
            fig.add_shape(
                type="rect",
                x0=x0, x1=last_bar_dt,
                y0=float(ob_low), y1=float(ob_high),
                fillcolor="rgba(59, 130, 246, 0.16)",
                line=dict(color="rgba(37, 99, 235, 0.55)", width=1),
                row=1, col=1,
            )
            fig.add_annotation(
                x=x0, y=float(ob_high),
                text="OB", showarrow=False,
                xanchor="left", yanchor="bottom",
                font=dict(color="#2563eb", size=10),
                row=1, col=1,
            )

    # 4) Fair Value Gap (FVG) translucent yellow box
    if pd.notna(fvg_start_dt) and _finite_pos(fvg_low) and _finite_pos(fvg_high) and float(fvg_high) > float(fvg_low):
        x0 = max(fvg_start_dt, first_bar_dt)
        if last_bar_dt >= x0:
            fig.add_shape(
                type="rect",
                x0=x0, x1=last_bar_dt,
                y0=float(fvg_low), y1=float(fvg_high),
                fillcolor="rgba(250, 204, 21, 0.22)",
                line=dict(color="rgba(202, 138, 4, 0.65)", width=1, dash="dot"),
                row=1, col=1,
            )
            fig.add_annotation(
                x=x0, y=float(fvg_high),
                text="FVG", showarrow=False,
                xanchor="left", yanchor="bottom",
                font=dict(color="#b45309", size=10),
                row=1, col=1,
            )

    # 5) Entry / SL / TP lines (for screening report chart; order dialog renders its own)
    if draw_price_lines:
        for key, label, color, dash in (
            ("entry_price", "진입가", "#0ea5e9", "dashdot"),
            ("target_price", "목표가(TP·BOS예상)", "#1a9e5c", "dash"),
            ("stop_loss_price", "손절가(SL)", "#d6334c", "dash"),
        ):
            y = smc_pattern.get(key)
            if _finite_pos(y):
                fig.add_hline(
                    y=float(y),
                    line=dict(color=color, width=1.2, dash=dash),
                    annotation_text=f"{label} {_fmt_chart_price(float(y), market)}",
                    annotation_position="top left",
                    annotation_font_color=color,
                    row=1, col=1,
                )

    # 6) Weekly (HTF) BOS status badge in top-right corner
    htf_bos = smc_pattern.get("htf_bos")
    if isinstance(htf_bos, dict):
        htf_state = str(htf_bos.get("state") or "")
        htf_recent = bool(htf_bos.get("is_recent"))
        htf_bars_ago = htf_bos.get("bars_ago")
        htf_date = htf_bos.get("bos_date") or ""
        if htf_state == "bearish" and htf_recent:
            badge_text = f"⚠️ 주봉 하락 BOS ({htf_date}, {htf_bars_ago}주 전)"
            badge_bg, badge_fg, badge_border = "rgba(220, 38, 38, 0.12)", "#b91c1c", "rgba(220, 38, 38, 0.45)"
        elif htf_state == "bullish" and htf_recent:
            badge_text = f"🟢 주봉 상승 BOS ({htf_date}, {htf_bars_ago}주 전)"
            badge_bg, badge_fg, badge_border = "rgba(22, 163, 74, 0.12)", "#15803d", "rgba(22, 163, 74, 0.45)"
        elif htf_state in ("bearish", "bullish"):
            dir_ko = "하락" if htf_state == "bearish" else "상승"
            badge_text = f"주봉 {dir_ko} BOS (비최근, {htf_bars_ago}주 전)"
            badge_bg, badge_fg, badge_border = "rgba(100, 116, 139, 0.10)", "#475569", "rgba(100, 116, 139, 0.35)"
        else:
            badge_text = ""
        if badge_text:
            fig.add_annotation(
                xref="x domain", yref="y domain",
                x=0.99, y=0.98,
                xanchor="right", yanchor="top",
                text=badge_text,
                showarrow=False,
                font=dict(color=badge_fg, size=10),
                bgcolor=badge_bg,
                bordercolor=badge_border,
                borderwidth=1,
                borderpad=4,
                row=1, col=1,
            )


def _fmt_chart_price(price: float, market: str) -> str:
    return f"{price:,.2f}" if market.upper() == "US" else f"{price:,.0f}"


def build_screening_daily_chart(
    df: pd.DataFrame,
    market: str,
    cup_pattern: Optional[Dict[str, Any]] = None,
    smc_pattern: Optional[Dict[str, Any]] = None,
) -> Optional[go.Figure]:
    """Build a 4-panel daily chart (Candles+MA+Ichimoku+Cup&Handle, Volume, RSI14, MACD) for screening evidence."""
    ind = calculate_technical_indicators(df, min_bars=5)
    if ind is None or ind.empty:
        return None

    data = ind.copy()
    data["date"] = pd.to_datetime(data["date"].astype(str).str[:10], errors="coerce")
    data = data.dropna(subset=["date"]).sort_values("date")
    if data.empty:
        return None

    tail_df = data.tail(_DAILY_CHART_BARS)
    if isinstance(cup_pattern, dict) and cup_pattern.get("p1_date"):
        p1_dt = pd.to_datetime(cup_pattern["p1_date"], errors="coerce")
        if pd.notna(p1_dt) and p1_dt < tail_df["date"].iloc[0]:
            sliced = data[data["date"] >= p1_dt - pd.Timedelta(days=14)]
            data = sliced if not sliced.empty else tail_df
        else:
            data = tail_df
    else:
        data = tail_df

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.46, 0.14, 0.20, 0.20],
        vertical_spacing=0.03,
    )

    # Row 1: Ichimoku Cloud + Tenkan/Kijun + Candlesticks + MA20/MA60
    fig.add_trace(
        go.Scatter(
            x=data["date"], y=data["cloud_top"], name="구름상단",
            line=dict(color="rgba(59, 130, 246, 0.55)", width=1.0, dash="dot"),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["date"], y=data["cloud_bottom"], name="구름하단",
            line=dict(color="rgba(239, 68, 68, 0.55)", width=1.0, dash="dot"),
            fill="tonexty", fillcolor="rgba(148, 163, 184, 0.20)",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Candlestick(
            x=data["date"], open=data["open"], high=data["high"], low=data["low"], close=data["close"],
            name="일봉",
            increasing_line_color="#d6334c", increasing_fillcolor="#d6334c",
            decreasing_line_color="#2f6fdb", decreasing_fillcolor="#2f6fdb",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=data["date"], y=data["ma20"], name="MA20", line=dict(color="#e8a33d", width=1.4)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=data["date"], y=data["ma60"], name="MA60", line=dict(color="#8a63d2", width=1.4)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["date"], y=data["tenkan_sen"], name="전환선",
            line=dict(color="#14b8a6", width=1.1, dash="dash"),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["date"], y=data["kijun_sen"], name="기준선",
            line=dict(color="#f97316", width=1.1, dash="dot"),
        ),
        row=1, col=1,
    )

    # Cup & Handle pattern overlay (cup zone, handle zone, key points, pivot/target/stop lines)
    if isinstance(cup_pattern, dict) and cup_pattern.get("p1_date") and cup_pattern.get("p2_date"):
        # Pattern dates come from the screening run's history; the chart's cache may be shorter or rebuilt.
        # Clip every date-based shape/point to the loaded bars so nothing is drawn in candle-less space.
        first_bar_dt = data["date"].iloc[0]
        last_bar_dt = data["date"].iloc[-1]

        def _in_range(dt: Any) -> bool:
            return pd.notna(dt) and first_bar_dt <= dt <= last_bar_dt

        p1_dt = pd.to_datetime(cup_pattern["p1_date"], errors="coerce")
        p2_dt = pd.to_datetime(cup_pattern["p2_date"], errors="coerce")
        cup_low_dt = pd.to_datetime(cup_pattern.get("cup_low_date"), errors="coerce")
        handle_low_dt = pd.to_datetime(cup_pattern.get("handle_low_date"), errors="coerce")
        # handle_end_date marks the handle's last bar; older payloads only carry breakout_date.
        handle_end_dt = pd.to_datetime(
            cup_pattern.get("handle_end_date") or cup_pattern.get("breakout_date"), errors="coerce"
        )
        if pd.notna(handle_end_dt) and handle_end_dt > last_bar_dt:
            handle_end_dt = last_bar_dt

        if pd.notna(p1_dt) and _in_range(p2_dt) and p2_dt > max(p1_dt, first_bar_dt):
            cup_depth_lbl = (
                f"컵 (-{cup_pattern.get('cup_depth_pct')}%)"
                if cup_pattern.get("cup_depth_pct") is not None
                else "컵(Cup)"
            )
            fig.add_vrect(
                x0=max(p1_dt, first_bar_dt),
                x1=p2_dt,
                fillcolor="rgba(59, 130, 246, 0.10)",
                line_width=0,
                annotation_text=cup_depth_lbl,
                annotation_position="top left",
                annotation_font_color="#2563eb",
                row=1,
                col=1,
            )
        if _in_range(p2_dt) and pd.notna(handle_end_dt) and handle_end_dt > p2_dt:
            handle_lbl = (
                f"핸들 (-{cup_pattern.get('handle_depth_pct')}%)"
                if cup_pattern.get("handle_depth_pct") is not None
                else "핸들"
            )
            fig.add_vrect(
                x0=p2_dt,
                x1=handle_end_dt,
                fillcolor="rgba(245, 158, 11, 0.14)",
                line_width=0,
                annotation_text=handle_lbl,
                annotation_position="top left",
                annotation_font_color="#d97706",
                row=1,
                col=1,
            )

        contour_pts = [
            (p1_dt, cup_pattern.get("p1_price"), "좌측고점"),
            (cup_low_dt, cup_pattern.get("cup_low_price"), "컵바닥"),
            (p2_dt, cup_pattern.get("p2_price"), "우측고점"),
            (handle_low_dt, cup_pattern.get("handle_low_price"), "핸들저점"),
        ]
        valid_pts = [(dt, float(pr), lbl) for dt, pr, lbl in contour_pts if _in_range(dt) and pr is not None]
        if len(valid_pts) >= 3:
            fig.add_trace(
                go.Scatter(
                    x=[pt[0] for pt in valid_pts],
                    y=[pt[1] for pt in valid_pts],
                    text=[f"{pt[2]} {_fmt_chart_price(pt[1], market)}" for pt in valid_pts],
                    textposition="top center",
                    mode="lines+markers+text",
                    name="컵앤핸들 패턴",
                    line=dict(color="#0ea5e9", width=2.0, dash="dash"),
                    marker=dict(size=7, color="#0ea5e9"),
                ),
                row=1,
                col=1,
            )

        # Keep the price panel scaled to the candles: a level far outside the visible bars (typically the
        # target, which sits a full cup depth above the pivot) would otherwise stretch the y-axis and squash
        # the price action. Off-scale levels are listed as a corner label instead of a line.
        bar_lo = float(data["low"].min())
        bar_hi = float(data["high"].max())
        span = max(bar_hi - bar_lo, bar_hi * 0.01)
        view_lo = bar_lo - span * _CUP_LEVEL_SLACK
        view_hi = bar_hi + span * _CUP_LEVEL_SLACK
        drawn_levels: List[float] = []
        off_scale: Dict[str, List[str]] = {"above": [], "below": []}

        def _cup_hline(y: Any, label: str, color: str, dash: str) -> None:
            if not (isinstance(y, (int, float)) and y > 0 and math.isfinite(float(y))):
                return
            text = f"{label} {_fmt_chart_price(float(y), market)}"
            if float(y) > view_hi:
                off_scale["above"].append(f"<span style='color:{color}'>{text} ↑ (차트 범위 밖)</span>")
                return
            if float(y) < view_lo:
                off_scale["below"].append(f"<span style='color:{color}'>{text} ↓ (차트 범위 밖)</span>")
                return
            drawn_levels.append(float(y))
            fig.add_hline(
                y=float(y),
                line=dict(color=color, width=1.3, dash=dash),
                annotation_text=text,
                annotation_position="top left",
                annotation_font_color=color,
                row=1,
                col=1,
            )

        _cup_hline(cup_pattern.get("pivot_price"), "피봇선", "#0ea5e9", "dashdot")
        _cup_hline(cup_pattern.get("target_price"), "목표가", "#1a9e5c", "dash")
        _cup_hline(cup_pattern.get("stop_loss_price"), "손절가", "#d6334c", "dash")

        for side, y_pos, y_anchor in (("above", 0.99, "top"), ("below", 0.01, "bottom")):
            if off_scale[side]:
                fig.add_annotation(
                    xref="x domain", yref="y domain", x=0.99, y=y_pos,
                    xanchor="right", yanchor=y_anchor, showarrow=False, align="right",
                    text="<br>".join(off_scale[side]),
                    bgcolor="rgba(128, 128, 128, 0.15)",
                )

        y_lo = min([bar_lo] + drawn_levels)
        y_hi = max([bar_hi] + drawn_levels)
        y_pad = max(y_hi - y_lo, y_hi * 0.01) * 0.05
        fig.update_yaxes(range=[y_lo - y_pad, y_hi + y_pad], row=1, col=1)

    if isinstance(smc_pattern, dict) and smc_pattern.get("sweep_date") and smc_pattern.get("choch_date"):
        _add_smc_chart_overlay(fig, data, smc_pattern, market, draw_price_lines=True)

    # Row 2: Volume + 20-day avg volume
    vol_colors = ["#d6334c" if c >= o else "#2f6fdb" for o, c in zip(data["open"], data["close"])]
    fig.add_trace(
        go.Bar(x=data["date"], y=data["volume"], name="거래량", marker_color=vol_colors, opacity=0.6, showlegend=False),
        row=2, col=1,
    )
    if "vol_ma20" in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data["date"], y=data["vol_ma20"], name="거래량MA20",
                line=dict(color="#6b7280", width=1.1, dash="dot"), showlegend=False,
            ),
            row=2, col=1,
        )
    fig.update_yaxes(title_text="거래량", row=2, col=1)

    # Row 3: RSI(14)
    fig.add_trace(
        go.Scatter(x=data["date"], y=data["rsi14"], name="RSI(14)", line=dict(color="#0ea5e9", width=1.6)),
        row=3, col=1,
    )
    fig.add_hline(y=70.0, line=dict(color="#ef4444", width=1.0, dash="dot"), row=3, col=1)
    fig.add_hline(y=30.0, line=dict(color="#22c55e", width=1.0, dash="dot"), row=3, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)

    # Row 4: MACD
    hist_colors = ["#d6334c" if v >= 0 else "#2f6fdb" for v in data["macd_hist"]]
    fig.add_trace(
        go.Bar(x=data["date"], y=data["macd_hist"], name="MACD Hist", marker_color=hist_colors, opacity=0.65),
        row=4, col=1,
    )
    fig.add_trace(
        go.Scatter(x=data["date"], y=data["macd_line"], name="MACD", line=dict(color="#e8a33d", width=1.4)),
        row=4, col=1,
    )
    fig.add_trace(
        go.Scatter(x=data["date"], y=data["macd_signal"], name="Signal", line=dict(color="#8a63d2", width=1.3)),
        row=4, col=1,
    )
    fig.add_hline(y=0.0, line=dict(color="#9ca3af", width=1.0, dash="dot"), row=4, col=1)
    fig.update_yaxes(title_text="MACD", row=4, col=1)

    fig.update_layout(
        height=600,
        margin=dict(l=8, r=8, t=28, b=8),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def build_screening_monthly_chart(df: pd.DataFrame, sma_period: int = _DEFAULT_MONTHLY_SMA) -> Optional[go.Figure]:
    """Build a 2-panel monthly candlestick + SMA chart for Monthly Trend (GTAA) evidence."""
    monthly = resample_to_monthly(df)
    if monthly is None or monthly.empty:
        return None
    monthly = monthly.copy()
    monthly["date"] = pd.to_datetime(monthly["date"].astype(str).str[:10], errors="coerce")
    monthly = monthly.dropna(subset=["date"]).sort_values("date")
    # Anchor month-end bars (e.g. 2026-12-31) to month-start (2026-12-01) so Plotly
    # doesn't place the next month's tick label (e.g. Jan 2027) right under the current month bar.
    monthly["date"] = monthly["date"].dt.to_period("M").dt.to_timestamp()
    monthly["monthly_sma"] = monthly["close"].rolling(window=sma_period).mean()
    data = monthly.tail(_MONTHLY_CHART_BARS)
    if data.empty:
        return None

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.03)
    fig.add_trace(
        go.Candlestick(
            x=data["date"], open=data["open"], high=data["high"], low=data["low"], close=data["close"],
            name="월봉",
            increasing_line_color="#d6334c", increasing_fillcolor="#d6334c",
            decreasing_line_color="#2f6fdb", decreasing_fillcolor="#2f6fdb",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["date"], y=data["monthly_sma"], name=f"월봉 SMA({sma_period})",
            line=dict(color="#e8a33d", width=2.0),
        ),
        row=1, col=1,
    )
    vol_colors = ["#d6334c" if c >= o else "#2f6fdb" for o, c in zip(data["open"], data["close"])]
    fig.add_trace(
        go.Bar(x=data["date"], y=data["volume"], name="월간 거래량", marker_color=vol_colors, opacity=0.6, showlegend=False),
        row=2, col=1,
    )
    fig.update_yaxes(title_text="거래량", row=2, col=1)
    fig.update_xaxes(tickformat="%b %Y", hoverformat="%Y-%m")
    fig.update_layout(
        height=420,
        margin=dict(l=8, r=8, t=28, b=8),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def _render_symbol_charts(item: Dict[str, Any], market: str, data_provider: Any) -> None:
    """Render on-demand indicator summary + daily/monthly Plotly charts for a single symbol."""
    if data_provider is None:
        return
    df, stitch_mode = _load_symbol_ohlcv_on_demand(data_provider, item["symbol"], market, item)
    if df.empty:
        st.caption("차트를 표시할 주가 데이터가 없습니다.")
        return

    if stitch_mode in ("intraday", "post_close") and not item.get("live"):
        live_price = _fmt_price(df["close"].iloc[-1], market)
        live_dt = str(df["date"].iloc[-1])[:10] if "date" in df.columns else ""
        quote_label = "금일 실시간 시세" if stitch_mode == "intraday" else "금일 마감 시세"
        st.caption(
            _md(
                f"ℹ️ 차트·기술지표에는 {quote_label}(**{live_price}**, {live_dt})가 반영되었습니다. "
                f"아래 알고리즘 판정은 스크리닝 기준일({item.get('last_date') or '-'}) 데이터 기준입니다."
            )
        )

    sma_period = _extract_monthly_sma_period(item)
    ind = calculate_technical_indicators(df, min_bars=5)
    summary_parts: List[str] = []
    if ind is not None and not ind.empty:
        last = ind.iloc[-1]
        if pd.notna(last.get("ma20")) and float(last["ma20"]) > 0:
            summary_parts.append(f"MA20 **{_fmt_price(last['ma20'], market)}**")
        if pd.notna(last.get("ma60")) and float(last["ma60"]) > 0:
            summary_parts.append(f"MA60 **{_fmt_price(last['ma60'], market)}**")
        if pd.notna(last.get("rsi14")):
            summary_parts.append(f"RSI(14) **{float(last['rsi14']):.1f}**")
        if pd.notna(last.get("macd_hist")):
            summary_parts.append(f"MACD Hist **{float(last['macd_hist']):+.2f}**")
        if pd.notna(last.get("cloud_top")) and float(last["cloud_top"]) > 0:
            summary_parts.append(
                f"구름대 **{_fmt_price(last['cloud_bottom'], market)}~{_fmt_price(last['cloud_top'], market)}**"
            )
    monthly = resample_to_monthly(df)
    if monthly is not None and len(monthly) >= sma_period:
        m_sma = monthly["close"].rolling(window=sma_period).mean().iloc[-1]
        if pd.notna(m_sma) and float(m_sma) > 0:
            summary_parts.append(f"월봉SMA{sma_period} **{_fmt_price(m_sma, market)}**")
    if summary_parts:
        st.caption(_md(" · ".join(summary_parts)))

    cup_pat = _extract_cup_pattern(item)
    if cup_pat is not None:
        cup_parts: List[str] = [
            f"피봇 **{_fmt_price(cup_pat.get('pivot_price'), market)}**",
            f"목표가 **{_fmt_price(cup_pat.get('target_price'), market)}**",
            f"손절가 **{_fmt_price(cup_pat.get('stop_loss_price'), market)}**",
            f"좌측고점 **{_fmt_price(cup_pat.get('p1_price'), market)}** ({cup_pat.get('p1_date')})",
            f"컵바닥 **{_fmt_price(cup_pat.get('cup_low_price'), market)}** ({cup_pat.get('cup_low_date')})",
            f"우측고점 **{_fmt_price(cup_pat.get('p2_price'), market)}** ({cup_pat.get('p2_date')})",
            f"핸들저점 **{_fmt_price(cup_pat.get('handle_low_price'), market)}** ({cup_pat.get('handle_low_date')})",
        ]
        st.caption(_md("☕ 컵앤핸들 주요 값: " + " · ".join(cup_parts)))

    smc_pat = _extract_smc_pattern(item)
    if smc_pat is not None:
        smc_parts: List[str] = [
            f"진입가 **{_fmt_price(smc_pat.get('entry_price'), market)}**",
            f"목표가 **{_fmt_price(smc_pat.get('target_price'), market)}**",
            f"손절가 **{_fmt_price(smc_pat.get('stop_loss_price'), market)}**",
            f"스윕 **{_fmt_price(smc_pat.get('sweep_low'), market)}** ({smc_pat.get('sweep_date')})",
            f"CHoCH **{_fmt_price(smc_pat.get('choch_level'), market)}** ({smc_pat.get('choch_date')})",
            f"R:R **{smc_pat.get('rr_ratio')}**",
        ]
        st.caption(_md("🧲 SMC 주요 값: " + " · ".join(smc_parts)))

    tab_daily, tab_monthly = st.tabs(
        ["📈 일봉 · 기술지표 (MA · 일목 · RSI · MACD)", f"📅 월봉 · SMA({sma_period}) 추세"],
        on_change="rerun",
    )
    if tab_daily.open:
        with tab_daily:
            daily_fig = build_screening_daily_chart(df, market, cup_pattern=cup_pat, smc_pattern=smc_pat)
            if daily_fig is not None:
                st.plotly_chart(daily_fig, width="stretch", config={"displayModeBar": False})
            else:
                st.caption("일봉 기술지표 차트를 생성할 데이터가 부족합니다.")
    if tab_monthly.open:
        with tab_monthly:
            monthly_fig = build_screening_monthly_chart(df, sma_period=sma_period)
            if monthly_fig is not None:
                st.plotly_chart(monthly_fig, width="stretch", config={"displayModeBar": False})
            else:
                st.caption("월봉 차트를 생성할 데이터가 부족합니다.")


@st.dialog("📋 종목 스크리닝 상세", width="large")
def _symbol_detail_dialog(
    item: Dict[str, Any],
    market: str,
    format_symbol: Callable[[str, str], str],
    data_provider: Optional[Any] = None,
    sheet: Optional[Any] = None,
    reopen_key: Optional[str] = None,
) -> None:
    _render_symbol_detail(
        item,
        market,
        format_symbol,
        data_provider=data_provider,
        sheet=sheet,
        reopen_key=reopen_key,
    )


_DETAIL_WATCH_FLASH_KEY = "_detail_watch_flash"


def _toggle_detail_watchlist(
    sheet: Any,
    symbol: str,
    market: str,
    algo_id: str,
    added_price: Optional[float],
    reopen_key: Optional[str],
) -> None:
    """Pure state-only callback (no st.toast/st.error inside fragment callback)."""
    try:
        added, _wid = toggle_watchlist_item(
            sheet,
            symbol=symbol,
            market=market,
            algo_id=algo_id,
            added_price=added_price,
        )
        if added:
            st.session_state[_DETAIL_WATCH_FLASH_KEY] = ("toast", f"★ {symbol} ({algo_id}) 관심종목에 등록했습니다.")
        else:
            st.session_state[_DETAIL_WATCH_FLASH_KEY] = ("toast", f"☆ {symbol} ({algo_id}) 관심종목에서 해제했습니다.")
    except Exception as exc:
        st.session_state[_DETAIL_WATCH_FLASH_KEY] = ("error", f"⚠️ 관심종목을 개인 Sheet에 저장하지 못했습니다: {exc}")
    if reopen_key:
        st.session_state[reopen_key] = symbol


def _render_symbol_detail(
    item: Dict[str, Any],
    market: str,
    format_symbol: Callable[[str, str], str],
    data_provider: Optional[Any] = None,
    sheet: Optional[Any] = None,
    reopen_key: Optional[str] = None,
) -> None:
    flash = st.session_state.pop(_DETAIL_WATCH_FLASH_KEY, None)
    if flash is not None:
        kind, msg = flash
        if kind == "error":
            st.error(msg)
        else:
            st.toast(msg)
    display = format_symbol(item["symbol"], market)
    live = " (실시간)" if item.get("live") else ""
    watchlist_items: List[Dict[str, Any]] = []
    if sheet is not None:
        try:
            watchlist_items = load_watchlist_items(sheet)
        except Exception as exc:
            logger.warning("Detail popup watchlist load failed for %s (%s): %s", item["symbol"], market, exc)
    with st.container():
        st.markdown(
            _md(
                f"**🔎 {display}** · {_fmt_price(item.get('last_close'), market)} · "
                f"기준일 {item.get('last_date') or '-'}{live} · {item.get('bars', 0)}봉"
            )
        )
        _render_symbol_charts(item, market, data_provider)
        for algo_row in item.get("algos", []):
            algo_id = str(algo_row.get("algo_id", "") or "")
            name = algo_row.get("algo_name", algo_id)
            phase = " · 실시간 시세 반영" if algo_row.get("phase") == "live" else ""
            if sheet is not None and is_watchlist_supported(algo_id):
                h_col, w_col = st.columns([4, 1])
                h_col.markdown(f"**{_md(name)}** — {_md(table_cell(algo_row))}{phase}")
                watched = is_watchlisted(watchlist_items, market, item["symbol"], algo_id)
                w_col.button(
                    "★ 관심해제" if watched else "☆ 관심등록",
                    key=f"detail_watch_{market}_{item['symbol']}_{algo_id}",
                    width="stretch",
                    on_click=_toggle_detail_watchlist,
                    kwargs={
                        "sheet": sheet,
                        "symbol": item["symbol"],
                        "market": market,
                        "algo_id": algo_id,
                        "added_price": item.get("last_close"),
                        "reopen_key": reopen_key,
                    },
                )
            else:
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
    data_provider: Optional[Any] = None,
    sheet: Optional[Any] = None,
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

    view = st.segmented_control(
        "표시 범위",
        ["전체", "신호 있음", "신호 없음"],
        default="전체",
        key=f"{key_prefix}_report_filter",
        label_visibility="collapsed",
    ) or "전체"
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
        _symbol_detail_dialog(
            item,
            market,
            format_symbol,
            data_provider=data_provider,
            sheet=sheet,
            reopen_key=open_key,
        )
