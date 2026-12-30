"""
Mobile-friendly card view renderer for Lots and Signals (R3.5).
"""
from __future__ import annotations

import html
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from core.algorithms import default_registry
from core.algorithms.base import Signal
from core.data.market_data_provider import HybridMarketDataProvider
from core.indicators import calculate_technical_indicators, resample_to_monthly
from core.ledger.models import Lot, LotMetrics

_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)\$")

_STATUS_BADGE_STYLES: Dict[str, Tuple[str, str, str]] = {
    # tone -> (text_color, bg_color, border_color)
    "danger": ("#b91c1c", "#fef2f2", "#fca5a5"),
    "warn": ("#b45309", "#fffbeb", "#fcd34d"),
    "buy": ("#15803d", "#f0fdf4", "#86efac"),
    "info": ("#6d28d9", "#f5f3ff", "#c4b5fd"),
    "neutral": ("#4b5563", "#f3f4f6", "#d1d5db"),
}


def _escape_streamlit_md(text: str) -> str:
    """Escape literal '$' so Streamlit Markdown does not parse currency pairs as LaTeX math."""
    return _UNESCAPED_DOLLAR_RE.sub(r"\\$", text)


def _fmt_usd(amount: float) -> str:
    return f"-${abs(amount):,.2f}" if amount < 0 else f"${amount:,.2f}"


def _fmt_mkt_price(price: float, is_kr: bool) -> str:
    return f"{price:,.0f}원" if is_kr else _fmt_usd(price)


def _fmt_gap_from_curr(current_price: Optional[float], target_price: float) -> str:
    """Format percentage distance from current_price to target_price, e.g. ' · 현재가 대비 +5.2%'."""
    if current_price is None or current_price <= 0 or target_price <= 0:
        return ""
    gap_pct = (target_price - current_price) / current_price * 100.0
    if abs(gap_pct) < 0.05:
        return " · 현재가 도달"
    return f" · 현재가 대비 {gap_pct:+.1f}%"


def _stitch_live_price_for_indicators(
    cached_df: Optional[pd.DataFrame],
    current_price: Optional[float],
    market: str,
    current_volume: Optional[float] = None,
    live_quote: Optional[Dict[str, Any]] = None,
) -> Optional[pd.DataFrame]:
    """
    Attach the live price onto cached OHLCV during active/un-cached sessions (0 API calls).

    `live_quote` should be a quote fetched in the current session/bucket: its open/high/low/volume are
    carried over so a post-close gap-fill bar keeps the real day range (not a flat O=H=L=C candle).
    Without it (or `current_volume`), the quote is price-only: it may stitch intraday, but never as a
    post-close closing bar, since a stale or fallback price must not become today's close.
    """
    if cached_df is None or cached_df.empty:
        return cached_df
    if current_price is None or current_price <= 0:
        return cached_df
    quote: Dict[str, Any] = {"price": float(current_price)}
    if isinstance(live_quote, dict):
        for field in ("open", "high", "low", "volume"):
            raw = live_quote.get(field)
            if raw is None:
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if field == "volume" or val > 0:
                quote[field] = val
    if current_volume is not None and "volume" not in quote:
        try:
            quote["volume"] = float(current_volume)
        except (TypeError, ValueError):
            pass
    return HybridMarketDataProvider.stitch_live_quote_if_applicable(
        HybridMarketDataProvider.__new__(HybridMarketDataProvider),
        cached_df,
        quote,
        market=market,
        allow_missing_volume=True,
    )


def compute_lot_guidance_with_status(
    lot: Lot,
    avg_price: float,
    current_price: Optional[float],
    algo_configs: Dict[str, Dict[str, Any]],
    global_hard_stop_loss_pct: float = -0.15,
    cached_df: Optional[pd.DataFrame] = None,
    current_volume: Optional[float] = None,
    live_quote: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Optional[Tuple[str, str]]]:
    """
    Compute compact, algorithm-specific sell / add-buy price guidance items AND a real-time
    action status badge `(label, tone)` for an OPEN lot.
    Uses only lot state, algorithm params, live price, and optional locally cached OHLCV (0 API calls).
    """
    if avg_price <= 0:
        return [], None

    is_kr = lot.market.upper() == "KR"
    has_live = current_price is not None and current_price > 0
    curr_px = float(current_price) if has_live else 0.0
    pnl_rate = ((curr_px - avg_price) / avg_price) if has_live else 0.0

    algo_id = lot.algo_id
    algo = default_registry.get(algo_id)
    raw_params = algo_configs.get(algo_id, {}).get("params", {})
    p = algo.merge_params(raw_params) if algo is not None else {}
    state = lot.algo_state or {}
    items: List[str] = []
    live_status: Optional[Tuple[str, str]] = None

    if algo_id in {"kr_monthly_trend", "us_monthly_trend"}:
        tp_rate = float(p.get("target_profit_rate", 0.20))
        sl_rate = float(p.get("stop_loss_rate", -0.07))
        sma_period = int(p.get("monthly_sma_period", 10))
        tp_price = avg_price * (1.0 + tp_rate)
        sl_price = avg_price * (1.0 + sl_rate)
        items.append(f"🔴 익절: **{_fmt_mkt_price(tp_price, is_kr)}** ({tp_rate*100:+.0f}%{_fmt_gap_from_curr(current_price, tp_price)})")
        items.append(f"🛑 손절: **{_fmt_mkt_price(sl_price, is_kr)}** ({sl_rate*100:.1f}%{_fmt_gap_from_curr(current_price, sl_price)})")
        sma_val = None
        if cached_df is not None and not cached_df.empty:
            monthly = resample_to_monthly(cached_df)
            if len(monthly) >= sma_period:
                val = monthly["close"].rolling(window=sma_period).mean().iloc[-1]
                if pd.notna(val) and float(val) > 0:
                    sma_val = float(val)
        if sma_val is not None:
            items.append(f"📉 추세이탈: 월봉SMA{sma_period} **{_fmt_mkt_price(sma_val, is_kr)}**{_fmt_gap_from_curr(current_price, sma_val)}")
        else:
            items.append(f"📉 추세이탈: 월봉SMA{sma_period} 하향")

        if has_live:
            if pnl_rate <= sl_rate:
                live_status = ("🚨 손절 매도 도달", "danger")
            elif pnl_rate >= tp_rate:
                live_status = ("🔴 익절 매도 도달", "warn")
            elif sma_val is not None and curr_px < sma_val:
                live_status = (f"⚠️ 월봉SMA{sma_period} 이탈 매도", "warn")
            else:
                live_status = ("🔵 보유 유지", "neutral")

    elif algo_id in {"kr_cup_and_handle", "us_cup_and_handle"}:
        tp_rate = float(p.get("target_profit_rate", 0.10))
        sl_rate = float(p.get("stop_loss_rate", -0.05))
        custom_tp = float(state.get("target_price", 0.0) or 0.0)
        custom_sl = float(state.get("stop_loss_price", 0.0) or 0.0)
        tp_price = custom_tp if custom_tp > 0 else avg_price * (1.0 + tp_rate)
        sl_price = custom_sl if custom_sl > 0 else avg_price * (1.0 + sl_rate)
        tp_pct = (tp_price - avg_price) / avg_price * 100.0
        sl_pct = (sl_price - avg_price) / avg_price * 100.0
        items.append(f"🔴 익절: **{_fmt_mkt_price(tp_price, is_kr)}** ({tp_pct:+.1f}%{_fmt_gap_from_curr(current_price, tp_price)})")
        items.append(f"🛑 손절: **{_fmt_mkt_price(sl_price, is_kr)}** ({sl_pct:+.1f}%{_fmt_gap_from_curr(current_price, sl_price)})")

        if has_live:
            if pnl_rate <= sl_rate or (custom_sl > 0 and curr_px <= custom_sl):
                live_status = ("🚨 손절 매도 도달", "danger")
            elif pnl_rate >= tp_rate or (custom_tp > 0 and curr_px >= custom_tp):
                live_status = ("🔴 익절 매도 도달", "warn")
            else:
                live_status = ("🔵 보유 유지", "neutral")

    elif algo_id in {"kr_smc", "us_smc"}:
        tp_rate = float(p.get("target_profit_rate", 0.10))
        sl_rate = float(p.get("stop_loss_rate", -0.05))
        custom_tp = float(state.get("target_price", 0.0) or 0.0)
        custom_sl = float(state.get("stop_loss_price", 0.0) or 0.0)
        tp_price = custom_tp if custom_tp > 0 else avg_price * (1.0 + tp_rate)
        sl_price = custom_sl if custom_sl > 0 else avg_price * (1.0 + sl_rate)
        tp_pct = (tp_price - avg_price) / avg_price * 100.0
        sl_pct = (sl_price - avg_price) / avg_price * 100.0
        items.append(f"🔴 익절(주요고점): **{_fmt_mkt_price(tp_price, is_kr)}** ({tp_pct:+.1f}%{_fmt_gap_from_curr(current_price, tp_price)})")
        items.append(f"🛑 손절(OB저점): **{_fmt_mkt_price(sl_price, is_kr)}** ({sl_pct:+.1f}%{_fmt_gap_from_curr(current_price, sl_price)})")

        if has_live:
            if (custom_sl > 0 and curr_px <= custom_sl) or (custom_sl <= 0 and pnl_rate <= sl_rate):
                live_status = ("🚨 손절 매도 도달", "danger")
            elif (custom_tp > 0 and curr_px >= custom_tp) or (custom_tp <= 0 and pnl_rate >= tp_rate):
                live_status = ("🔴 익절 매도 도달", "warn")
            else:
                live_status = ("🔵 보유 유지", "neutral")

    elif algo_id in {"kr_fujimoto_126", "us_fujimoto_126"}:
        sl_rate = float(p.get("stop_loss_rate", -0.05))
        sl_price = avg_price * (1.0 + sl_rate)
        entry_stage = int(state.get("entry_stage", 0) or 0)
        exit_stage = int(state.get("exit_stage", 0) or 0)
        rsi_os = float(p.get("rsi_oversold", 30.0))
        rsi_ob = float(p.get("rsi_overbought", 70.0))
        ma_n = int(float(p.get("stage2_ma_period", 20) or 0))
        max_dd = float(p.get("max_add_drawdown", -0.10))
        raw_kijun_exit = p.get("exit3_kijun_break", True)
        exit3_kijun_enabled = (
            raw_kijun_exit if isinstance(raw_kijun_exit, bool)
            else str(raw_kijun_exit).strip().lower() in {"1", "true", "yes", "y", "on"}
        )

        cloud_top = cloud_bottom = kijun_sen = None
        ind = None
        if cached_df is not None and not cached_df.empty:
            work_df = _stitch_live_price_for_indicators(
                cached_df, current_price, lot.market, current_volume=current_volume, live_quote=live_quote
            )
            ind = calculate_technical_indicators(work_df, min_bars=5)
            if ind is not None and not ind.empty:
                ct = float(ind["cloud_top"].iloc[-1])
                cb = float(ind["cloud_bottom"].iloc[-1])
                kj = float(ind["kijun_sen"].iloc[-1])
                if ct > 0:
                    cloud_top = ct
                if cb > 0:
                    cloud_bottom = cb
                if not pd.isna(kj) and kj > 0:
                    kijun_sen = kj

        if exit_stage > 0 and entry_stage < 3:
            items.append(f"⏸️ 추가매수 중단: 분할 청산 진행 중 ({entry_stage}/3단계에서 종료)")
        elif entry_stage == 0:
            items.append("🕒 추매대기(1단계): RSI≤30 반등 + 3증 충족 시 (1/9)")
        elif entry_stage == 1:
            ma_txt = f" + {ma_n}일선 회복" if ma_n > 0 else ""
            items.append(f"🕒 추매대기(2단계): MACD 골든크로스{ma_txt} 시 (2/9)")
        elif entry_stage == 2:
            if cloud_top is not None:
                items.append(
                    f"🕒 추매대기(3단계): 구름상단 **{_fmt_mkt_price(cloud_top, is_kr)}** 돌파 + 전환선>기준선 시 (6/9)"
                )
            else:
                items.append("🕒 추매대기(3단계): 구름상단 돌파 + 전환선>기준선 시 (6/9)")
        else:
            items.append("✅ 매수완료 (3/3)")

        if exit_stage == 0:
            sell_txt = "(1차): RSI≥70 이탈 시(1/9)"
        elif exit_stage == 1:
            sell_txt = "(2차): MACD 데드크로스 시(2/9)"
        elif exit3_kijun_enabled and kijun_sen is not None:
            sell_txt = f"(3차): 기준선 **{_fmt_mkt_price(kijun_sen, is_kr)}** 이탈{_fmt_gap_from_curr(current_price, kijun_sen)} 시 전량청산"
        elif exit3_kijun_enabled:
            sell_txt = "(3차): 기준선 이탈 시 전량청산"
        else:
            sell_txt = "(3차): 전량청산"
        if entry_stage < 3:
            # Cloud-bottom full exit only applies after the Stage 3 cloud-breakout entry
            items.append(f"🕒 매도대기{sell_txt} · 구름하단 청산은 3단계 매수 후 적용")
        elif cloud_bottom is not None:
            items.append(
                f"🕒 매도대기{sell_txt} · 구름하단 **{_fmt_mkt_price(cloud_bottom, is_kr)}**{_fmt_gap_from_curr(current_price, cloud_bottom)}"
            )
        else:
            items.append(f"🕒 매도대기{sell_txt} · 구름하단 이탈")
        items.append(f"🛑 손절: **{_fmt_mkt_price(sl_price, is_kr)}** ({sl_rate*100:.1f}%{_fmt_gap_from_curr(current_price, sl_price)})")

        if has_live:
            eff_entry_stage = entry_stage if entry_stage > 0 else 1
            if exit_stage < 3 and pnl_rate <= sl_rate:
                live_status = ("🚨 손절 전량매도 도달", "danger")
            elif exit_stage < 3 and eff_entry_stage >= 3 and cloud_bottom is not None and curr_px < cloud_bottom:
                live_status = ("🚨 구름하단 이탈 전량매도", "danger")
            elif exit_stage == 2 and exit3_kijun_enabled and kijun_sen is not None and curr_px < kijun_sen:
                live_status = ("🚨 기준선 이탈 전량매도", "danger")
            elif ind is not None and len(ind) >= 2:
                last = ind.iloc[-1]
                prev = ind.iloc[-2]
                curr_rsi = float(last["rsi14"])
                prev_rsi = float(prev["rsi14"])
                macd_hist = float(last["macd_hist"])
                prev_macd_hist = float(prev["macd_hist"])
                tenkan = float(last["tenkan_sen"])
                kijun = float(last["kijun_sen"])
                recent_max_rsi = float(ind["rsi14"].tail(6).iloc[:-1].max())

                macd_cross_down = prev_macd_hist >= 0.0 and macd_hist < 0.0
                macd_stayed_neg = (
                    eff_entry_stage >= 2
                    and macd_hist < 0.0
                    and exit_stage < 2
                    and float(ind["macd_hist"].tail(10).max()) > 0.0
                )
                stage2_macd = macd_cross_down or macd_stayed_neg
                stage1_rsi = (recent_max_rsi >= rsi_ob and curr_rsi < rsi_ob) or (
                    pnl_rate >= 0.03 and recent_max_rsi >= (rsi_ob - 5.0) and curr_rsi < prev_rsi and curr_px < tenkan
                )

                if exit_stage < 2 and stage2_macd:
                    live_status = ("🔴 2차 분할매도 도달 (MACD)", "warn")
                elif exit_stage < 1 and stage1_rsi:
                    live_status = ("🔴 1차 분할매도 도달 (RSI)", "warn")
                elif exit_stage == 0 and entry_stage < 3:
                    dd_ok = (entry_stage == 0) or (pnl_rate >= max_dd)
                    if entry_stage == 0:
                        s1_ok = ((prev_rsi <= rsi_os) and (curr_rsi > rsi_os)) or (
                            (curr_rsi <= rsi_os + 2.0) and (curr_rsi > prev_rsi)
                        )
                        if s1_ok:
                            live_status = ("🟢 1단계 매수 조건 충족", "buy")
                    elif entry_stage == 1:
                        ma_ok = True
                        if ma_n > 0:
                            ma_val = ind["close"].rolling(window=ma_n, min_periods=ma_n).mean().iloc[-1]
                            ma_ok = (not pd.isna(ma_val)) and (curr_px >= float(ma_val))
                        if macd_hist > 0.0 and macd_hist >= prev_macd_hist and ma_ok and dd_ok:
                            live_status = ("🟢 2단계 추매 조건 충족", "buy")
                    elif entry_stage == 2:
                        if cloud_top is not None and curr_px > cloud_top and tenkan > kijun and dd_ok:
                            live_status = ("🟢 3단계 추매 조건 충족", "buy")

            if live_status is None:
                live_status = ("🔵 보유 유지", "neutral")

    elif algo_id == "us_infinite_buying":
        from core.algorithms.us_infinite_buying import USInfiniteBuyingAlgorithm

        import dataclasses as _dc

        # Guidance uses the ledger avg_price passed in (may differ from lot.avg_price after KIS sync)
        rt = USInfiniteBuyingAlgorithm.runtime_snapshot(
            lot.symbol, lot=_dc.replace(lot, avg_price=avg_price), params=raw_params, current_price=current_price or 0.0,
        )
        division = rt["division_count"]
        target_roi = rt["target_roi"]
        curr_round = rt["t_val"]
        is_rev = rt["reverse"]
        was_rev = str(state.get("v4_mode", "NORMAL") or "NORMAL").upper() == "REVERSE"
        cash = rt["cash"]
        if not rt["has_pos"]:
            return items, None

        if is_rev:
            first_done = rt["reverse_first_sell_done"]
            sell_qty = USInfiniteBuyingAlgorithm.reverse_sell_qty(lot.qty, division)
            recovery_px = round(avg_price * (1.0 - target_roi), 2)
            stage_txt = "2단계 (5일평균 LOC 매도 + 잔금/4 쿼터매수)" if first_done else f"1단계 무조건 매도 ({sell_qty}주)"
            items.append(f"🔁 리버스모드 (T={curr_round:g}/{division}) · {stage_txt}")
            items.append(
                f"📈 일반모드 복귀: **>{_fmt_usd(recovery_px)}** (평단 -{target_roi*100:.0f}%, T≤{division-1}) · 잔금 **{_fmt_usd(cash)}**"
            )
            if has_live:
                if not first_done:
                    live_status = (f"🟠 리버스 1단계 매도 필요 ({sell_qty}주)", "warn")
                else:
                    live_status = ("🔁 리버스모드 진행 중", "info")
        else:
            star_pct = rt["star_pct"]
            star_point = rt["star_point"]
            target_price = rt["target_price"]
            quarter_qty = lot.qty // 4
            if quarter_qty > 0:
                items.append(
                    f"🔴 매도(V4): 쿼터 1/4 별지점(☆{star_pct:+.2f}%) **${star_point:,.2f}** · 지정가 3/4 **${target_price:,.2f}** (+{target_roi*100:.1f}%)"
                )
            else:
                items.append(f"🔴 익절(지정가): **${target_price:,.2f}** (+{target_roi*100:.1f}%)")

            one_round = rt["one_round"]
            cap = rt["cap_price"]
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

            if has_live:
                if was_rev:
                    live_status = ("🟢 일반모드 복귀 조건 충족", "buy")
                elif curr_px >= target_price:
                    live_status = ("🔴 익절가 도달 (지정가 매도 구간)", "warn")
                elif quarter_qty > 0 and curr_px >= star_point:
                    live_status = ("🟠 별지점 상회 (쿼터 1/4 매도 구간)", "warn")
                elif curr_px <= star_buy:
                    live_status = ("🟢 별지점 이하 (LOC 추매 구간)", "buy")
                else:
                    live_status = ("🔵 보유 유지 (LOC·지정가 대기)", "neutral")

    else:
        # manual or unregistered algorithm -> global hard stop-loss only
        hard_sl_price = avg_price * (1.0 + float(global_hard_stop_loss_pct))
        items.append(
            f"🛑 공통 강제손절: **{_fmt_mkt_price(hard_sl_price, is_kr)}** ({global_hard_stop_loss_pct*100:.1f}%{_fmt_gap_from_curr(current_price, hard_sl_price)})"
        )
        if has_live:
            if pnl_rate <= float(global_hard_stop_loss_pct):
                live_status = ("🚨 공통 강제손절 도달", "danger")
            else:
                live_status = ("🔵 보유 유지", "neutral")

    return items, live_status


def compute_lot_guidance(
    lot: Lot,
    avg_price: float,
    current_price: Optional[float],
    algo_configs: Dict[str, Dict[str, Any]],
    global_hard_stop_loss_pct: float = -0.15,
    cached_df: Optional[pd.DataFrame] = None,
    current_volume: Optional[float] = None,
    live_quote: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Compute compact, algorithm-specific sell / add-buy price guidance badges for an OPEN lot.
    Uses only lot state, algorithm params, live price, and optional locally cached OHLCV (0 API calls).
    """
    items, _ = compute_lot_guidance_with_status(
        lot=lot,
        avg_price=avg_price,
        current_price=current_price,
        algo_configs=algo_configs,
        global_hard_stop_loss_pct=global_hard_stop_loss_pct,
        cached_df=cached_df,
        current_volume=current_volume,
        live_quote=live_quote,
    )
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


def _render_status_badge_html(live_status: Tuple[str, str]) -> str:
    label, tone = live_status
    fg, bg, border = _STATUS_BADGE_STYLES.get(tone, _STATUS_BADGE_STYLES["neutral"])
    safe_label = html.escape(label)
    return (
        f'<span style="display:inline-block;padding:1px 8px;border-radius:999px;'
        f'font-size:0.78rem;font-weight:600;color:{fg};background:{bg};'
        f'border:1px solid {border};line-height:1.5;">{safe_label}</span>'
    )


def _normalize_opinion_symbol(symbol: Any, market: str = "") -> str:
    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""
    if raw.isdigit() and (market == "KR" or len(raw) <= 6):
        return raw.zfill(6)
    return raw


def _opinion_badge_tone(opinion_text: str) -> str:
    text = str(opinion_text or "").strip().upper()
    if not text:
        return "neutral"
    if any(k in text for k in ("매도", "비중축소", "축소", "손절", "SELL", "REDUCE")):
        return "danger"
    if any(k in text for k in ("매수", "비중확대", "확대", "BUY", "ADD", "ACCUMULATE")):
        return "buy"
    if any(k in text for k in ("보유", "관망", "중립", "HOLD", "WATCH", "NEUTRAL")):
        return "warn"
    return "info"


def build_latest_opinions_by_symbol(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """
    Index Opinions sheet rows by `(market, normalized_symbol)`, keeping the latest row
    per key (comparing `updated_at` lexicographically, breaking ties by later row order).
    Rows with blank `market` are stored under `("", symbol)` as a fallback.
    """
    best: Dict[Tuple[str, str], Tuple[str, int, Dict[str, Any]]] = {}
    for idx, row in enumerate(rows or []):
        market = str(row.get("market", "") or "").strip().upper()
        symbol = _normalize_opinion_symbol(row.get("symbol", ""), market)
        if not symbol:
            continue
        opinion_val = str(row.get("opinion", "") or "").strip()
        summary_val = str(row.get("summary", "") or "").strip()
        detail_val = str(row.get("detail", "") or "").strip()
        if not (opinion_val or summary_val or detail_val):
            continue
        updated_at = str(row.get("updated_at", "") or "").strip()
        key = (market, symbol)
        prev = best.get(key)
        candidate = (updated_at, idx, {
            "updated_at": updated_at,
            "symbol": symbol,
            "market": market,
            "opinion": opinion_val,
            "summary": summary_val,
            "detail": detail_val,
        })
        if prev is None or (updated_at, idx) >= (prev[0], prev[1]):
            best[key] = candidate
    return {k: v[2] for k, v in best.items()}


def lookup_opinion_for_lot(
    opinions_map: Optional[Dict[Tuple[str, str], Dict[str, Any]]],
    market: str,
    symbol: str,
) -> Optional[Dict[str, Any]]:
    if not opinions_map:
        return None
    mkt = str(market or "").strip().upper()
    sym = _normalize_opinion_symbol(symbol, mkt)
    if not sym:
        return None
    return opinions_map.get((mkt, sym)) or opinions_map.get(("", sym))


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
    live_status: Optional[Tuple[str, str]] = None,
    opinion: Optional[Dict[str, Any]] = None,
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

        algo_obj = default_registry.get(lot.algo_id)
        algo_icon = f"{algo_obj.icon} " if algo_obj is not None and algo_obj.icon else ""
        algo_badge = "⚠️ 미할당(manual)" if lot.algo_id == "manual" else f"{algo_icon}`{lot.algo_id}` v{lot.algo_version}"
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

        status_html = _render_status_badge_html(live_status) if live_status else ""
        st.markdown(
            f"""
            <div style="display:flex;flex-wrap:wrap;gap:14px;align-items:baseline;font-size:0.86rem;line-height:1.4;margin:2px 0 4px 0;">
                <span><span style="color:#6b7280;">잔량</span> <b>{metrics.remaining_qty:,}주</b></span>
                <span><span style="color:#6b7280;">평단가</span> <b>{price_fmt.format(metrics.avg_price)}</b></span>
                <span><span style="color:#6b7280;">현재가</span> {curr_html}</span>
                <span><span style="color:#6b7280;">평가손익</span> <b style="color:{pnl_color};">{pnl_txt}</b></span>
                <span><span style="color:#6b7280;">실현손익</span> <b>{pnl_fmt.format(metrics.realized_pnl)}</b></span>
                {status_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if guidance_items:
            st.caption(_escape_streamlit_md("  |  ".join(guidance_items)))

        if opinion:
            op_label = str(opinion.get("opinion", "") or "").strip()
            op_summary = str(opinion.get("summary", "") or "").strip()
            op_detail = str(opinion.get("detail", "") or "").strip()
            op_updated = str(opinion.get("updated_at", "") or "").strip()
            badge_html = (
                _render_status_badge_html((f"AI 의견: {op_label}", _opinion_badge_tone(op_label)))
                if op_label
                else _render_status_badge_html(("AI 의견", "info"))
            )
            summary_html = (
                f'<span style="font-size:0.84rem;color:var(--text-color, inherit);">{html.escape(op_summary)}</span>'
                if op_summary
                else ""
            )
            updated_html = (
                f'<span style="font-size:0.76rem;color:var(--text-color, inherit);opacity:0.68;">({html.escape(op_updated)})</span>'
                if op_updated
                else ""
            )
            st.markdown(
                f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;'
                f'margin-top:4px;padding-top:6px;border-top:1px dashed rgba(148,163,184,0.35);">'
                f"{badge_html}{summary_html}{updated_html}</div>",
                unsafe_allow_html=True,
            )
            if op_detail:
                with st.expander("상세 의견 보기", expanded=False):
                    st.markdown(_escape_streamlit_md(op_detail))


def render_signal_card(
    signal: Signal,
    idx: int,
    on_order_click: Callable[[Signal], None],
    symbol_name: Optional[str] = None,
    is_watchlisted: bool = False,
    on_watch_click: Optional[Callable[[Signal], None]] = None,
) -> None:
    with st.container(border=True):
        if on_watch_click is not None:
            c1, c_watch, c2 = st.columns([3, 1, 1])
        else:
            c1, c2 = st.columns([3, 1])
            c_watch = None
        action_icon = "🟢 매수" if signal.action.value == "BUY" else "🔴 매도"
        algo_obj = default_registry.get(signal.algo_id)
        algo_icon = f"{algo_obj.icon} " if algo_obj is not None and algo_obj.icon else ""
        symbol_title = _format_symbol_title(signal.symbol, signal.market.value, symbol_name)
        c1.markdown(
            f"**{action_icon} {symbol_title}** ({signal.market.value}) · {algo_icon}`{signal.algo_id}` (점수 {signal.score:.0f})"
        )
        if c_watch is not None and on_watch_click is not None:
            watch_label = "★ 관심해제" if is_watchlisted else "☆ 관심등록"
            if c_watch.button(
                watch_label,
                key=f"watch_{signal.algo_id}_{signal.symbol}_{idx}",
                width="stretch",
            ):
                on_watch_click(signal)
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
