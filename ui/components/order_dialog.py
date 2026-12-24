"""
Order confirmation modal before placing any real/mock broker order (R3.3).

- Shows a price chart (candles + MA20/MA60 + volume) with the order price and
  algorithm reference levels (target / stop-loss / avg price) as evidence.
- BUY: quantity and order amount can be edited manually (linked to each other).
- Order type selectable per market (KR: 지정가/시장가/조건부지정가/최유리/최우선, US: 지정가/LOC/LOO/MOC/MOO).
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from datetime import date
from typing import Any, Callable, Dict, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.algorithms import default_registry
from core.algorithms.us_infinite_buying import USInfiniteBuyingAlgorithm
from core.algorithms.base import (
    KR_AFTER_HOURS_PRICE_TYPES,
    PRICE_TYPE_HELP,
    US_DAYTIME_PRICE_TYPES,
    Condition,
    Market,
    PriceType,
    Signal,
    SignalAction,
    get_supported_price_types,
    validate_price_type_for_phase,
)
from core.data.fundamentals import KrOrderInsight, NaverFundamentalProvider
from core.execution.order_service import OrderService
from core.indicators import calculate_technical_indicators, resample_to_monthly
from core.kis.client import MockKISClient
from core.ledger.models import Fill, FillSide, Lot, LotMetrics, LotStatus
from core.market_calendar import kr_after_hours_phase, us_daytime_phase
from ui.auth import AppServices
from ui.components.infinite_order_panel import (
    INFINITE_ALGO_ID,
    InfiniteOrderContext,
    load_infinite_context,
    render_recommendation_badge,
    render_recommendation_table,
    render_status_panel,
    v4_kind_label,
)

CHART_LOOKBACK_DAYS = 200
MONTHLY_CHART_LOOKBACK_DAYS = 750
CHART_BARS = 120
MONTHLY_CHART_BARS = 24
FUJIMOTO_ALGO_IDS = {"kr_fujimoto_126", "us_fujimoto_126"}
MONTHLY_TREND_ALGO_IDS = {"kr_monthly_trend", "us_monthly_trend"}
CUP_AND_HANDLE_ALGO_IDS = {"kr_cup_and_handle", "us_cup_and_handle"}
SMC_ALGO_IDS = {"kr_smc", "us_smc"}


def kr_tick_size(price: float) -> int:
    """KRX tick size table (KOSPI/KOSDAQ unified since 2023)."""
    if price < 2_000:
        return 1
    if price < 5_000:
        return 5
    if price < 20_000:
        return 10
    if price < 50_000:
        return 50
    if price < 200_000:
        return 100
    if price < 500_000:
        return 500
    return 1_000


def round_to_tick(price: float, market: str) -> float:
    if market.upper() != "KR":
        return round(price, 2)
    tick = kr_tick_size(price)
    return float(round(price / tick) * tick)


def _signal_key(signal: Signal) -> str:
    raw = f"{signal.action.value}|{signal.algo_id}|{signal.symbol}|{signal.ts}|{signal.lot_id}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]


ORDERED_SIGNAL_KEYS = "ordered_signal_keys"
# Outcomes after which a recommendation card must not be offered again in the same screening result
# UNCONFIRMED: broker outcome unknown -> hide the card so the same signal can't be re-submitted (audit B-2)
_CONSUMED_DECISIONS = {"SUBMITTED", "REJECTED_STALE", "UNCONFIRMED", "REJECTED_UNCONFIRMED"}


def is_signal_consumed(signal: Signal) -> bool:
    """True when this recommendation was already ordered (or found stale) in this session."""
    return _signal_key(signal) in st.session_state.get(ORDERED_SIGNAL_KEYS, set())


def _mark_signal_consumed(signal: Signal) -> None:
    keys = set(st.session_state.get(ORDERED_SIGNAL_KEYS, set()))
    keys.add(_signal_key(signal))
    st.session_state[ORDERED_SIGNAL_KEYS] = keys


def _select_infinite_fills(
    lot: Lot,
    period_rows: Sequence[Dict[str, Any]] = (),
    ccnl_rows: Sequence[Dict[str, Any]] = (),
    sheet_fills: Sequence[Fill] = (),
) -> list[Any]:
    """
    Choose the most complete fill history for the US Infinite Buying average-cost chart.
    - Prefer KIS period history (CTOS4001R) only when it contains BUY fills and covers
      at least as early/complete a history as the Sheet ledger (e.g. onboarded lots).
    - Never let a recent-only KIS window (e.g. TTTS3035R `inquire_ccnl`, which only covers
      ~1 week and may contain only today's reverse sell) overwrite older Sheet `Fills`.
    - When using Sheet `Fills` as the base, supplement with any newer KIS fills not yet
      recorded in the Sheet (deduplicated by normalized `order_no` or `(date, side, qty)`).
    """
    lot_sym = str(lot.symbol or "").strip().upper()
    start_dt = pd.to_datetime(str(lot.buy_date or "")[:10], errors="coerce")

    lot_sheet_fills = [
        f for f in (sheet_fills or ())
        if isinstance(f, Fill) and f.lot_id == lot.lot_id and int(f.qty or 0) > 0 and float(f.price or 0.0) > 0.0
    ]

    def _filter_kis(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
        out: list[Dict[str, Any]] = []
        for r in (rows or ()):
            if not isinstance(r, dict):
                continue
            sym = str(r.get("symbol", "") or "").strip().upper()
            if sym and sym != lot_sym:
                continue
            qty = int(r.get("filled_qty", r.get("qty", 0)) or 0)
            price = float(r.get("avg_price", r.get("price", 0.0)) or 0.0)
            side = str(r.get("side", "") or "").strip().upper()
            f_dt = pd.to_datetime(str(r.get("ord_dt", r.get("date", "")) or "")[:10], errors="coerce")
            if qty <= 0 or price <= 0.0 or side not in ("BUY", "SELL") or pd.isna(f_dt):
                continue
            if pd.notna(start_dt) and f_dt < start_dt:
                continue
            out.append(r)
        return out

    valid_period = _filter_kis(period_rows)
    valid_ccnl = _filter_kis(ccnl_rows)

    def _has_buy(rows: Sequence[Dict[str, Any]]) -> bool:
        return any(str(r.get("side", "") or "").strip().upper() == "BUY" for r in rows)

    def _earliest_kis_dt(rows: Sequence[Dict[str, Any]]) -> Optional[pd.Timestamp]:
        dts = [
            pd.to_datetime(str(r.get("ord_dt", r.get("date", "")) or "")[:10], errors="coerce")
            for r in rows
        ]
        dts = [d for d in dts if pd.notna(d)]
        return min(dts) if dts else None

    if not lot_sheet_fills:
        if valid_period and _has_buy(valid_period):
            return list(valid_period)
        if valid_ccnl and _has_buy(valid_ccnl):
            return list(valid_ccnl)
        return list(valid_period or valid_ccnl)

    sheet_dts = [
        pd.to_datetime(str(f.date or "")[:10], errors="coerce")
        for f in lot_sheet_fills
    ]
    sheet_dts = [d for d in sheet_dts if pd.notna(d)]
    earliest_sheet_dt = min(sheet_dts) if sheet_dts else None
    latest_sheet_dt = max(sheet_dts) if sheet_dts else None

    if valid_period and _has_buy(valid_period):
        earliest_period_dt = _earliest_kis_dt(valid_period)
        covers_earlier_or_equal = (
            earliest_sheet_dt is None
            or (earliest_period_dt is not None and earliest_period_dt <= earliest_sheet_dt)
        )
        if covers_earlier_or_equal and len(valid_period) >= len(lot_sheet_fills):
            return list(valid_period)

    merged: list[Any] = list(lot_sheet_fills)
    seen_order_nos = {
        str(f.order_no or "").strip().lstrip("0")
        for f in lot_sheet_fills
        if str(f.order_no or "").strip().lstrip("0")
    }
    seen_sigs = {
        (str(f.date or "")[:10], f.side.value, int(f.qty or 0))
        for f in lot_sheet_fills
    }
    for r in list(valid_period) + list(valid_ccnl):
        f_dt = pd.to_datetime(str(r.get("ord_dt", r.get("date", "")) or "")[:10], errors="coerce")
        if latest_sheet_dt is not None and pd.notna(f_dt) and f_dt < latest_sheet_dt:
            continue
        ono = str(r.get("order_no", "") or "").strip().lstrip("0")
        sig = (
            f_dt.strftime("%Y-%m-%d") if pd.notna(f_dt) else "",
            str(r.get("side", "") or "").strip().upper(),
            int(r.get("filled_qty", r.get("qty", 0)) or 0),
        )
        if (ono and ono in seen_order_nos) or sig in seen_sigs:
            continue
        if ono:
            seen_order_nos.add(ono)
        seen_sigs.add(sig)
        merged.append(r)
    return merged


def build_infinite_avg_price_series(
    dates: pd.Series,
    lot: Optional[Lot],
    fills: Sequence[Any],
) -> tuple[Optional[pd.Series], Optional[pd.Timestamp]]:
    """
    Build a daily running held-stock average-cost progression series starting from the
    US Infinite Buying lot's start date (`lot.buy_date`) through the latest chart bar.
    Accepts either ledger `Fill` objects or KIS `inquire_ccnl` execution dicts.
    Returns (avg_series_aligned_to_dates, start_timestamp).
    """
    if lot is None or dates.empty:
        return None, None

    dt_series = pd.to_datetime(dates, errors="coerce")
    lot_sym = str(lot.symbol or "").strip().upper()
    start_dt = pd.to_datetime(str(lot.buy_date or "")[:10], errors="coerce")

    # Normalize Fill objects and KIS ccnl dicts into (date_ts, side_order, side_str, qty, price)
    parsed_fills: list[tuple[pd.Timestamp, int, str, int, float]] = []
    for item in fills:
        if isinstance(item, Fill):
            if item.lot_id != lot.lot_id:
                continue
            f_qty = int(item.qty or 0)
            f_price = float(item.price or 0.0)
            side_str = item.side.value
            f_dt = pd.to_datetime(str(item.date or "")[:10], errors="coerce")
        elif isinstance(item, dict):
            sym = str(item.get("symbol", "") or "").strip().upper()
            if sym and sym != lot_sym:
                continue
            f_qty = int(item.get("filled_qty", item.get("qty", 0)) or 0)
            f_price = float(item.get("avg_price", item.get("price", 0.0)) or 0.0)
            side_str = str(item.get("side", "") or "").strip().upper()
            f_dt = pd.to_datetime(str(item.get("ord_dt", item.get("date", "")) or "")[:10], errors="coerce")
            if pd.notna(start_dt) and pd.notna(f_dt) and f_dt < start_dt:
                continue
        else:
            continue

        if f_qty <= 0 or f_price <= 0.0 or side_str not in ("BUY", "SELL") or pd.isna(f_dt):
            continue
        side_order = 0 if side_str == "BUY" else 1
        parsed_fills.append((f_dt, side_order, side_str, f_qty, f_price))

    parsed_fills.sort(key=lambda x: (x[0], x[1]))

    if pd.isna(start_dt) and parsed_fills:
        start_dt = parsed_fills[0][0]
    if pd.isna(start_dt):
        return None, None

    # Replay fills to compute end-of-day running held-stock average price on each fill date
    qty = 0
    cost = 0.0
    avg_by_date: dict[pd.Timestamp, float] = {}
    for f_dt, _, side_str, f_qty, f_price in parsed_fills:
        if side_str == "BUY":
            cost += f_qty * f_price
            qty += f_qty
            if qty > 0:
                avg_by_date[f_dt] = cost / qty
        else:
            if qty > 0:
                curr_avg = cost / qty
                sell_q = min(qty, f_qty)
                qty -= sell_q
                cost = max(0.0, cost - curr_avg * sell_q)
                if qty > 0:
                    avg_by_date[f_dt] = cost / qty
                else:
                    cost = 0.0

    lot_avg = float(lot.avg_price or 0.0)
    if not avg_by_date:
        if lot_avg <= 0:
            return None, start_dt
        avg_by_date[start_dt] = lot_avg
    else:
        first_fill_dt = min(avg_by_date)
        if start_dt < first_fill_dt:
            avg_by_date[start_dt] = avg_by_date[first_fill_dt]

    sorted_events = sorted(avg_by_date.items(), key=lambda kv: kv[0])
    values: list[Optional[float]] = []
    ev_idx = 0
    curr_val: Optional[float] = None
    for bar_dt in dt_series:
        if pd.isna(bar_dt) or bar_dt < start_dt:
            values.append(None)
            continue
        while ev_idx < len(sorted_events) and sorted_events[ev_idx][0] <= bar_dt:
            curr_val = sorted_events[ev_idx][1]
            ev_idx += 1
        values.append(round(curr_val, 4) if curr_val is not None else None)

    # Pin the latest bar to lot.avg_price ONLY for minor rounding/fee differences (<= 1%)
    # so incomplete fill history never creates a fake vertical jump on the last bar (e.g. after a reverse sell).
    if (
        lot_avg > 0
        and values
        and values[-1] is not None
        and 1e-4 < abs(values[-1] - lot_avg) <= lot_avg * 0.01
    ):
        values[-1] = round(lot_avg, 4)

    series = pd.Series(values, index=dates.index, dtype="float64")
    if series.dropna().empty:
        return None, start_dt
    return series, start_dt


def _compute_fujimoto_dialog_context(
    services: AppServices,
    signal: Signal,
) -> Optional[Dict[str, Any]]:
    """
    Compute Fujimoto 1:2:6 current stage, technical entry/exit suggestions, and unit-based
    quantities for a Dashboard manual order dialog using cached OHLCV (0 extra KIS API calls).
    """
    if signal.algo_id not in FUJIMOTO_ALGO_IDS or not signal.lot_id:
        return None
    try:
        lots = services.sheet.load_lots()
    except Exception:
        return None
    lot = next((l for l in lots if l.lot_id == signal.lot_id), None)
    if lot is None or lot.qty <= 0:
        return None

    algo = default_registry.get(signal.algo_id)
    if algo is None:
        return None
    try:
        algo_cfgs = services.sheet.load_algorithm_configs()
        raw_params = dict(algo_cfgs.get(signal.algo_id, {}).get("params", {}) or {})
    except Exception:
        raw_params = {}
    eff_params = algo.merge_params(raw_params)

    state = lot.algo_state or {}
    curr_entry = int(state.get("entry_stage", 0) or 0)
    curr_exit = int(state.get("exit_stage", 0) or 0)

    entry_sig: Optional[Signal] = None
    exit_sig: Optional[Signal] = None
    try:
        df = services.data_provider.get_daily_ohlcv(
            lot.symbol,
            market=lot.market,
            lookback_days=CHART_LOOKBACK_DAYS,
            include_live_quote=False,
        )
    except Exception:
        df = None

    if df is not None and not df.empty:
        work_df = df.copy()
        ref_px = float(signal.price or 0.0)
        if ref_px > 0 and "close" in work_df.columns:
            try:
                stitched = services.data_provider.stitch_live_quote_if_applicable(
                    work_df,
                    {"price": ref_px},
                    market=lot.market,
                )
                work_df = stitched
            except Exception:
                pass
        # Skip lazy 3증 web scraping inside dialog; reflect technical condition immediately.
        tech_params = {**eff_params, "require_three_up": False}
        try:
            if curr_exit == 0 and curr_entry < 3:
                entry_sig = algo.evaluate_entry(lot.symbol, work_df, params=tech_params, extra={"existing_lot": lot})
        except Exception:
            entry_sig = None
        try:
            exit_sig = algo.evaluate_exit(lot, work_df, params=eff_params)
        except Exception:
            exit_sig = None

    budget_key = "total_budget_krw" if lot.market.upper() == "KR" else "total_budget_usd"
    total_budget = float(eff_params.get(budget_key, 1_800_000.0 if lot.market.upper() == "KR" else 1_800.0))
    unit_budget = total_budget / 9.0
    units_map = {1: 1.0, 2: 2.0, 3: 6.0}
    ref_px = float(signal.price or lot.avg_price or 0.0)
    next_entry_qty: Optional[int] = None
    if curr_exit == 0 and curr_entry < 3 and ref_px > 0:
        units = units_map.get(curr_entry + 1, 1.0)
        stage_budget = unit_budget * units
        next_entry_qty = max(1, int(stage_budget // ref_px)) if stage_budget >= ref_px else 1

    # Map held position to cumulative 1:2:6 slices (same convention as KRFujimoto126Algorithm.evaluate_exit)
    held_qty = int(lot.qty)
    sell_qty_map: Dict[int, int] = {3: held_qty}
    for s in (1, 2):
        if s <= curr_exit:
            continue
        if curr_entry <= 1:
            ratio = 1.0
        elif curr_entry == 2:
            ratio = (1.0 / 3.0) if s == 1 else 1.0
        elif s == 2:
            ratio = (3.0 / 9.0) if curr_exit == 0 else (2.0 / 8.0)
        else:
            ratio = 1.0 / 9.0
        q = int(round(held_qty * ratio))
        sell_qty_map[s] = held_qty if (ratio >= 1.0 or q < 1) else min(held_qty, q)

    return {
        "lot": lot,
        "curr_entry": curr_entry,
        "curr_exit": curr_exit,
        "entry_sig": entry_sig,
        "exit_sig": exit_sig,
        "next_entry_qty": next_entry_qty,
        "units_map": units_map,
        "sell_qty_map": sell_qty_map,
    }


def _build_price_chart(
    df: pd.DataFrame,
    signal: Signal,
    order_price: Optional[float],
    avg_price: Optional[float],
    infinite_lot: Optional[Lot] = None,
    infinite_fills: Sequence[Any] = (),
) -> go.Figure:
    meta = signal.metadata or {}
    is_monthly = signal.algo_id in MONTHLY_TREND_ALGO_IDS
    show_fujimoto = signal.algo_id in FUJIMOTO_ALGO_IDS
    cup_pat = meta.get("cup_pattern") if signal.algo_id in CUP_AND_HANDLE_ALGO_IDS else None
    smc_pat = meta.get("smc_pattern") if signal.algo_id in SMC_ALGO_IDS else None

    if is_monthly:
        sma_period = int(meta.get("monthly_sma_period", 10) or 10)
        monthly = resample_to_monthly(df)
        monthly["date"] = pd.to_datetime(monthly["date"].astype(str).str[:10], errors="coerce")
        monthly = monthly.dropna(subset=["date"]).sort_values("date")
        # Anchor month-end bars (e.g. 2026-12-31) to month-start (2026-12-01) so Plotly
        # doesn't place the next month's tick label (e.g. Jan 2027) right under the current month bar.
        monthly["date"] = monthly["date"].dt.to_period("M").dt.to_timestamp()
        monthly["monthly_sma"] = monthly["close"].rolling(window=sma_period).mean()
        data = monthly.tail(MONTHLY_CHART_BARS)
    else:
        sma_period = 10
        ind_df = calculate_technical_indicators(df, min_bars=5) if show_fujimoto else None
        if ind_df is not None and not ind_df.empty:
            data = ind_df.copy()
            data["date"] = pd.to_datetime(data["date"].astype(str).str[:10], errors="coerce")
            data = data.dropna(subset=["date"]).sort_values("date")
        else:
            show_fujimoto = False
            data = df.copy()
            data["date"] = pd.to_datetime(data["date"].astype(str).str[:10], errors="coerce")
            data = data.dropna(subset=["date"]).sort_values("date")
            data["ma20"] = data["close"].rolling(20).mean()
            data["ma60"] = data["close"].rolling(60).mean()

        if isinstance(cup_pat, dict) and cup_pat.get("p1_date"):
            p1_dt = pd.to_datetime(cup_pat["p1_date"], errors="coerce")
            if pd.notna(p1_dt):
                # Ensure the full cup (plus a small left margin) is visible
                min_dt = p1_dt - pd.Timedelta(days=20)
                tail_df = data.tail(CHART_BARS)
                if not tail_df.empty and tail_df["date"].iloc[0] > min_dt:
                    data = data[data["date"] >= min_dt]
                else:
                    data = tail_df
            else:
                data = data.tail(CHART_BARS)
        elif signal.algo_id == "us_infinite_buying" and infinite_lot is not None and infinite_lot.buy_date:
            inf_start_dt = pd.to_datetime(str(infinite_lot.buy_date)[:10], errors="coerce")
            if pd.notna(inf_start_dt):
                min_dt = inf_start_dt - pd.Timedelta(days=5)
                sliced = data[data["date"] >= min_dt]
                data = sliced if not sliced.empty else data.tail(CHART_BARS)
            else:
                data = data.tail(CHART_BARS)
        else:
            data = data.tail(CHART_BARS)

    if show_fujimoto:
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            row_heights=[0.56, 0.16, 0.28],
            vertical_spacing=0.03,
        )
    else:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)

    if show_fujimoto:
        # Shaded Ichimoku Cloud behind candlesticks
        fig.add_trace(
            go.Scatter(
                x=data["date"],
                y=data["cloud_top"],
                name="구름상단",
                line=dict(color="rgba(59, 130, 246, 0.55)", width=1.0, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=data["date"],
                y=data["cloud_bottom"],
                name="구름하단",
                line=dict(color="rgba(239, 68, 68, 0.55)", width=1.0, dash="dot"),
                fill="tonexty",
                fillcolor="rgba(148, 163, 184, 0.22)",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=data["date"],
                y=data["tenkan_sen"],
                name="전환선",
                line=dict(color="#14b8a6", width=1.1, dash="dash"),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Candlestick(
            x=data["date"],
            open=data["open"],
            high=data["high"],
            low=data["low"],
            close=data["close"],
            name="월봉" if is_monthly else "일봉",
            # Korean convention: up = red, down = blue
            increasing_line_color="#d6334c",
            increasing_fillcolor="#d6334c",
            decreasing_line_color="#2f6fdb",
            decreasing_fillcolor="#2f6fdb",
        ),
        row=1,
        col=1,
    )

    if is_monthly:
        fig.add_trace(
            go.Scatter(
                x=data["date"],
                y=data["monthly_sma"],
                name=f"월봉 SMA({sma_period})",
                line=dict(color="#e8a33d", width=2.0),
            ),
            row=1,
            col=1,
        )
    elif signal.algo_id != "us_infinite_buying":
        # Infinite buying focuses on held-stock average cost progression rather than price MAs
        fig.add_trace(go.Scatter(x=data["date"], y=data["ma20"], name="MA20", line=dict(color="#e8a33d", width=1.4)), row=1, col=1)
        fig.add_trace(go.Scatter(x=data["date"], y=data["ma60"], name="MA60", line=dict(color="#8a63d2", width=1.4)), row=1, col=1)

    if signal.algo_id == "us_infinite_buying" and infinite_lot is not None:
        avg_series, inf_start_dt = build_infinite_avg_price_series(data["date"], infinite_lot, infinite_fills)
        if avg_series is not None:
            fig.add_trace(
                go.Scatter(
                    x=data["date"],
                    y=avg_series,
                    name="보유 평단가 추이",
                    mode="lines",
                    line=dict(color="#f97316", width=2.4, shape="hv"),
                ),
                row=1,
                col=1,
            )
            if inf_start_dt is not None and not data.empty and data["date"].iloc[0] <= inf_start_dt <= data["date"].iloc[-1]:
                fig.add_vline(
                    x=inf_start_dt.timestamp() * 1000,
                    line=dict(color="#f97316", width=1.1, dash="dot"),
                    annotation_text=f"시작 {inf_start_dt.strftime('%Y-%m-%d')}",
                    annotation_position="top right",
                    annotation_font_color="#f97316",
                    row=1,
                    col=1,
                )

    # Cup & Handle pattern overlay (cup zone, handle zone, key contour points, pivot line)
    if isinstance(cup_pat, dict) and cup_pat.get("p1_date") and cup_pat.get("p2_date"):
        p1_dt = pd.to_datetime(cup_pat["p1_date"], errors="coerce")
        p2_dt = pd.to_datetime(cup_pat["p2_date"], errors="coerce")
        cup_low_dt = pd.to_datetime(cup_pat.get("cup_low_date"), errors="coerce")
        handle_low_dt = pd.to_datetime(cup_pat.get("handle_low_date"), errors="coerce")
        # handle_end_date marks the handle's last bar; older persisted lots only carry breakout_date.
        handle_end_dt = pd.to_datetime(
            cup_pat.get("handle_end_date") or cup_pat.get("breakout_date"), errors="coerce"
        )

        if pd.notna(p1_dt) and pd.notna(p2_dt):
            cup_depth_lbl = f"컵 (-{cup_pat.get('cup_depth_pct')}%)" if cup_pat.get("cup_depth_pct") is not None else "컵(Cup)"
            fig.add_vrect(
                x0=p1_dt,
                x1=p2_dt,
                fillcolor="rgba(59, 130, 246, 0.10)",
                line_width=0,
                annotation_text=cup_depth_lbl,
                annotation_position="top left",
                annotation_font_color="#2563eb",
                row=1,
                col=1,
            )
        if pd.notna(p2_dt) and pd.notna(handle_end_dt) and handle_end_dt > p2_dt:
            fig.add_vrect(
                x0=p2_dt,
                x1=handle_end_dt,
                fillcolor="rgba(245, 158, 11, 0.14)",
                line_width=0,
                annotation_text="핸들",
                annotation_position="top left",
                annotation_font_color="#d97706",
                row=1,
                col=1,
            )

        contour_pts = [
            (p1_dt, cup_pat.get("p1_price"), "좌측고점"),
            (cup_low_dt, cup_pat.get("cup_low_price"), "컵바닥"),
            (p2_dt, cup_pat.get("p2_price"), "우측고점"),
            (handle_low_dt, cup_pat.get("handle_low_price"), "핸들저점"),
        ]
        valid_pts = [(dt, float(pr), lbl) for dt, pr, lbl in contour_pts if pd.notna(dt) and pr is not None]
        if len(valid_pts) >= 3:
            fig.add_trace(
                go.Scatter(
                    x=[pt[0] for pt in valid_pts],
                    y=[pt[1] for pt in valid_pts],
                    text=[pt[2] for pt in valid_pts],
                    textposition="top center",
                    mode="lines+markers+text",
                    name="컵앤핸들 패턴",
                    line=dict(color="#0ea5e9", width=2.0, dash="dash"),
                    marker=dict(size=7, color="#0ea5e9"),
                ),
                row=1,
                col=1,
            )

    if isinstance(smc_pat, dict) and smc_pat.get("sweep_date") and smc_pat.get("choch_date"):
        from ui.components.screening_report import _add_smc_chart_overlay

        _add_smc_chart_overlay(fig, data, smc_pat, signal.market.value, draw_price_lines=False)

    vol_colors = ["#d6334c" if c >= o else "#2f6fdb" for o, c in zip(data["open"], data["close"])]
    fig.add_trace(go.Bar(x=data["date"], y=data["volume"], name="거래량", marker_color=vol_colors, opacity=0.6, showlegend=False), row=2, col=1)

    if show_fujimoto:
        hist_colors = ["#d6334c" if v >= 0 else "#2f6fdb" for v in data["macd_hist"]]
        fig.add_trace(
            go.Bar(x=data["date"], y=data["macd_hist"], name="MACD Hist", marker_color=hist_colors, opacity=0.65),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=data["date"], y=data["macd_line"], name="MACD", line=dict(color="#e8a33d", width=1.5)),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=data["date"], y=data["macd_signal"], name="Signal", line=dict(color="#8a63d2", width=1.4)),
            row=3,
            col=1,
        )
        fig.add_hline(y=0.0, line=dict(color="#9ca3af", width=1.0, dash="dot"), row=3, col=1)
        fig.update_yaxes(title_text="MACD", row=3, col=1)

    def _hline(y: Optional[float], label: str, color: str, dash: str) -> None:
        if y is None or not (isinstance(y, (int, float)) and y > 0 and math.isfinite(y)):
            return
        fig.add_hline(
            y=float(y),
            line=dict(color=color, width=1.3, dash=dash),
            annotation_text=f"{label} {y:,.2f}" if signal.market.value == "US" else f"{label} {y:,.0f}",
            annotation_position="top left",
            annotation_font_color=color,
            row=1,
            col=1,
        )

    is_infinite = signal.algo_id == "us_infinite_buying"
    action_color = "#1a9e5c" if signal.action == SignalAction.BUY else "#d6334c"
    _hline(order_price, "주문가", action_color, "solid")
    _hline(avg_price, "보유 평단가" if is_infinite else "평단가", "#6b7280", "dot")
    _hline(meta.get("pivot_price"), "피봇선", "#0ea5e9", "dashdot")
    _hline(meta.get("target_price"), "목표가", "#1a9e5c", "dash")
    if is_infinite:
        _hline(meta.get("star_point"), "별지점", "#a855f7", "dashdot")
        _hline(meta.get("base_price"), "리버스 기준가(5일평균)", "#0ea5e9", "dashdot")
        _hline(meta.get("recovery_price"), "일반모드 복귀가", "#14b8a6", "dot")
    # Infinite Buying has no stop-loss rule of its own: the line is the global hard stop
    _hline(meta.get("stop_loss_price"), "전역손절(전략 외)" if is_infinite else "손절가", "#d6334c", "dash")

    fig.update_layout(
        height=560 if show_fujimoto else 420,
        margin=dict(l=8, r=8, t=24, b=8),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        hovermode="x unified",
    )
    if not is_monthly:
        # Hide weekends on daily charts (month-ends can fall on Sat/Sun so skip for monthly charts)
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    else:
        fig.update_xaxes(tickformat="%b %Y", hoverformat="%Y-%m")
    return fig


def _format_streak_badge(streak: int) -> str:
    if streak > 0:
        return f"🟢 {streak}일 연속 순매수"
    if streak < 0:
        return f"🔴 {abs(streak)}일 연속 순매도"
    return "⚪ 보합 (0주)"


def _format_signed_qty(qty: int) -> str:
    if qty > 0:
        return f"+{qty:,}주"
    if qty < 0:
        return f"{qty:,}주"
    return "0주"


def _render_kr_fundamental_supply_expander(services: AppServices, symbol: str) -> None:
    """Collapsible KR fundamental (ROE/부채비율/영업이익률/PBR/배당수익률/분기 YoY) & investor supply panel."""
    exp = st.expander("펀더멘털 · 수급 상세 (네이버 금융)", icon=":material/analytics:", expanded=False, on_change="rerun")
    if not exp.open:
        return
    with exp:
        provider = getattr(services.data_provider, "fundamental_provider", None)
        if not hasattr(provider, "get_order_insight"):
            provider = NaverFundamentalProvider()
        try:
            insight: Optional[KrOrderInsight] = provider.get_order_insight(symbol)
        except Exception as exc:
            st.caption(f"네이버 금융 상세 정보를 불러오지 못했습니다: {exc}")
            return

        if insight is None:
            st.caption("네이버 금융 상세 정보를 조회할 수 없습니다.")
            return

        # 1. Fundamental ratios
        has_any_ratio = any(
            v is not None for v in (insight.roe, insight.debt_ratio, insight.op_margin, insight.pbr, insight.dividend_yield)
        )
        st.markdown("**1. 펀더멘털 지표**")
        if has_any_ratio:
            cols = st.columns(5)
            cols[0].metric("ROE", f"{insight.roe:.2f}%" if insight.roe is not None else "-")
            cols[1].metric("부채비율", f"{insight.debt_ratio:.1f}%" if insight.debt_ratio is not None else "-")
            cols[2].metric("영업이익률", f"{insight.op_margin:.2f}%" if insight.op_margin is not None else "-")
            cols[3].metric("PBR", f"{insight.pbr:.2f}배" if insight.pbr is not None else "-")
            cols[4].metric("배당수익률", f"{insight.dividend_yield:.2f}%" if insight.dividend_yield is not None else "-")
            meta_bits = []
            if insight.ratio_period:
                meta_bits.append(f"재무비율 기준: {insight.ratio_period} (확정)")
            if insight.dps is not None:
                meta_bits.append(f"주당배당금: {insight.dps:,.0f}원")
            if meta_bits:
                st.caption(" · ".join(meta_bits))
        else:
            st.caption("재무비율 데이터가 없습니다 (ETF 또는 미제공 종목).")

        # 2. Quarterly YoY growth
        if insight.quarter_yoy:
            st.markdown(f"**2. 분기 실적 YoY 성장 ({insight.prev_quarter_period} → {insight.quarter_period}, 억원)**")
            yoy_rows = [
                {
                    "항목": m.label,
                    insight.prev_quarter_period: f"{m.prev:,.0f}" if m.prev is not None else "-",
                    insight.quarter_period: f"{m.curr:,.0f}" if m.curr is not None else "-",
                    "YoY": m.status_text,
                }
                for m in insight.quarter_yoy
            ]
            st.dataframe(pd.DataFrame(yoy_rows), hide_index=True, width="stretch")
        elif has_any_ratio:
            st.caption("전년 동기 확정 분기 실적이 없어 YoY 비교를 생략했습니다.")

        # 3. Foreigner & institution supply/demand
        st.markdown("**3. 외국인 · 기관 수급 (최근 거래일 기준)**")
        if insight.recent_trends:
            c_for, c_org = st.columns(2)
            c_for.markdown(
                f"**외국인:** {_format_streak_badge(insight.foreigner_streak)}  \n"
                f"5일 누적: `{_format_signed_qty(insight.foreigner_5d_net)}` · 보유율: `{insight.foreigner_hold_ratio}`"
            )
            c_org.markdown(
                f"**기관:** {_format_streak_badge(insight.organ_streak)}  \n"
                f"5일 누적: `{_format_signed_qty(insight.organ_5d_net)}`"
            )
            trend_df = pd.DataFrame(
                [
                    {
                        "일자": r.bizdate,
                        "종가": r.close_price,
                        "외국인": _format_signed_qty(r.foreigner_net),
                        "기관": _format_signed_qty(r.organ_net),
                        "개인": _format_signed_qty(r.individual_net),
                        "외인보유율": r.foreigner_hold_ratio,
                    }
                    for r in insight.recent_trends
                ]
            )
            st.dataframe(trend_df, hide_index=True, width="stretch")
        else:
            st.caption("투자자별 매매동향 데이터가 없습니다.")


def _render_evidence_chart(services: AppServices, signal: Signal, order_price: Optional[float]) -> None:
    lot: Optional[Lot] = None
    all_lots = services.sheet.load_lots()
    if signal.lot_id:
        lot = next((l for l in all_lots if l.lot_id == signal.lot_id), None)
    if lot is None and signal.algo_id == "us_infinite_buying":
        lot = next(
            (
                l for l in all_lots
                if l.status == LotStatus.OPEN
                and l.qty > 0
                and l.algo_id == "us_infinite_buying"
                and l.symbol.strip().upper() == signal.symbol.strip().upper()
            ),
            None,
        )

    lookback = MONTHLY_CHART_LOOKBACK_DAYS if signal.algo_id in MONTHLY_TREND_ALGO_IDS else CHART_LOOKBACK_DAYS
    if signal.algo_id == "us_infinite_buying" and lot is not None and lot.buy_date:
        start_ts = pd.to_datetime(str(lot.buy_date)[:10], errors="coerce")
        if pd.notna(start_ts):
            days_since = (date.today() - start_ts.date()).days
            lookback = max(lookback, days_since + 30)

    try:
        df = services.data_provider.get_daily_ohlcv(
            signal.symbol,
            market=signal.market.value,
            lookback_days=lookback,
            include_live_quote=True,
        )
    except Exception as exc:  # chart is evidence only; never block the order flow
        st.caption(f"차트 데이터를 불러오지 못했습니다: {exc}")
        return
    if df is None or df.empty or not {"open", "high", "low", "close"}.issubset(df.columns):
        st.caption("차트 데이터가 없습니다.")
        return

    avg_price = float(lot.avg_price or 0) or None if lot is not None else None
    if avg_price is None:
        meta_avg = (signal.metadata or {}).get("avg_price")
        if isinstance(meta_avg, (int, float)) and meta_avg > 0:
            avg_price = float(meta_avg)

    infinite_fills: Sequence[Any] = ()
    if signal.algo_id == "us_infinite_buying" and lot is not None:
        period_rows: list[Dict[str, Any]] = []
        ccnl_rows: list[Dict[str, Any]] = []
        sheet_fills: Sequence[Fill] = ()
        kis_client = getattr(services, "kis", None)
        sym_u = signal.symbol.strip().upper()
        try:
            sheet_fills = services.sheet.load_fills()
        except Exception:
            sheet_fills = ()
        if kis_client is not None and hasattr(kis_client, "inquire_us_period_transactions"):
            try:
                start_ymd = str(lot.buy_date or "")[:10].replace("-", "")
                end_ymd = date.today().strftime("%Y%m%d")
                raw_period = kis_client.inquire_us_period_transactions(
                    symbol=sym_u, start_date=start_ymd, end_date=end_ymd
                )
                period_rows = [
                    r for r in (raw_period or [])
                    if int(r.get("filled_qty", 0) or 0) > 0 and float(r.get("avg_price", 0.0) or 0.0) > 0.0
                ]
            except Exception:
                period_rows = []
        if not period_rows and kis_client is not None and hasattr(kis_client, "inquire_ccnl"):
            try:
                raw_ccnl = kis_client.inquire_ccnl(market=signal.market.value, lookback_days=max(30, lookback))
                ccnl_rows = [
                    r for r in (raw_ccnl or [])
                    if str(r.get("symbol", "") or "").strip().upper() == sym_u
                    and int(r.get("filled_qty", 0) or 0) > 0
                    and float(r.get("avg_price", 0.0) or 0.0) > 0.0
                ]
            except Exception:
                ccnl_rows = []
        infinite_fills = _select_infinite_fills(
            lot=lot,
            period_rows=period_rows,
            ccnl_rows=ccnl_rows,
            sheet_fills=sheet_fills,
        )

    st.plotly_chart(
        _build_price_chart(
            df,
            signal,
            order_price,
            avg_price,
            infinite_lot=lot if signal.algo_id == "us_infinite_buying" else None,
            infinite_fills=infinite_fills,
        ),
        config={"displayModeBar": False},
    )


def build_lot_order_signal(
    lot: Lot,
    metrics: LotMetrics,
    current_price: Optional[float],
    algo_configs: Dict[str, Dict[str, Any]],
    global_hard_stop_loss_pct: float = -0.15,
) -> Signal:
    """Build an initial order Signal for an OPEN lot from the Dashboard (defaults to SELL full qty)."""
    market_str = lot.market.upper()
    market_enum = Market.US if market_str == "US" else Market.KR
    avg_price = (
        float(lot.avg_price or metrics.avg_price or 0.0)
        if lot.algo_id == "us_infinite_buying"
        else float(metrics.avg_price or lot.avg_price or 0.0)
    )
    raw_price = float(current_price) if (current_price is not None and current_price > 0) else avg_price
    ref_price = round_to_tick(raw_price, market_str) if raw_price > 0 else 0.0

    algo_id = lot.algo_id
    algo = default_registry.get(algo_id)
    raw_params = algo_configs.get(algo_id, {}).get("params", {})
    p = algo.merge_params(raw_params) if algo is not None else {}
    state = lot.algo_state or {}
    meta: Dict[str, Any] = {}
    if avg_price > 0:
        meta["avg_price"] = avg_price

    if avg_price > 0:
        if algo_id in MONTHLY_TREND_ALGO_IDS:
            tp_rate = float(p.get("target_profit_rate", 0.20))
            sl_rate = float(p.get("stop_loss_rate", -0.07))
            meta["monthly_sma_period"] = int(p.get("monthly_sma_period", 10))
            meta["target_price"] = round_to_tick(avg_price * (1.0 + tp_rate), market_str)
            meta["stop_loss_price"] = round_to_tick(avg_price * (1.0 + sl_rate), market_str)
        elif algo_id in CUP_AND_HANDLE_ALGO_IDS:
            tp_rate = float(p.get("target_profit_rate", 0.10))
            sl_rate = float(p.get("stop_loss_rate", -0.05))
            custom_tp = float(state.get("target_price", 0.0) or 0.0)
            custom_sl = float(state.get("stop_loss_price", 0.0) or 0.0)
            meta["target_price"] = custom_tp if custom_tp > 0 else round_to_tick(avg_price * (1.0 + tp_rate), market_str)
            meta["stop_loss_price"] = custom_sl if custom_sl > 0 else round_to_tick(avg_price * (1.0 + sl_rate), market_str)
            if state.get("pivot_price"):
                meta["pivot_price"] = float(state["pivot_price"])
            if isinstance(state.get("cup_pattern"), dict):
                meta["cup_pattern"] = state["cup_pattern"]
        elif algo_id in SMC_ALGO_IDS:
            tp_rate = float(p.get("target_profit_rate", 0.10))
            sl_rate = float(p.get("stop_loss_rate", -0.05))
            custom_tp = float(state.get("target_price", 0.0) or 0.0)
            custom_sl = float(state.get("stop_loss_price", 0.0) or 0.0)
            meta["target_price"] = custom_tp if custom_tp > 0 else round_to_tick(avg_price * (1.0 + tp_rate), market_str)
            meta["stop_loss_price"] = custom_sl if custom_sl > 0 else round_to_tick(avg_price * (1.0 + sl_rate), market_str)
            if isinstance(state.get("smc_pattern"), dict):
                meta["smc_pattern"] = state["smc_pattern"]
        elif algo_id in FUJIMOTO_ALGO_IDS:
            sl_rate = float(p.get("stop_loss_rate", -0.05))
            meta["stop_loss_price"] = round_to_tick(avg_price * (1.0 + sl_rate), market_str)
        elif algo_id == "us_infinite_buying":
            from core.algorithms.us_infinite_buying import USInfiniteBuyingAlgorithm

            eff_roi = USInfiniteBuyingAlgorithm.resolve_target_roi(lot.symbol, state=state, params=raw_params)
            meta["target_price"] = round(avg_price * (1.0 + eff_roi), 2)
            if global_hard_stop_loss_pct < 0:
                meta["stop_loss_price"] = round(avg_price * (1.0 + float(global_hard_stop_loss_pct)), 2)
        elif global_hard_stop_loss_pct < 0:
            meta["stop_loss_price"] = round_to_tick(avg_price * (1.0 + float(global_hard_stop_loss_pct)), market_str)

    conditions: list[Condition] = []
    for raw in lot.entry_conditions or []:
        if isinstance(raw, dict) and {"name", "value", "threshold", "op", "passed", "desc"}.issubset(raw.keys()):
            conditions.append(
                Condition(
                    name=str(raw["name"]),
                    value=raw["value"],
                    threshold=raw["threshold"],
                    op=str(raw["op"]),
                    passed=bool(raw["passed"]),
                    desc=str(raw["desc"]),
                )
            )

    return Signal(
        action=SignalAction.SELL,
        algo_id=lot.algo_id,
        algo_version=lot.algo_version,
        symbol=lot.symbol,
        market=market_enum,
        price_type=PriceType.LIMIT,
        price=ref_price,
        qty=int(metrics.remaining_qty),
        conditions=conditions,
        reason_text=f"대시보드 보유 건 직접 주문 (보유 {metrics.remaining_qty:,}주 · 평단 {avg_price:,.2f})",
        lot_id=lot.lot_id,
        metadata=meta,
    )


def render_order_confirmation_body(
    services: AppServices,
    signal: Signal,
    *,
    allow_action_switch: bool = False,
    max_sell_qty: Optional[int] = None,
    show_evidence_chart: bool = True,
    on_cancel: Optional[Callable[[], None]] = None,
    on_complete: Optional[Callable[[Any], None]] = None,
    key_prefix: str = "",
) -> None:
    market = signal.market.value
    is_kr = market == "KR"
    orig_signal = signal
    orig_allow_switch = allow_action_switch
    base_k = f"{key_prefix}{_signal_key(signal)}" if key_prefix else _signal_key(signal)
    k = base_k
    price_fmt = "{:,.0f}" if is_kr else "{:,.2f}"

    # --- US Infinite Buying: status panel + today's recommended order set (pick one or enter manually) ---
    inf_ctx: Optional[InfiniteOrderContext] = load_infinite_context(services, signal) if signal.algo_id == INFINITE_ALGO_ID else None
    selected_rec: Optional[Signal] = None
    pick_key = f"inf_pick_{base_k}"
    if inf_ctx is not None:
        render_status_panel(inf_ctx.rt)
        recs = inf_ctx.recommendations
        options: list[int] = list(range(len(recs)))
        if allow_action_switch:
            options.append(-1)  # 직접 입력 (dashboard holdings only)
        if not options:
            # Recommendation card opened but today's set could not be regenerated: keep the card's own order
            options = [-2]
        if len(options) > 1:
            default_idx = 0
            if not allow_action_switch:
                kind = str((signal.metadata or {}).get("v4_kind", "") or "")
                same = [i for i, r in enumerate(recs) if r.action == signal.action and (r.metadata or {}).get("v4_kind") == kind]
                default_idx = options.index(same[0]) if same else 0
            choice = st.selectbox(
                "주문 선택",
                options=options,
                index=default_idx,
                format_func=lambda i: "✏️ 직접 입력 (추천 외 수동 주문)" if i < 0 else (
                    f"{'🟢' if recs[i].action == SignalAction.BUY else '🔴'} 추천 {i + 1}. {v4_kind_label(recs[i])}"
                    f" · {recs[i].price_type.value} ${float(recs[i].price or 0):,.2f} × {int(recs[i].qty or 0):,}주"
                ),
                key=pick_key,
            )
        else:
            choice = options[0]
        render_recommendation_table(inf_ctx, choice if choice >= 0 else None)
        if choice == -2:
            selected_rec = orig_signal
        elif choice >= 0:
            selected_rec = recs[choice]
            signal = dataclasses.replace(selected_rec, lot_id=selected_rec.lot_id or signal.lot_id)
            allow_action_switch = False
            held_qty = int(inf_ctx.rt.get("total_qty", 0) or 0)
            max_sell_qty = held_qty if (selected_rec.action == SignalAction.SELL and held_qty > 0) else None
            k = f"{base_k}_r{choice}_{(selected_rec.metadata or {}).get('v4_kind', '')}"
        else:
            signal = orig_signal
            allow_action_switch = orig_allow_switch
            k = f"{base_k}_manual"
        st.divider()

    action_key = f"action_{k}"
    if allow_action_switch:
        action: SignalAction = st.radio(
            "주문 구분",
            options=[SignalAction.SELL, SignalAction.BUY],
            index=0 if signal.action == SignalAction.SELL else 1,
            format_func=lambda a: "🔴 매도" if a == SignalAction.SELL else "🟢 추가 매수",
            horizontal=True,
            key=action_key,
        )
    else:
        action = signal.action

    is_buy = action == SignalAction.BUY
    active_signal = dataclasses.replace(signal, action=action)

    mode_text = "🟢 모의투자" if services.ctx.is_mock else "🔴 실전투자 (실제 자금 체결)"
    symbol_display = services.data_provider.format_symbol_display(signal.symbol, market)
    action_text = "🟢 매수" if is_buy else "🔴 매도"
    st.markdown(f"**{action_text} · {symbol_display}** ({market}) · 계좌 모드: {mode_text}")
    st.caption(f"담당 알고리즘 `{signal.algo_id}` (v{signal.algo_version}) · 판단 사유: {signal.reason_text}")

    # --- Order type & price ---
    # Fujimoto 1:2:6 dashboard context (stage display, condition check, qty suggestions; 0 extra KIS calls)
    fuj_ctx = _compute_fujimoto_dialog_context(services, signal) if allow_action_switch else None
    fuj_selected_entry_stage: Optional[int] = None
    fuj_selected_exit_stage: Optional[int] = None
    fuj_buy_stage_key = f"fuj_buy_stage_{k}"
    fuj_sell_stage_key = f"fuj_sell_stage_{k}"
    fuj_buy_prev_key = f"fuj_buy_prev_{k}"
    fuj_sell_prev_key = f"fuj_sell_prev_{k}"
    if fuj_ctx is not None:
        ce = int(fuj_ctx["curr_entry"])
        cx = int(fuj_ctx["curr_exit"])
        esig = fuj_ctx["entry_sig"]
        xsig = fuj_ctx["exit_sig"]
        status_parts = [f"현재 단계: **매수 {ce}/3 · 청산 {cx}/3**"]
        if esig is not None and is_buy:
            status_parts.append(f"✅ **{ce + 1}단계 추가매수 기술 조건 충족**")
        elif xsig is not None and not is_buy:
            status_parts.append(f"🔴 **{xsig.reason_text}**")
        else:
            status_parts.append("ℹ️ 현재 조건 미충족 (수동 선택 가능)")
        st.caption("🪜 " + " · ".join(status_parts))

    # Sync with live phase on every render (fixes stale phase after X/ESC close),
    # while blocking order submission on the exact rerun where a phase transition occurs
    # so a boundary crossing never silently submits a different order type.
    is_infinite_algo = signal.algo_id == INFINITE_ALGO_ID
    is_live_mock_kis = services.ctx.is_mock and not isinstance(services.kis, MockKISClient)
    us_daytime_allowed = (not is_kr) and (not is_infinite_algo) and (not is_live_mock_kis)
    if is_kr:
        live_phase = kr_after_hours_phase()
    elif us_daytime_allowed:
        live_phase = us_daytime_phase()
    else:
        live_phase = None
    phase_key = f"ah_phase_{k}"
    ptype_key = f"ptype_{k}_{action.value}"
    phase_switched = False
    if phase_key not in st.session_state:
        st.session_state[phase_key] = live_phase
    elif st.session_state[phase_key] != live_phase:
        st.session_state[phase_key] = live_phase
        for side_name in ("BUY", "SELL"):
            st.session_state.pop(f"ptype_{k}_{side_name}", None)
        phase_switched = True

    opened_phase = st.session_state[phase_key]
    supported = get_supported_price_types(
        market,
        action.value,
        kr_after_hours=opened_phase if is_kr else None,
        us_daytime=opened_phase if us_daytime_allowed else None,
    )
    if phase_switched:
        st.warning("🕒 장 운영 시간대가 변경되어 주문유형을 현재 시간대에 맞게 갱신했습니다. 확인 후 다시 주문해 주세요.")
    if opened_phase is not None:
        default_type = supported[0]
        if is_kr:
            st.caption("🕒 현재 국내 장마감 이후 시간외/애프터마켓 시간입니다 (15:40~16:00 장후시간외종가 · 16:00~20:00 KRX 애프터마켓).")
        else:
            st.caption("🕒 현재 미국 주간거래 시간입니다 (KST 10:00~18:00 · 서머타임 09:00~17:00). 주간거래 지정가 주문으로 접수됩니다.")
    else:
        default_type = signal.price_type if signal.price_type in supported else supported[0]
        if (not is_kr) and (not is_infinite_algo) and is_live_mock_kis and us_daytime_phase() == "DAYTIME":
            st.caption("ℹ️ 현재 미국 주간거래 시간이나 KIS 모의투자 계좌는 주간거래를 지원하지 않아 일반 미국 주문 유형으로 표시됩니다.")
    base_price = float(signal.price or 0.0)
    price_key = f"price_{k}"
    qty_key = f"qty_{k}_{action.value}"
    amt_key = f"amt_{k}_{action.value}"

    def _ref_price() -> float:
        """Current unit price from widget state (callbacks run before the script, so never use closures)."""
        ptype = st.session_state.get(ptype_key, default_type)
        if ptype.requires_price:
            p = round_to_tick(float(st.session_state.get(price_key, base_price) or 0.0), market)
            return p if p > 0 else base_price
        return base_price

    def _on_qty_change() -> None:
        if qty_key not in st.session_state:
            return
        st.session_state[amt_key] = float(st.session_state[qty_key] * _ref_price())

    def _on_amt_change() -> None:
        if amt_key not in st.session_state:
            return
        p = _ref_price()
        st.session_state[qty_key] = int(st.session_state[amt_key] // p) if p > 0 else 0

    c_type, c_price = st.columns(2)
    price_type: PriceType = c_type.selectbox(
        "주문 유형",
        options=supported,
        index=supported.index(default_type),
        format_func=lambda p: p.value,
        key=ptype_key,
        on_change=_on_qty_change if is_buy else None,
        help="\n".join(f"- **{p.value}**: {PRICE_TYPE_HELP[p]}" for p in supported),
    )

    if price_type.requires_price:
        unit_price = c_price.number_input(
            "주문 단가",
            min_value=0.0,
            value=base_price,
            step=float(kr_tick_size(base_price)) if is_kr else 0.01,
            format="%.0f" if is_kr else "%.2f",
            key=price_key,
            on_change=_on_qty_change if is_buy else None,
        )
        sent_price = round_to_tick(unit_price, market)
        if is_kr and sent_price != unit_price:
            c_price.caption(f"호가단위 적용 → {sent_price:,.0f}원")
    else:
        sent_price = base_price
        c_price.metric("참고 가격 (체결가는 시장 결정)", price_fmt.format(base_price))
    st.caption(PRICE_TYPE_HELP[price_type])
    if services.ctx.is_mock and price_type in KR_AFTER_HOURS_PRICE_TYPES:
        st.caption("ℹ️ KIS 모의투자 계좌에서는 시간외/애프터마켓 주문이 제한될 수 있습니다(실전 계좌 지원).")
    elif services.ctx.is_mock and price_type in US_DAYTIME_PRICE_TYPES:
        st.caption("ℹ️ KIS 모의투자 계좌에서는 미국 주간거래 주문이 지원되지 않습니다(실전 계좌 전용).")

    # --- Quantity / amount ---
    ref_price = sent_price if sent_price > 0 else base_price
    if fuj_ctx is not None and is_buy and fuj_ctx["curr_exit"] == 0 and fuj_ctx["curr_entry"] < 3:
        ce = int(fuj_ctx["curr_entry"])
        nxt_e = ce + 1
        units_val = int(fuj_ctx["units_map"].get(nxt_e, 1))
        sugg_buy_q = fuj_ctx["next_entry_qty"]
        buy_opts: List[Optional[int]] = [None, nxt_e]
        buy_default_idx = 1 if fuj_ctx["entry_sig"] is not None else 0
        fuj_selected_entry_stage = st.selectbox(
            "매수 단계 반영",
            options=buy_opts,
            index=buy_default_idx,
            format_func=lambda v: (
                f"현재 단계 유지 ({ce}단계 · 수량/평단만 합산)"
                if v is None
                else f"{v}단계로 반영 ({units_val}/9 유닛" + (f" · 제안 {sugg_buy_q:,}주)" if sugg_buy_q else ")")
            ),
            key=fuj_buy_stage_key,
        )
        prev_choice = st.session_state.get(fuj_buy_prev_key, "__init__")
        if prev_choice != fuj_selected_entry_stage:
            st.session_state[fuj_buy_prev_key] = fuj_selected_entry_stage
            if fuj_selected_entry_stage is not None and sugg_buy_q is not None:
                st.session_state[qty_key] = int(sugg_buy_q)
                st.session_state[amt_key] = float(int(sugg_buy_q) * ref_price)

    if fuj_ctx is not None and (not is_buy) and max_sell_qty is not None:
        cx = int(fuj_ctx["curr_exit"])
        max_q_avail = max(0, int(max_sell_qty))
        sell_map: Dict[int, int] = fuj_ctx["sell_qty_map"]
        sell_opts: List[Optional[int]] = [None] + [s for s in (1, 2, 3) if s > cx]
        sugg_exit_stage = (
            int(fuj_ctx["exit_sig"].metadata.get("next_exit_stage", 0) or 0)
            if fuj_ctx["exit_sig"] is not None
            else 0
        )
        sell_default_idx = sell_opts.index(sugg_exit_stage) if sugg_exit_stage in sell_opts else 0
        fuj_selected_exit_stage = st.selectbox(
            "청산 차수 반영",
            options=sell_opts,
            index=sell_default_idx,
            format_func=lambda v: (
                "청산 차수 유지 (단순 일부 매도)"
                if v is None
                else (
                    f"3차 전량 청산 반영 (전량 {min(max_q_avail, sell_map.get(3, max_q_avail)):,}주)"
                    if v == 3
                    else f"{v}차 분할 청산 반영 ({1 if v == 1 else 2}/9 기준 · 제안 {min(max_q_avail, sell_map.get(v, max_q_avail)):,}주)"
                )
            ),
            key=fuj_sell_stage_key,
        )
        prev_sell_choice = st.session_state.get(fuj_sell_prev_key, "__init__")
        if prev_sell_choice != fuj_selected_exit_stage:
            st.session_state[fuj_sell_prev_key] = fuj_selected_exit_stage
            if fuj_selected_exit_stage is not None:
                sugg_sq = min(max_q_avail, int(sell_map.get(fuj_selected_exit_stage, max_q_avail)))
                st.session_state[qty_key] = sugg_sq

    if is_buy:
        if qty_key not in st.session_state or amt_key not in st.session_state:
            default_buy_qty = (
                int(st.session_state[qty_key])
                if qty_key in st.session_state
                else (1 if (allow_action_switch and signal.action == SignalAction.SELL) else int(signal.qty or 0))
            )
            st.session_state[qty_key] = default_buy_qty
            st.session_state[amt_key] = float(default_buy_qty * ref_price)
        elif phase_switched:
            # Keep buy amount input in sync when phase transition resets the order type / ref price
            st.session_state[amt_key] = float(int(st.session_state[qty_key]) * ref_price)

        c_qty, c_amt = st.columns(2)
        c_qty.number_input("주문 수량 (주)", min_value=0, step=1, key=qty_key, on_change=_on_qty_change)
        c_amt.number_input(
            f"주문 금액 ({'원' if is_kr else 'USD'})",
            min_value=0.0,
            step=10_000.0 if is_kr else 10.0,
            format="%.0f" if is_kr else "%.2f",
            key=amt_key,
            on_change=_on_amt_change,
            help="금액을 입력하면 단가 기준으로 매수 가능한 최대 수량이 자동 계산됩니다.",
        )
        qty = int(st.session_state[qty_key])
        if not allow_action_switch and int(signal.qty or 0) != qty:
            st.caption(f"알고리즘 제안 수량: {int(signal.qty or 0):,}주 → 변경: {qty:,}주")
    elif max_sell_qty is not None:
        max_q = max(0, int(max_sell_qty))
        default_sell_qty = min(int(signal.qty or max_q), max_q)
        c_qty, c_info = st.columns(2)
        qty = int(
            c_qty.number_input(
                "매도 수량 (주)",
                min_value=0,
                max_value=max_q,
                value=default_sell_qty,
                step=1,
                key=qty_key,
                help=f"보유 잔량({max_q:,}주) 범위 내에서 전량 또는 일부 매도 수량을 지정할 수 있습니다.",
            )
        )
        c_info.metric("보유 잔량", f"{max_q:,}주")
    else:
        qty = int(signal.qty or 0)
        st.metric("주문 수량", f"{qty:,}주")

    est_amount = qty * ref_price
    st.markdown(f"**예상 주문 금액:** {price_fmt.format(est_amount)} {'원' if is_kr else 'USD'}")

    # --- Infinite Buying: recommendation badge + expected T / cash after fill ---
    inf_order_meta: Dict[str, Any] = dict(active_signal.metadata or {})
    if inf_ctx is not None:
        if selected_rec is None and inf_ctx.rt["has_pos"]:
            # (b) Manual dashboard order: reflect into T (buy: amount / one-round, sell: proportional to held qty)
            inf_order_meta = {
                **inf_order_meta,
                **USInfiniteBuyingAlgorithm.manual_order_metadata(inf_ctx.rt, action.value, qty, ref_price),
            }
        projection = (
            USInfiniteBuyingAlgorithm.project_after_fill(inf_ctx.rt, action.value, qty, ref_price, inf_order_meta)
            if inf_ctx.rt["has_pos"] or is_buy
            else None
        )
        render_recommendation_badge(selected_rec, action, price_type, float(sent_price), qty, projection)

    # --- Evidence chart ---
    if show_evidence_chart:
        st.markdown("##### 📈 주문 근거 차트")
        chart_signal = active_signal
        if inf_ctx is not None:
            rt = inf_ctx.rt
            chart_meta = dict(active_signal.metadata or {})
            if rt["reverse"]:
                if rt.get("reverse_base_price") and not chart_meta.get("base_price"):
                    chart_meta["base_price"] = rt["reverse_base_price"]
                if rt.get("recovery_price"):
                    chart_meta["recovery_price"] = rt["recovery_price"]
            else:
                for key_name in ("star_point", "target_price"):
                    if rt.get(key_name):
                        chart_meta[key_name] = rt[key_name]
            chart_signal = dataclasses.replace(active_signal, metadata=chart_meta)
        _render_evidence_chart(services, chart_signal, sent_price if price_type.requires_price else None)
    if active_signal.conditions:
        with st.expander("판단 조건 상세 ⓘ", expanded=False):
            for c in active_signal.conditions:
                st.write(f"- {c.format_badge()} — {c.desc}")
    if is_kr:
        _render_kr_fundamental_supply_expander(services, signal.symbol)

    st.divider()
    live_kis_without_sheet = services.sheet.is_in_memory and not isinstance(services.kis, MockKISClient)
    if live_kis_without_sheet:
        st.error(
            "🚨 영구 Google Sheet(GCP 서비스 계정)가 연결되지 않은 메모리 백엔드 상태에서는 "
            "KIS 주문을 실행할 수 없습니다. Secrets 설정을 확인해 주세요."
        )

    def _clear_dialog_state() -> None:
        for key in (
            qty_key,
            amt_key,
            action_key,
            price_key,
            phase_key,
            pick_key,
            fuj_buy_stage_key,
            fuj_sell_stage_key,
            fuj_buy_prev_key,
            fuj_sell_prev_key,
            f"ptype_{k}_BUY",
            f"ptype_{k}_SELL",
        ):
            st.session_state.pop(key, None)
        # Infinite Buying: widget keys of every recommendation choice visited in this dialog share base_k
        for key in [s for s in st.session_state.keys() if isinstance(s, str) and f"{base_k}_" in s]:
            st.session_state.pop(key, None)

    c_cancel, c_ok = st.columns(2)
    if c_cancel.button("취소", key=f"cancel_{k}", width="stretch"):
        _clear_dialog_state()
        if on_cancel is not None:
            on_cancel()
        else:
            st.rerun()

    if c_ok.button(
        "확인 후 주문 실행",
        key=f"confirm_{k}",
        type="primary",
        width="stretch",
        disabled=qty <= 0 or live_kis_without_sheet,
    ):
        # Never execute on the exact rerun where a phase transition just happened
        if phase_switched:
            return
        if is_kr:
            phase_err = validate_price_type_for_phase(market, action.value, price_type, kr_after_hours=kr_after_hours_phase())
        elif us_daytime_allowed:
            phase_err = validate_price_type_for_phase(market, action.value, price_type, us_daytime=us_daytime_phase())
        else:
            phase_err = None
        if phase_err:
            st.session_state.pop(phase_key, None)
            for side_name in ("BUY", "SELL"):
                st.session_state.pop(f"ptype_{k}_{side_name}", None)
            st.error(phase_err)
            return

        reason = active_signal.reason_text
        if allow_action_switch:
            reason = "대시보드 보유종목 직접 매도" if action == SignalAction.SELL else "대시보드 보유종목 직접 추가매수"
        final_meta = dict(inf_order_meta if inf_ctx is not None else active_signal.metadata)
        if fuj_ctx is not None:
            if is_buy and fuj_selected_entry_stage is not None:
                final_meta["next_entry_stage"] = int(fuj_selected_entry_stage)
                reason = f"대시보드 후지모토 {int(fuj_selected_entry_stage)}단계 추가매수"
            elif (not is_buy) and fuj_selected_exit_stage is not None:
                final_meta["next_exit_stage"] = int(fuj_selected_exit_stage)
                reason = f"대시보드 후지모토 {int(fuj_selected_exit_stage)}차 분할매도"
        final_signal = dataclasses.replace(
            active_signal,
            qty=qty,
            price=float(sent_price),
            price_type=price_type,
            reason_text=reason,
            metadata=final_meta,
        )
        svc = OrderService(services.ctx, services.sheet, services.kis, notifier=services.notifier)
        outcome = svc.execute_signal(final_signal, user_confirmed=True)
        if not orig_allow_switch and (outcome.executed or outcome.decision in _CONSUMED_DECISIONS):
            _mark_signal_consumed(orig_signal)
        if outcome.executed:
            st.toast(f"✅ {outcome.message} (주문번호: {outcome.order_no})")
        else:
            st.toast(f"⚠️ [{outcome.decision}] {outcome.message}")
        _clear_dialog_state()
        if on_complete is not None:
            on_complete(outcome)
        st.rerun()


@st.dialog("주문 실행 확인", width="large")
def open_order_confirmation_dialog(
    services: AppServices,
    signal: Signal,
    *,
    allow_action_switch: bool = False,
    max_sell_qty: Optional[int] = None,
) -> None:
    render_order_confirmation_body(
        services,
        signal,
        allow_action_switch=allow_action_switch,
        max_sell_qty=max_sell_qty,
    )
