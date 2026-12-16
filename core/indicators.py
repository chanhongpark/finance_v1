"""
Technical indicators migrated from dalpan_kis/core/indicators.py.
Pure DataFrame transformations without global state.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lowercase: date, open, high, low, close, volume."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    out = df.copy()
    if "date" not in out.columns and "Date" not in out.columns:
        if isinstance(out.index, pd.DatetimeIndex):
            out = out.reset_index()
            out.rename(columns={out.columns[0]: "date"}, inplace=True)

    rename_map = {}
    for col in out.columns:
        low = str(col).strip().lower()
        if low in {"date", "open", "high", "low", "close", "volume"}:
            rename_map[col] = low
    out = out.rename(columns=rename_map)

    for col in ["open", "high", "low", "close", "volume"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "close" not in out.columns:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0].copy()

    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        out = out.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")

    for col in ["open", "high", "low"]:
        if col not in out.columns or out[col].isna().all():
            out[col] = out["close"]
        else:
            out[col] = out[col].fillna(out["close"])

    if "volume" not in out.columns or out["volume"].isna().all():
        out["volume"] = 0.0
    else:
        out["volume"] = out["volume"].fillna(0.0)

    return out.reset_index(drop=True)


def _wilder_rma(values: np.ndarray, period: int) -> np.ndarray:
    """Wilder RMA over `values[1:]` (index 0 is the undefined first diff). NaN until `period` changes exist."""
    out = np.full(len(values), np.nan)
    if len(values) <= period:
        return out
    avg = float(np.mean(values[1:period + 1]))
    out[period] = avg
    for i in range(period + 1, len(values)):
        avg = (avg * (period - 1) + float(values[i])) / period
        out[i] = avg
    return out


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder RSI. Bars before `period` price changes are filled with neutral 50.
    avg_loss == 0 -> 100 (or 50 when there was no movement at all).
    """
    delta = close.astype(float).diff().fillna(0.0).to_numpy()
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = _wilder_rma(gains, period)
    avg_loss = _wilder_rma(losses, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
    rsi = np.where((avg_loss == 0) & (avg_gain == 0), 50.0, rsi)
    return pd.Series(rsi, index=close.index).fillna(50.0)


def calculate_technical_indicators(
    df: pd.DataFrame,
    atr_period: int = 14,
    min_bars: int = 20,
) -> Optional[pd.DataFrame]:
    """Compute MA5/20/60, vol_ma20, RSI14, Bollinger Bands, ATR, MACD, and Ichimoku Cloud."""
    work = normalize_ohlcv(df)
    if len(work) < max(1, int(min_bars)):
        return None

    work["ma5"] = work["close"].rolling(window=5, min_periods=1).mean()
    work["ma20"] = work["close"].rolling(window=20, min_periods=1).mean()
    work["ma60"] = work["close"].rolling(window=min(60, len(work)), min_periods=1).mean()
    work["vol_ma20"] = work["volume"].shift(1).rolling(window=20, min_periods=1).mean().fillna(work["volume"])

    # RSI(14) — Wilder's smoothing (SMA seed of the first 14 changes, then RMA), matching HTS/TA-Lib
    work["rsi14"] = wilder_rsi(work["close"], period=14)

    # Bollinger Bands(20, 2)
    work["bb_mid"] = work["ma20"]
    work["bb_std"] = work["close"].rolling(window=20, min_periods=1).std().fillna(0.0)
    work["bb_upper"] = work["bb_mid"] + (work["bb_std"] * 2.0)
    work["bb_lower"] = work["bb_mid"] - (work["bb_std"] * 2.0)

    # ATR(14)
    prev_close = work["close"].shift(1).fillna(work["open"])
    tr = pd.concat(
        [
            work["high"] - work["low"],
            (work["high"] - prev_close).abs(),
            (work["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    work["atr"] = tr.rolling(window=atr_period, min_periods=1).mean().fillna(0.0)

    # MACD (12, 26, 9)
    ema12 = work["close"].ewm(span=12, adjust=False).mean()
    ema26 = work["close"].ewm(span=26, adjust=False).mean()
    work["macd_line"] = ema12 - ema26
    work["macd_signal"] = work["macd_line"].ewm(span=9, adjust=False).mean()
    work["macd_hist"] = work["macd_line"] - work["macd_signal"]

    # Ichimoku Cloud (9, 26, 52)
    high_9 = work["high"].rolling(window=9, min_periods=1).max()
    low_9 = work["low"].rolling(window=9, min_periods=1).min()
    work["tenkan_sen"] = (high_9 + low_9) / 2.0

    high_26 = work["high"].rolling(window=26, min_periods=1).max()
    low_26 = work["low"].rolling(window=26, min_periods=1).min()
    work["kijun_sen"] = (high_26 + low_26) / 2.0

    span_a_raw = (work["tenkan_sen"] + work["kijun_sen"]) / 2.0
    high_52 = work["high"].rolling(window=52, min_periods=1).max()
    low_52 = work["low"].rolling(window=52, min_periods=1).min()
    span_b_raw = (high_52 + low_52) / 2.0

    work["senkou_span_a"] = span_a_raw.shift(26).fillna(span_a_raw)
    work["senkou_span_b"] = span_b_raw.shift(26).fillna(span_b_raw)
    work["cloud_top"] = work[["senkou_span_a", "senkou_span_b"]].max(axis=1)
    work["cloud_bottom"] = work[["senkou_span_a", "senkou_span_b"]].min(axis=1)

    return work


def resample_to_monthly(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV DataFrame into monthly bars."""
    work = normalize_ohlcv(daily_df)
    if work.empty or "date" not in work.columns:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    work["dt"] = pd.to_datetime(work["date"])
    work = work.set_index("dt")
    monthly = work.resample("ME").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    ).dropna(subset=["close"])
    monthly = monthly.reset_index()
    monthly["date"] = monthly["dt"].dt.strftime("%Y-%m-%d")
    return monthly[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _is_local_peak(values: np.ndarray, idx: int, left: int, right: int) -> bool:
    """Return True if `idx` is a genuine local maximum over `[idx - left, idx + right]` (not a flat or boundary slope)."""
    if left < 1 or right < 1 or idx < left or idx + right >= len(values):
        return False
    val = float(values[idx])
    if val <= 0:
        return False
    left_slice = values[idx - left:idx]
    right_slice = values[idx + 1:idx + right + 1]
    return bool(
        val >= float(np.max(left_slice))
        and val >= float(np.max(right_slice))
        and val > float(np.min(left_slice))
        and val > float(np.min(right_slice))
    )


# Typical U-shaped cumulative intraday volume curve: (elapsed session ratio, cumulative share of daily volume).
# Volume is front-loaded after the open and spikes again into the close (incl. KRX 15:20~15:30 closing auction),
# so a linear "elapsed time" projection would overstate early-session volume and understate late-session volume.
_INTRADAY_CUM_VOLUME_PROFILE: tuple = (
    (0.00, 0.00),
    (0.05, 0.12),
    (0.10, 0.20),
    (0.25, 0.38),
    (0.50, 0.58),
    (0.75, 0.76),
    (0.90, 0.87),
    (0.97, 0.93),
    (1.00, 1.00),
)


def expected_intraday_volume_fraction(elapsed_ratio: float) -> float:
    """Return the expected share (0~1] of a full session's volume traded after `elapsed_ratio` of the session."""
    r = min(1.0, max(0.0, float(elapsed_ratio)))
    xs = [pt[0] for pt in _INTRADAY_CUM_VOLUME_PROFILE]
    ys = [pt[1] for pt in _INTRADAY_CUM_VOLUME_PROFILE]
    return float(max(1e-3, np.interp(r, xs, ys)))


def detect_cup_and_handle(
    df: pd.DataFrame,
    min_cup_bars: int = 20,
    max_cup_bars: int = 80,
    min_handle_bars: int = 3,
    max_handle_bars: int = 25,
    min_cup_depth: float = 0.08,
    max_cup_depth: float = 0.40,
    max_rim_diff: float = 0.08,
    max_handle_depth_ratio: float = 0.50,
    vol_breakout_mult: float = 1.3,
    peak_order: int = 3,
    overhead_lookback: int = 25,
    prior_gain_lookback: int = 60,
    max_handle_overshoot: float = 0.03,
    min_prior_gain: float = 0.15,
    min_handle_depth: float = 0.02,
    min_bottom_ratio: float = 0.40,
    curr_vol_fraction: float = 1.0,
) -> Optional[Dict[str, Any]]:
    """
    Detect Cup & Handle chart pattern using true swing-high (local peak) rims.

    Guards against common false-positive failure modes:
    - Both left rim (p1) and right rim (p2) must be genuine local peaks, never window boundaries.
    - Left rim (p1) must not sit below higher overhead resistance in the preceding `overhead_lookback` bars,
      and must top an advance of at least `min_prior_gain` over the preceding `prior_gain_lookback` bars
      (default 60 bars ≈ 3 months, so steady large-cap uptrends qualify while flat/declining bases do not).
    - No bar inside the cup may exceed `max(p1, p2) * 1.02` (prevents cherry-picking a mid-decline point).
    - U-shaped bottom: at least `min_bottom_ratio` of cup bars must have lows in the lower third of the cup depth
      (a straight-line V puts ~33% there), so sharp V-reversals are rejected.
    - Handle highs must stay within `p2 * (1 + max_handle_overshoot)`, no handle close may reach/exceed `p2`
      (that would be an earlier breakout, not a handle), and the handle must pull back at least `min_handle_depth`.

    `curr_vol_fraction` is the expected share of the full-session volume already traded in the last bar
    (1.0 for a completed daily candle). The last bar's volume is divided by it to project full-day volume.
    """
    min_required_len = min_cup_bars + min_handle_bars + 15
    if df is None or len(df) < min_required_len:
        return None

    for col in ["high", "low", "close", "volume"]:
        if col not in df.columns:
            return None

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    vol = df["volume"].values
    n = len(df)
    curr_idx = n - 1
    curr_price = float(close[curr_idx])
    curr_vol = float(vol[curr_idx]) / min(1.0, max(1e-3, float(curr_vol_fraction)))
    vol_ma20 = (
        float(df["vol_ma20"].values[curr_idx])
        if "vol_ma20" in df.columns
        else float(np.mean(vol[max(0, curr_idx - 20):curr_idx]))
    )
    if vol_ma20 <= 0:
        vol_ma20 = 1.0

    order = max(1, int(peak_order))
    best_pattern: Optional[Dict[str, Any]] = None
    best_score = -1

    # Candidate right rims (p2): handle occupies [p2_idx + 1 .. curr_idx - 1]
    # with length in [min_handle_bars, max_handle_bars].
    p2_min_idx = max(min_cup_bars + max(order, 5), curr_idx - max_handle_bars - 1)
    p2_max_idx = curr_idx - min_handle_bars - 1
    if p2_min_idx > p2_max_idx:
        return None

    # Pre-compute true local peaks for p1 candidates across the chart.
    p1_peaks = [
        i for i in range(max(5, order), p2_max_idx - min_cup_bars + 1)
        if _is_local_peak(high, i, left=order, right=order)
    ]
    if not p1_peaks:
        return None

    for actual_p2_idx in range(p2_max_idx, p2_min_idx - 1, -1):
        handle_len = curr_idx - actual_p2_idx - 1
        if not (min_handle_bars <= handle_len <= max_handle_bars):
            continue

        # Right rim (p2) must be a genuine local peak (not a rising-slope boundary).
        p2_right_span = min(order, handle_len)
        if not _is_local_peak(high, actual_p2_idx, left=order, right=p2_right_span):
            continue

        p2_price = float(high[actual_p2_idx])
        if p2_price <= 0:
            continue

        handle_highs = high[actual_p2_idx + 1:curr_idx]
        handle_lows = low[actual_p2_idx + 1:curr_idx]
        handle_vols = vol[actual_p2_idx + 1:curr_idx]
        if len(handle_lows) < min_handle_bars:
            continue

        handle_low = float(np.min(handle_lows))
        handle_high = float(np.max(handle_highs))
        if handle_high > p2_price * (1.0 + max_handle_overshoot):
            continue

        # A handle close at/above p2 means price already broke out earlier; the bar we are on is a follow-through,
        # not the first breakout (matches `is_breakout = curr_price >= pivot_price`).
        if float(np.max(close[actual_p2_idx + 1:curr_idx])) >= p2_price:
            continue

        handle_depth = (p2_price - handle_low) / p2_price
        # A handle is a pullback that shakes out weak holders; a flat line at the rim is not a handle.
        if handle_depth < max(0.0, float(min_handle_depth)):
            continue

        p1_lo = max(5, actual_p2_idx - max_cup_bars)
        p1_hi = actual_p2_idx - min_cup_bars

        for p1_idx in p1_peaks:
            if p1_idx < p1_lo or p1_idx > p1_hi:
                continue

            p1_price = float(high[p1_idx])
            if p1_price <= 0:
                continue

            # Overhead resistance check before p1:
            # p1 must be the top of the recent advance (no materially higher peak in `overhead_lookback` bars).
            overhead_start = max(0, p1_idx - max(1, int(overhead_lookback)))
            if p1_idx <= overhead_start:
                continue
            pre_high = float(np.max(high[overhead_start:p1_idx]))
            if pre_high > p1_price * 1.02:
                continue
            # Prior uptrend check over a wider lookback (default 60 bars ≈ 3 months) so steady large-cap advances qualify.
            gain_start = max(0, p1_idx - max(1, int(prior_gain_lookback)))
            pre_low = float(np.min(low[gain_start:p1_idx]))
            pre_gain = (p1_price - pre_low) / max(1e-5, pre_low)
            if pre_gain < float(min_prior_gain):
                continue

            cup_inner_lows = low[p1_idx + 1:actual_p2_idx]
            cup_inner_highs = high[p1_idx + 1:actual_p2_idx]
            if len(cup_inner_lows) < 8:
                continue

            # No interior bar may exceed the cup rims (blocks mid-decline cherry-picking).
            if float(np.max(cup_inner_highs)) > max(p1_price, p2_price) * 1.02:
                continue

            cup_low_rel = int(np.argmin(cup_inner_lows))
            cup_low_idx = p1_idx + 1 + cup_low_rel
            cup_low = float(cup_inner_lows[cup_low_rel])

            cup_depth = (p1_price - cup_low) / p1_price
            if not (min_cup_depth <= cup_depth <= max_cup_depth):
                continue

            rim_diff = abs(p2_price - p1_price) / p1_price
            if rim_diff > max_rim_diff:
                continue

            cup_total_bars = actual_p2_idx - p1_idx
            low_pos_ratio = (cup_low_idx - p1_idx) / max(1, cup_total_bars)
            if not (0.25 <= low_pos_ratio <= 0.75):
                continue

            if handle_depth > cup_depth * max_handle_depth_ratio or handle_depth > 0.18:
                continue

            cup_midpoint = cup_low + (p1_price - cup_low) * (1.0 - max_handle_depth_ratio)
            if handle_low < cup_midpoint:
                continue

            # U-shaped bottom (mandatory): enough bars must base in the lower third of the cup.
            lower_third = cup_low + (p1_price - cup_low) / 3.0
            bottom_bars = int(np.sum(cup_inner_lows <= lower_third))
            bottom_ratio = bottom_bars / max(1, len(cup_inner_lows))
            if bottom_bars < 4 or bottom_ratio < float(min_bottom_ratio):
                continue

            pivot_price = max(p2_price, handle_high)
            is_breakout = curr_price >= pivot_price
            is_near_pivot = (curr_price >= pivot_price * 0.98) and not is_breakout
            vol_ratio = curr_vol / max(1.0, vol_ma20)
            vol_confirmed = vol_ratio >= vol_breakout_mult

            # Base 45: a bare volume-confirmed breakout (45+15=60) stays below the default buy threshold (65),
            # so at least one quality trait (tight rims, handle volume dry-up, deep U-bottom, strong volume) is required.
            score = 45
            if rim_diff <= 0.03:
                score += 10
            elif rim_diff <= 0.05:
                score += 5

            cup_vol_mean = float(np.mean(vol[cup_low_idx:actual_p2_idx])) if cup_low_idx < actual_p2_idx else 1.0
            handle_vol_mean = float(np.mean(handle_vols)) if len(handle_vols) > 0 else 1.0
            if handle_vol_mean < cup_vol_mean * 0.75:
                score += 15

            if is_breakout and vol_confirmed:
                score += 15
            elif is_breakout or is_near_pivot:
                score += 5

            if bottom_ratio >= 0.55:
                score += 5

            if score > best_score:
                best_score = score
                target_price = pivot_price + (p2_price - cup_low)
                stop_loss_price = max(handle_low, pivot_price * 0.93)
                handle_low_idx = actual_p2_idx + 1 + int(np.argmin(handle_lows))
                dates_arr = df["date"].astype(str).values if "date" in df.columns else None
                best_pattern = {
                    "is_pattern": True,
                    "status": "breakout" if is_breakout else ("near_pivot" if is_near_pivot else "forming_handle"),
                    "p1_price": round(p1_price, 2),
                    "cup_low_price": round(cup_low, 2),
                    "cup_depth_pct": round(cup_depth * 100.0, 2),
                    "p2_price": round(p2_price, 2),
                    "handle_low_price": round(handle_low, 2),
                    "handle_depth_pct": round(handle_depth * 100.0, 2),
                    "pivot_price": round(pivot_price, 2),
                    "target_price": round(target_price, 2),
                    "stop_loss_price": round(stop_loss_price, 2),
                    "is_breakout": bool(is_breakout),
                    "vol_ratio": round(vol_ratio, 2),
                    "vol_confirmed": bool(vol_confirmed),
                    "bottom_ratio_pct": round(bottom_ratio * 100.0, 1),
                    "score": min(100, score),
                    "p1_date": str(dates_arr[p1_idx])[:10] if dates_arr is not None else None,
                    "cup_low_date": str(dates_arr[cup_low_idx])[:10] if dates_arr is not None else None,
                    "p2_date": str(dates_arr[actual_p2_idx])[:10] if dates_arr is not None else None,
                    "handle_low_date": str(dates_arr[handle_low_idx])[:10] if dates_arr is not None else None,
                    "breakout_date": str(dates_arr[curr_idx])[:10] if dates_arr is not None else None,
                }

    return best_pattern
