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
    work["ma50"] = work["close"].rolling(window=min(50, len(work)), min_periods=1).mean()
    work["ma60"] = work["close"].rolling(window=min(60, len(work)), min_periods=1).mean()
    work["ma200"] = work["close"].rolling(window=min(200, len(work)), min_periods=1).mean()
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


def resample_to_weekly(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV DataFrame into weekly bars (week ending Friday)."""
    work = normalize_ohlcv(daily_df)
    if work.empty or "date" not in work.columns:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    work["dt"] = pd.to_datetime(work["date"])
    work = work.set_index("dt")
    weekly = work.resample("W-FRI").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    ).dropna(subset=["close"])
    weekly = weekly.reset_index()
    weekly["date"] = weekly["dt"].dt.strftime("%Y-%m-%d")
    return weekly[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def detect_htf_bos(
    daily_df: pd.DataFrame,
    swing_order: int = 2,
    lookback_weeks: int = 52,
    recent_bars: int = 4,
) -> Dict[str, Any]:
    """
    Detect the most recent higher-timeframe (weekly) Break of Structure (BOS)
    with strict no-look-ahead swing confirmation.

    Returns a dict with:
      - state: "bearish" | "bullish" | "neutral" | "insufficient"
      - bos_date: YYYY-MM-DD of the break week (or None)
      - bos_level: broken swing low/high price (or None)
      - bars_ago: weeks since the break (or None)
      - is_recent: True if bars_ago <= recent_bars
      - weeks_count: total resampled weekly bars available
    """
    order = max(1, int(swing_order))
    weekly = resample_to_weekly(daily_df)
    n = len(weekly)
    min_weeks = order * 2 + 5
    if n < min_weeks:
        return {
            "state": "insufficient",
            "bos_date": None,
            "bos_level": None,
            "bars_ago": None,
            "is_recent": False,
            "weeks_count": n,
        }

    high = weekly["high"].astype(float).values
    low = weekly["low"].astype(float).values
    close = weekly["close"].astype(float).values
    dates = weekly["date"].astype(str).values

    swing_highs = [i for i in range(order, n - order) if _is_local_peak(high, i, left=order, right=order)]
    swing_lows = [i for i in range(order, n - order) if _is_local_trough(low, i, left=order, right=order)]

    start_idx = max(order + 1, n - max(10, int(lookback_weeks)))
    latest_state = "neutral"
    latest_date: Optional[str] = None
    latest_level: Optional[float] = None
    latest_idx: Optional[int] = None

    for i in range(start_idx, n):
        # Strictly confirmed pivots only: pivot_idx + order <= i
        c_highs = [k for k in swing_highs if (k + order) <= i]
        c_lows = [k for k in swing_lows if (k + order) <= i]
        prev_high = float(high[c_highs[-1]]) if c_highs else None
        prev_low = float(low[c_lows[-1]]) if c_lows else None

        c_price = float(close[i])
        if prev_low is not None and c_price < prev_low:
            latest_state = "bearish"
            latest_date = str(dates[i])[:10]
            latest_level = round(prev_low, 4)
            latest_idx = i
        elif prev_high is not None and c_price > prev_high:
            latest_state = "bullish"
            latest_date = str(dates[i])[:10]
            latest_level = round(prev_high, 4)
            latest_idx = i

    bars_ago = int((n - 1) - latest_idx) if latest_idx is not None else None
    is_recent = bool(bars_ago is not None and bars_ago <= max(1, int(recent_bars)))
    return {
        "state": latest_state,
        "bos_date": latest_date,
        "bos_level": latest_level,
        "bars_ago": bars_ago,
        "is_recent": is_recent,
        "weeks_count": n,
    }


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
    min_bottom_bars: int = 4,
    require_cup_volume_pattern: bool = False,
    pre_high_tol: float = 1.02,
    wide_pre_high_tol: float = 1.05,
    curr_vol_fraction: float = 1.0,
    diag: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Detect Cup & Handle chart pattern using true swing-high (local peak) rims.

    Guards against common false-positive failure modes:
    - Both left rim (p1) and right rim (p2) must be genuine local peaks, never window boundaries.
    - Left rim (p1) must not sit below higher overhead resistance in the preceding `overhead_lookback` bars
      (+2% tolerance) or the wider `prior_gain_lookback` window (+5% tolerance, blocking dead-cat bounces),
      and must top an advance of at least `min_prior_gain` over `prior_gain_lookback` bars.
    - No bar inside the cup may exceed `max(p1, p2) * 1.02` (prevents cherry-picking a mid-decline point).
    - U-shaped bottom: at least `min_bottom_ratio` of cup bars must have lows in the lower third of the cup depth
      (a straight-line V puts ~33% there), so sharp V-reversals are rejected.
    - Handle highs must stay within `p2 * (1 + max_handle_overshoot)`, no handle close may reach/exceed `p2`
      (a handle must consolidate below the right rim rather than closing at/above it), and the handle must
      pull back at least `min_handle_depth`.

    `curr_vol_fraction` is the expected share of the full-session volume already traded in the last bar
    (1.0 for a completed daily candle). The last bar's volume is divided by it to project full-day volume.
    When `diag` is provided and no pattern is detected, `diag["reason"]` is populated with the closest
    rejection reason and observed metrics.
    """
    furthest_stage = -1
    furthest_reason = ""

    def _record_reject(stage: int, reason: str) -> None:
        nonlocal furthest_stage, furthest_reason
        if diag is not None and stage > furthest_stage:
            furthest_stage = stage
            furthest_reason = reason

    min_required_len = min_cup_bars + min_handle_bars + 15
    if df is None or len(df) < min_required_len:
        if diag is not None:
            diag["reason"] = f"일봉 데이터 부족 ({0 if df is None else len(df)}봉 < {min_required_len}봉)"
        return None

    for col in ["high", "low", "close", "volume"]:
        if col not in df.columns:
            if diag is not None:
                diag["reason"] = f"필수 컬럼 누락 ({col})"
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
        if diag is not None:
            diag["reason"] = "컵·핸들 탐색 구간 부족"
        return None

    # Pre-compute true local peaks for p1 candidates across the chart.
    p1_peaks = [
        i for i in range(max(5, order), p2_max_idx - min_cup_bars + 1)
        if _is_local_peak(high, i, left=order, right=order)
    ]
    if not p1_peaks:
        if diag is not None:
            diag["reason"] = f"좌측 스윙 고점(p1, ±{order}봉) 미검출"
        return None

    _record_reject(0, f"우측 스윙 고점(p2, 최근 {min_handle_bars}~{max_handle_bars}봉 내) 미검출")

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
            overshoot_pct = (handle_high / p2_price - 1.0) * 100.0
            _record_reject(1, f"핸들 고점이 우측 고점(p2) 대비 +{overshoot_pct:.1f}% 초과 (상한 +{max_handle_overshoot * 100:.0f}%)")
            continue

        # A handle must consolidate strictly below the right rim (p2) on a closing basis;
        # a close at/above p2 indicates an earlier breakout rather than a fresh handle.
        if float(np.max(close[actual_p2_idx + 1:curr_idx])) >= p2_price:
            _record_reject(2, "핸들 구간 내 이미 우측 고점(p2) 종가 돌파 이력 (재신호 방지)")
            continue

        handle_depth = (p2_price - handle_low) / p2_price
        # A handle is a pullback that shakes out weak holders; a flat line at the rim is not a handle.
        if handle_depth < max(0.0, float(min_handle_depth)):
            _record_reject(3, f"핸들 조정폭 부족 ({handle_depth * 100:.1f}% < 최소 {min_handle_depth * 100:.1f}%)")
            continue

        p1_lo = max(5, actual_p2_idx - max_cup_bars)
        p1_hi = actual_p2_idx - min_cup_bars
        has_p1_in_range = False

        for p1_idx in p1_peaks:
            if p1_idx < p1_lo or p1_idx > p1_hi:
                continue

            p1_price = float(high[p1_idx])
            if p1_price <= 0:
                continue

            # Overhead resistance check before p1:
            # 1) Immediate `overhead_lookback` (25 bars): no peak > p1 * 1.02
            # 2) Wider `prior_gain_lookback` (60 bars): no peak > p1 * 1.05 (blocks dead-cat bounces)
            overhead_start = max(0, p1_idx - max(1, int(overhead_lookback)))
            if p1_idx <= overhead_start:
                continue
            cup_inner_lows = low[p1_idx + 1:actual_p2_idx]
            cup_inner_highs = high[p1_idx + 1:actual_p2_idx]
            if len(cup_inner_lows) < 8:
                continue
            has_p1_in_range = True

            pre_high = float(np.max(high[overhead_start:p1_idx]))
            if pre_high > p1_price * float(pre_high_tol):
                _record_reject(5, f"좌측 고점(p1) 직전 {overhead_lookback}봉 내 상위 저항 존재")
                continue
            gain_start = max(0, p1_idx - max(1, int(prior_gain_lookback)))
            wide_pre_high = float(np.max(high[gain_start:p1_idx]))
            if wide_pre_high > p1_price * float(wide_pre_high_tol):
                _record_reject(6, f"좌측 고점(p1) 이전 {prior_gain_lookback}봉 내 상위 저항 존재 (하락 반등 제외)")
                continue
            # Prior uptrend check over a wider lookback (default 60 bars ≈ 3 months) so steady large-cap advances qualify.
            pre_low = float(np.min(low[gain_start:p1_idx]))
            pre_gain = (p1_price - pre_low) / max(1e-5, pre_low)
            if pre_gain < float(min_prior_gain):
                _record_reject(7, f"선행 상승률 부족 ({pre_gain * 100:.1f}% < 기준 {min_prior_gain * 100:.0f}%)")
                continue

            # No interior bar may exceed the cup rims (blocks mid-decline cherry-picking).
            if float(np.max(cup_inner_highs)) > max(p1_price, p2_price) * 1.02:
                _record_reject(8, "컵 내부에 좌우 림보다 높은 고점 돌출")
                continue

            cup_low_rel = int(np.argmin(cup_inner_lows))
            cup_low_idx = p1_idx + 1 + cup_low_rel
            cup_low = float(cup_inner_lows[cup_low_rel])

            cup_depth = (p1_price - cup_low) / p1_price
            if not (min_cup_depth <= cup_depth <= max_cup_depth):
                _record_reject(
                    9,
                    f"컵 깊이 범위 이탈 ({cup_depth * 100:.1f}%, 기준 {min_cup_depth * 100:.0f}~{max_cup_depth * 100:.0f}%)",
                )
                continue

            rim_diff = abs(p2_price - p1_price) / p1_price
            if rim_diff > max_rim_diff:
                _record_reject(10, f"좌우 림 높이 차이 초과 ({rim_diff * 100:.1f}% > 상한 {max_rim_diff * 100:.0f}%)")
                continue

            cup_total_bars = actual_p2_idx - p1_idx
            low_pos_ratio = (cup_low_idx - p1_idx) / max(1, cup_total_bars)
            if not (0.25 <= low_pos_ratio <= 0.75):
                _record_reject(11, f"컵 저점 위치 편향 ({low_pos_ratio * 100:.0f}%, 기준 25~75%)")
                continue

            if handle_depth > cup_depth * max_handle_depth_ratio or handle_depth > 0.18:
                _record_reject(12, f"핸들 깊이 과다 ({handle_depth * 100:.1f}%, 컵 깊이 {cup_depth * 100:.1f}%)")
                continue

            cup_midpoint = cup_low + (p1_price - cup_low) * (1.0 - max_handle_depth_ratio)
            if handle_low < cup_midpoint:
                _record_reject(13, f"핸들 저점이 컵 상단 {max_handle_depth_ratio * 100:.0f}% 구간 하회")
                continue

            # U-shaped bottom (mandatory): enough bars must base in the lower third of the cup.
            lower_third = cup_low + (p1_price - cup_low) / 3.0
            bottom_mask = cup_inner_lows <= lower_third
            bottom_bars = int(np.sum(bottom_mask))
            bottom_ratio = bottom_bars / max(1, len(cup_inner_lows))
            req_bottom_bars = max(1, int(min_bottom_bars))
            if bottom_bars < req_bottom_bars or bottom_ratio < float(min_bottom_ratio):
                _record_reject(
                    14,
                    f"V자 바닥 탈락 (하단 1/3 체류 {bottom_ratio * 100:.0f}%/{bottom_bars}봉 < 기준 {min_bottom_ratio * 100:.0f}%·{req_bottom_bars}봉)",
                )
                continue

            # Cup internal volume pattern:
            # 1) Left decline -> bottom: volume should dry up near the bottom (<= 90% of left-decline avg)
            # 2) Bottom -> right rim: volume should expand on recovery (>= 110% of bottom avg)
            cup_inner_vols = vol[p1_idx + 1:actual_p2_idx]
            bottom_vols = cup_inner_vols[bottom_mask]
            cup_bottom_vol_mean = float(np.mean(bottom_vols)) if len(bottom_vols) > 0 else 0.0

            left_mask = (np.arange(len(cup_inner_lows)) < cup_low_rel) & (~bottom_mask)
            left_vols = cup_inner_vols[left_mask]
            if len(left_vols) == 0:
                left_vols = vol[p1_idx + 1:cup_low_idx]
            cup_decline_vol_mean = float(np.mean(left_vols)) if len(left_vols) > 0 else 0.0

            right_mask = (np.arange(len(cup_inner_lows)) > cup_low_rel) & (~bottom_mask)
            right_vols = cup_inner_vols[right_mask]
            if len(right_vols) == 0:
                right_vols = vol[cup_low_idx + 1:actual_p2_idx]
            cup_recovery_vol_mean = float(np.mean(right_vols)) if len(right_vols) > 0 else 0.0

            bottom_vol_ratio = (
                cup_bottom_vol_mean / cup_decline_vol_mean
                if (cup_decline_vol_mean > 0 and cup_bottom_vol_mean > 0)
                else 1.0
            )
            recovery_vol_ratio = (
                cup_recovery_vol_mean / cup_bottom_vol_mean
                if (cup_bottom_vol_mean > 0 and cup_recovery_vol_mean > 0)
                else 1.0
            )
            cup_vol_dryup = bool(cup_decline_vol_mean > 0 and cup_bottom_vol_mean > 0 and bottom_vol_ratio <= 0.90)
            cup_vol_recovery = bool(cup_bottom_vol_mean > 0 and cup_recovery_vol_mean > 0 and recovery_vol_ratio >= 1.10)
            if require_cup_volume_pattern and not (cup_vol_dryup and cup_vol_recovery):
                _record_reject(
                    15,
                    (
                        f"컵 내부 거래량 패턴 미충족 "
                        f"(바닥/하락 {bottom_vol_ratio:.2f}x [기준 ≤0.90x], "
                        f"회복/바닥 {recovery_vol_ratio:.2f}x [기준 ≥1.10x])"
                    ),
                )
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
            if cup_vol_dryup:
                score += 5
            if cup_vol_recovery:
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
                    "bottom_bars": int(bottom_bars),
                    "cup_vol_dryup": cup_vol_dryup,
                    "cup_vol_recovery": cup_vol_recovery,
                    "bottom_vol_ratio": round(bottom_vol_ratio, 2),
                    "recovery_vol_ratio": round(recovery_vol_ratio, 2),
                    "score": min(100, score),
                    "p1_date": str(dates_arr[p1_idx])[:10] if dates_arr is not None else None,
                    "cup_low_date": str(dates_arr[cup_low_idx])[:10] if dates_arr is not None else None,
                    "p2_date": str(dates_arr[actual_p2_idx])[:10] if dates_arr is not None else None,
                    "handle_low_date": str(dates_arr[handle_low_idx])[:10] if dates_arr is not None else None,
                    # Last evaluated bar (end of the handle zone), whatever the status.
                    "handle_end_date": str(dates_arr[curr_idx])[:10] if dates_arr is not None else None,
                    # Set only when the last bar actually broke out; None for near_pivot / forming_handle.
                    "breakout_date": (
                        str(dates_arr[curr_idx])[:10] if (dates_arr is not None and is_breakout) else None
                    ),
                }

        if not has_p1_in_range:
            _record_reject(4, f"컵 기간({min_cup_bars}~{max_cup_bars}봉) 내 좌측 스윙 고점(p1) 없음")

    if best_pattern is None and diag is not None:
        diag["reason"] = furthest_reason or "컵앤핸들 조건 불충족"

    return best_pattern


def _is_local_trough(values: np.ndarray, idx: int, left: int, right: int) -> bool:
    """Return True if `idx` is a genuine local minimum over `[idx - left, idx + right]`."""
    if left < 1 or right < 1 or idx < left or idx + right >= len(values):
        return False
    val = float(values[idx])
    if val <= 0:
        return False
    left_slice = values[idx - left:idx]
    right_slice = values[idx + 1:idx + right + 1]
    return bool(
        val <= float(np.min(left_slice))
        and val <= float(np.min(right_slice))
        and val < float(np.max(left_slice))
        and val < float(np.max(right_slice))
    )


def detect_smc_setup(
    df: pd.DataFrame,
    swing_order: int = 3,
    sweep_lookback: int = 60,
    eq_low_tol: float = 0.015,
    min_lower_wick_ratio: float = 0.40,
    max_sweep_depth: float = 0.05,
    reclaim_max_bars: int = 2,
    choch_max_bars: int = 20,
    min_fvg_pct: float = 0.005,
    require_fvg: bool = True,
    max_gap_ratio: float = 0.02,
    max_pullback_wait_bars: int = 12,
    max_entry_gap_pct: float = 0.15,
    max_ob_fvg_gap_pct: float = 0.10,
    entry_zone_mode: str = "ob_top",
    sl_buffer_pct: float = 0.005,
    atr_period: int = 14,
    sl_atr_mult: float = 0.0,
    min_rr_ratio: float = 2.0,
    tp_lookback: int = 120,
    vol_confirm_mult: float = 1.3,
    min_trading_value: float = 0.0,
    require_uptrend_ma: int = 0,
    diag: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Detect a 4-stage Smart Money Concepts (SMC) bullish reversal setup with strict no-look-ahead guards:
      1) Liquidity Sweep below confirmed prior swing low / equal lows with long lower wick & quick reclaim
      2) CHoCH (Change of Character): close breakout above the most recent confirmed Lower High
      3) Institutional footprint:
         - Valid bullish FVG (3-candle gap with bullish middle candle, overnight-gap filter, body expansion)
         - Order Block (last bearish candle right before the FVG impulse start)
      4) Pullback limit entry zone (rejects setups already SL-breached by low or already mitigated before today),
         Stop Loss below OB low, Take Profit at confirmed prior major swing high
    """
    furthest_stage = -1
    furthest_reason = ""

    def _record_reject(stage: int, reason: str) -> None:
        nonlocal furthest_stage, furthest_reason
        if diag is not None and stage > furthest_stage:
            furthest_stage = stage
            furthest_reason = reason

    order = max(1, int(swing_order))
    min_required_len = max(25, order * 4 + 10)
    if df is None or len(df) < min_required_len:
        if diag is not None:
            diag["reason"] = f"일봉 데이터 부족 ({0 if df is None else len(df)}봉 < {min_required_len}봉)"
        return None

    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            if diag is not None:
                diag["reason"] = f"필수 컬럼 누락 ({col})"
            return None

    op = df["open"].astype(float).values
    high = df["high"].astype(float).values
    low = df["low"].astype(float).values
    close = df["close"].astype(float).values
    vol = df["volume"].astype(float).values
    dates_arr = df["date"].astype(str).values if "date" in df.columns else None
    n = len(df)
    curr_idx = n - 1
    curr_price = float(close[curr_idx])

    # Optional liquidity filter: 20-day average trading value (close * volume)
    if float(min_trading_value) > 0:
        tv_window = slice(max(0, curr_idx - 19), curr_idx + 1)
        avg_trading_value = float(np.mean(close[tv_window] * vol[tv_window]))
        if avg_trading_value < float(min_trading_value):
            if diag is not None:
                diag["reason"] = f"거래대금 부족 (20일 평균 {avg_trading_value:,.0f} < 기준 {float(min_trading_value):,.0f})"
            return None

    # Optional higher-timeframe trend filter: close >= SMA(require_uptrend_ma)
    ma_len = int(require_uptrend_ma)
    if ma_len > 0 and n >= ma_len:
        ma_val = float(np.mean(close[curr_idx - ma_len + 1:curr_idx + 1]))
        if curr_price < ma_val:
            if diag is not None:
                diag["reason"] = f"상위 추세 하회 (종가 {curr_price:,.2f} < MA{ma_len} {ma_val:,.2f})"
            return None

    if "vol_ma20" in df.columns:
        vol_ma_arr = df["vol_ma20"].astype(float).values
    else:
        vol_ma_arr = pd.Series(vol).shift(1).rolling(window=20, min_periods=1).mean().fillna(pd.Series(vol)).values

    eff_atr_period = max(1, int(atr_period))
    if "atr" in df.columns and eff_atr_period == 14:
        atr_arr = df["atr"].astype(float).fillna(0.0).values
    else:
        prev_c = pd.Series(close).shift(1).fillna(pd.Series(op))
        tr = pd.concat(
            [
                pd.Series(high) - pd.Series(low),
                (pd.Series(high) - prev_c).abs(),
                (pd.Series(low) - prev_c).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr_arr = tr.rolling(window=eff_atr_period, min_periods=1).mean().fillna(0.0).values

    swing_lows = [i for i in range(order, n - order) if _is_local_trough(low, i, left=order, right=order)]
    swing_highs = [i for i in range(order, n - order) if _is_local_peak(high, i, left=order, right=order)]
    if not swing_lows:
        if diag is not None:
            diag["reason"] = f"스윙 저점(±{order}봉) 미검출"
        return None
    if not swing_highs:
        if diag is not None:
            diag["reason"] = f"스윙 고점(±{order}봉) 미검출"
        return None

    search_window = max(5, int(choch_max_bars) + int(max_pullback_wait_bars) + int(reclaim_max_bars))
    s_min = max(order + 1, curr_idx - search_window)
    s_max = curr_idx

    best_setup: Optional[Dict[str, Any]] = None
    best_key = (-1, -1)

    _record_reject(0, f"최근 {search_window}봉 내 직전 저점 하향 스윕 미검출")

    for s_idx in range(s_max, s_min - 1, -1):
        # No-look-ahead: only swing lows already confirmed by `s_idx` (trough_idx + order <= s_idx)
        prior_lows = [i for i in swing_lows if (s_idx - int(sweep_lookback)) <= i and (i + order) <= s_idx]
        if not prior_lows:
            continue

        # Identify Equal Lows cluster (2+ touches within eq_low_tol), else fall back to most recent confirmed swing low
        support_low: Optional[float] = None
        support_idx: Optional[int] = None
        equal_lows_count = 1
        eq_candidates: List[tuple[int, float, int]] = []
        for idx_a in prior_lows:
            pa = float(low[idx_a])
            if pa <= 0:
                continue
            cluster = [idx_b for idx_b in prior_lows if pa > 0 and abs(float(low[idx_b]) - pa) / pa <= float(eq_low_tol)]
            if len(cluster) >= 2:
                eq_candidates.append((len(cluster), float(np.min([low[k] for k in cluster])), max(cluster)))
        if eq_candidates:
            eq_candidates.sort(key=lambda t: (t[0], t[2]), reverse=True)
            equal_lows_count, support_low, support_idx = eq_candidates[0]
        else:
            support_idx = prior_lows[-1]
            support_low = float(low[support_idx])

        if support_low is None or support_low <= 0 or support_idx is None:
            continue

        sweep_low = float(low[s_idx])
        if sweep_low >= support_low:
            continue

        sweep_depth = (support_low - sweep_low) / support_low
        if sweep_depth > float(max_sweep_depth):
            _record_reject(
                1,
                f"스윕 깊이 과다 ({sweep_depth * 100:.1f}% > 상한 {max_sweep_depth * 100:.1f}%)",
            )
            continue

        candle_range = float(high[s_idx] - low[s_idx])
        lower_wick = max(0.0, min(float(op[s_idx]), float(close[s_idx])) - sweep_low)
        lower_wick_ratio = (lower_wick / candle_range) if candle_range > 0 else 0.0
        if lower_wick_ratio < float(min_lower_wick_ratio):
            _record_reject(
                2,
                f"스윕 아래꼬리 부족 ({lower_wick_ratio * 100:.0f}% < 기준 {min_lower_wick_ratio * 100:.0f}%)",
            )
            continue

        # Quick reclaim back above support_low
        r_end = min(curr_idx, s_idx + max(0, int(reclaim_max_bars)))
        reclaim_idx: Optional[int] = None
        for r_i in range(s_idx, r_end + 1):
            if float(close[r_i]) > support_low:
                reclaim_idx = r_i
                break
        if reclaim_idx is None:
            _record_reject(3, f"스윕 후 {reclaim_max_bars}봉 내 지지선 복귀 실패")
            continue

        # Step 2: CHoCH — most recent confirmed Lower High before sweep (peak_idx + order <= s_idx)
        prior_highs = [i for i in swing_highs if (i + order) <= s_idx and float(high[i]) > support_low]
        if not prior_highs:
            _record_reject(4, "스윕 이전 확정된 직전 고점(Lower High) 미검출")
            continue
        lh_idx = prior_highs[-1]
        choch_level = float(high[lh_idx])

        c_end = min(curr_idx, s_idx + max(1, int(choch_max_bars)))
        choch_idx: Optional[int] = None
        for c_i in range(reclaim_idx, c_end + 1):
            if float(close[c_i]) > choch_level:
                choch_idx = c_i
                break
        if choch_idx is None:
            _record_reject(5, f"CHoCH 돌파 대기 중 (직전 고점 {choch_level:,.2f} 미돌파)")
            if diag is not None and choch_level > 0 and curr_price < choch_level:
                choch_gap = (choch_level - curr_price) / choch_level
                if 0.0 <= choch_gap <= 0.05 and (curr_idx - s_idx) <= int(choch_max_bars):
                    prev_gap = diag.get("stage2_gap")
                    if prev_gap is None or choch_gap < float(prev_gap):
                        diag["stage2_candidate"] = True
                        diag["stage2_gap"] = round(choch_gap, 6)
                        diag["stage2_choch_level"] = round(choch_level, 4)
            continue

        bars_since_choch = curr_idx - choch_idx
        if bars_since_choch > int(max_pullback_wait_bars):
            _record_reject(
                6,
                f"CHoCH 이후 대기 한도 초과 ({bars_since_choch}봉 > {max_pullback_wait_bars}봉)",
            )
            continue

        # Step 3a: Valid bullish FVG within [s_idx, min(choch_idx + 1, curr_idx)]
        # (includes the CHoCH breakout candle itself as the middle impulse candle)
        fvg_zone: Optional[Dict[str, Any]] = None
        fvg_start = max(1, s_idx)
        fvg_end = min(choch_idx + 1, n - 2)
        for i in range(fvg_end, fvg_start - 1, -1):
            gap_low = float(high[i - 1])
            gap_high = float(low[i + 1])
            if gap_high <= gap_low:
                continue
            gap_width = gap_high - gap_low
            gap_pct = gap_width / max(float(close[i]), 1e-9)
            if gap_pct < float(min_fvg_pct):
                continue
            # Middle impulse candle must be bullish with real body expansion (not a pure overnight gap)
            mid_body = float(close[i]) - float(op[i])
            if mid_body <= 0:
                continue
            if float(op[i]) > gap_low * (1.0 + max(0.0, float(max_gap_ratio))):
                continue
            if mid_body < gap_width:
                continue
            # Skip FVGs already invalidated by a close below the FVG bottom after completion
            if (i + 1) < curr_idx and float(np.min(close[i + 2:curr_idx + 1])) < gap_low:
                continue
            fvg_zone = {
                "start_idx": i - 1,
                "end_idx": i + 1,
                "low": gap_low,
                "high": gap_high,
                "mid": (gap_low + gap_high) / 2.0,
                "gap_pct": round(gap_pct * 100.0, 2),
            }
            break

        if bool(require_fvg) and fvg_zone is None:
            _record_reject(7, "유효 FVG 미검출 (시초가 갭 제외·몸통 확장 조건 불충족)")
            continue

        # Step 3b: Order Block — last bearish candle right BEFORE the FVG impulse start
        # (falls back to choch_idx - 1 only when require_fvg=False and no FVG was found)
        ob_search_end = int(fvg_zone["start_idx"]) if fvg_zone is not None else max(0, choch_idx - 1)
        ob_idx: Optional[int] = None
        for k in range(ob_search_end, max(-1, s_idx - 1), -1):
            if float(close[k]) < float(op[k]):
                ob_idx = k
                break
        if ob_idx is None:
            for k in range(max(0, s_idx - 1), max(-1, s_idx - 3), -1):
                if float(close[k]) < float(op[k]):
                    ob_idx = k
                    break
        if ob_idx is None:
            ob_idx = s_idx

        ob_low = float(low[ob_idx])
        ob_high = float(op[ob_idx]) if float(close[ob_idx]) < float(op[ob_idx]) else float(high[ob_idx])
        if ob_high <= ob_low:
            ob_high = float(high[ob_idx])
        if ob_low <= 0:
            continue

        # Reject disconnected OB/FVG where the FVG sits too far above OB (abnormal impulse gap)
        if fvg_zone is not None and float(max_ob_fvg_gap_pct) > 0:
            ob_fvg_gap = (float(fvg_zone["low"]) - ob_high) / max(ob_high, 1e-9)
            if ob_fvg_gap > float(max_ob_fvg_gap_pct):
                _record_reject(
                    8,
                    f"OB·FVG 괴리 과다 ({ob_fvg_gap * 100:.1f}% > 상한 {float(max_ob_fvg_gap_pct) * 100:.0f}%)",
                )
                continue

        ob_atr = float(atr_arr[ob_idx]) if ob_idx < len(atr_arr) else 0.0
        if float(sl_atr_mult) > 0 and ob_atr > 0:
            stop_loss_price = ob_low - float(sl_atr_mult) * ob_atr
            sl_buffer_mode = f"atr_{float(sl_atr_mult):.2f}x"
        else:
            stop_loss_price = ob_low * (1.0 - max(0.0, float(sl_buffer_pct)))
            sl_buffer_mode = "pct"
        if stop_loss_price <= 0:
            continue

        # Step 4a: Invalidation check using intraday LOW against stop_loss_price
        if choch_idx < curr_idx and float(np.min(low[choch_idx + 1:curr_idx + 1])) <= stop_loss_price:
            _record_reject(8, "CHoCH 이후 장중 저가가 손절가(OB 저점) 이탈 (셋업 무효화)")
            continue

        # Step 4b: Entry price & zone_top determination (deterministic single float)
        mode = str(entry_zone_mode or "ob_top").strip().lower()
        if mode == "fvg_mid" and fvg_zone is not None:
            entry_price = float(fvg_zone["mid"])
            zone_top = float(fvg_zone["high"])
        elif mode == "fvg_top" and fvg_zone is not None:
            entry_price = float(fvg_zone["high"])
            zone_top = float(fvg_zone["high"])
        elif mode == "ob_top":
            entry_price = ob_high
            zone_top = ob_high
        else:
            # "overlap": deterministic single level; if FVG exists, anchor at max(ob_high, fvg_mid)
            # (keeps entry inside/above OB high while respecting FVG midpoint); else OB top.
            if fvg_zone is not None:
                entry_price = max(ob_high, float(fvg_zone["mid"]))
                zone_top = max(ob_high, float(fvg_zone["high"]))
            else:
                entry_price = ob_high
                zone_top = ob_high

        if entry_price <= stop_loss_price:
            _record_reject(9, "진입가·손절가 구간 산출 불가")
            continue

        status = (
            "in_zone"
            if (stop_loss_price < float(low[curr_idx]) <= zone_top or (ob_low < curr_price <= zone_top))
            else "waiting_pullback"
        )
        # When already inside the entry zone below `entry_price`, anchor at `min(entry_price, curr_price)`
        # so qty, risk_pct, and R:R reflect the actual executable limit price.
        if status == "in_zone" and stop_loss_price < curr_price < entry_price:
            entry_price = curr_price

        # Reject unrealistic waiting limit orders far below current market price
        if float(max_entry_gap_pct) > 0 and curr_price > entry_price:
            entry_gap = (curr_price - entry_price) / curr_price
            if entry_gap > float(max_entry_gap_pct):
                _record_reject(
                    10,
                    f"현재가·진입가 괴리 과다 (-{entry_gap * 100:.1f}% > 상한 -{float(max_entry_gap_pct) * 100:.0f}%)",
                )
                continue

        # Step 4c: First Mitigation filter — reject if price already tapped zone_top before today (Double Tap).
        # Start checking strictly AFTER both CHoCH and the 3rd candle that completes the FVG
        # so the FVG-forming candle itself never counts as mitigating its own zone.
        mitigation_start = max(choch_idx + 1, int(fvg_zone["end_idx"]) + 1) if fvg_zone is not None else (choch_idx + 1)
        if mitigation_start <= curr_idx - 1 and float(np.min(low[mitigation_start:curr_idx])) <= zone_top:
            _record_reject(10, "이전 봉에서 이미 눌림목 구간 터치 완료 (Mitigated OB 제외)")
            continue

        risk = entry_price - stop_loss_price
        tp_candidates = [
            float(high[i])
            for i in swing_highs
            if (choch_idx - int(tp_lookback)) <= i
            and (i + order) <= choch_idx
            and float(high[i]) > max(choch_level, entry_price)
        ]
        tp_is_swing = bool(tp_candidates)
        if tp_candidates:
            target_price = max(tp_candidates)
        else:
            target_price = entry_price + risk * max(1.0, float(min_rr_ratio))

        # Already hit target price after CHoCH -> setup played out
        if choch_idx < curr_idx and float(np.max(high[choch_idx + 1:curr_idx + 1])) >= target_price:
            _record_reject(11, "CHoCH 이후 목표가(직전 주요 고점) 선도달 완료")
            continue

        rr_ratio = (target_price - entry_price) / risk
        if rr_ratio < float(min_rr_ratio):
            _record_reject(12, f"손익비 부족 (R:R {rr_ratio:.2f} < 기준 {min_rr_ratio:.2f})")
            continue

        vol_ma = float(vol_ma_arr[choch_idx]) if choch_idx < len(vol_ma_arr) and vol_ma_arr[choch_idx] > 0 else 1.0
        vol_ratio = float(vol[choch_idx]) / max(1e-9, vol_ma)
        vol_confirmed = vol_ratio >= float(vol_confirm_mult)

        # OB & FVG overlap or adjacency check (metadata kept for chart/diagnostics; no longer auto-scored)
        ob_fvg_adjacent = False
        if fvg_zone is not None:
            ob_fvg_adjacent = (float(fvg_zone["low"]) <= ob_high * 1.02) and (float(fvg_zone["high"]) >= ob_low)

        # Base score (40) + capped quality bonuses (+20 / +15 / +15 = max 90) - risk penalties
        score = 40

        # 1) Liquidity sweep quality (max +20)
        sweep_bonus = 0
        if equal_lows_count >= 3:
            sweep_bonus += 15
        elif equal_lows_count >= 2:
            sweep_bonus += 10
        if lower_wick_ratio >= 0.55:
            sweep_bonus += 5
        if float(close[s_idx]) > float(op[s_idx]):
            sweep_bonus += 5
        score += min(20, sweep_bonus)

        # 2) CHoCH breakout strength (max +15)
        choch_bonus = 0
        if vol_ratio >= 2.0:
            choch_bonus += 15
        elif vol_ratio >= 1.5:
            choch_bonus += 10
        choch_range = float(high[choch_idx] - low[choch_idx])
        choch_body_ratio = (abs(float(close[choch_idx]) - float(op[choch_idx])) / choch_range) if choch_range > 0 else 0.0
        if choch_body_ratio >= 0.60:
            choch_bonus += 5
        score += min(15, choch_bonus)

        # 3) Structural position (Discount Zone <= 50% of impulse) & R:R (max +15)
        impulse_high = float(np.max(high[s_idx:curr_idx + 1]))
        equilibrium_price = (sweep_low + impulse_high) / 2.0
        in_discount = entry_price <= equilibrium_price
        struct_bonus = 0
        if in_discount:
            struct_bonus += 10
        if rr_ratio >= 4.0:
            struct_bonus += 10
        elif rr_ratio >= 3.0:
            struct_bonus += 5
        score += min(15, struct_bonus)

        # 4) Risk deductions (penalties)
        penalty = 0
        if bars_since_choch > 15:
            penalty += 10
        elif bars_since_choch > 10:
            penalty += 5
        risk_pct = risk / entry_price if entry_price > 0 else 0.0
        if risk_pct > 0.07:
            penalty += 5
        # Overheated extension above MA50 only (no reverse-alignment penalty for reversal setups)
        if n >= 50:
            ma50 = float(np.mean(close[curr_idx - 49:curr_idx + 1]))
            if ma50 > 0 and curr_price > ma50 * 1.20:
                penalty += 5
        score = max(0, min(100, score - penalty))
        score_grade = "A" if score >= 80 else ("B" if score >= 65 else "C")

        sort_key = (score, choch_idx)
        if sort_key > best_key:
            best_key = sort_key
            best_setup = {
                "is_pattern": True,
                "status": status,
                "support_date": str(dates_arr[support_idx])[:10] if dates_arr is not None else None,
                "support_low": round(support_low, 4),
                "equal_lows_count": int(equal_lows_count),
                "sweep_date": str(dates_arr[s_idx])[:10] if dates_arr is not None else None,
                "sweep_low": round(sweep_low, 4),
                "sweep_depth_pct": round(sweep_depth * 100.0, 2),
                "lower_wick_ratio_pct": round(lower_wick_ratio * 100.0, 1),
                "reclaim_date": str(dates_arr[reclaim_idx])[:10] if dates_arr is not None else None,
                "lh_date": str(dates_arr[lh_idx])[:10] if dates_arr is not None else None,
                "choch_date": str(dates_arr[choch_idx])[:10] if dates_arr is not None else None,
                "choch_level": round(choch_level, 4),
                "choch_body_ratio_pct": round(choch_body_ratio * 100.0, 1),
                "ob_date": str(dates_arr[ob_idx])[:10] if dates_arr is not None else None,
                "ob_low": round(ob_low, 4),
                "ob_high": round(ob_high, 4),
                "fvg_start_date": (
                    str(dates_arr[fvg_zone["start_idx"]])[:10] if (dates_arr is not None and fvg_zone) else None
                ),
                "fvg_end_date": (
                    str(dates_arr[fvg_zone["end_idx"]])[:10] if (dates_arr is not None and fvg_zone) else None
                ),
                "fvg_low": round(float(fvg_zone["low"]), 4) if fvg_zone else None,
                "fvg_high": round(float(fvg_zone["high"]), 4) if fvg_zone else None,
                "fvg_mid": round(float(fvg_zone["mid"]), 4) if fvg_zone else None,
                "fvg_gap_pct": fvg_zone["gap_pct"] if fvg_zone else None,
                "entry_price": round(entry_price, 4),
                "equilibrium_price": round(equilibrium_price, 4),
                "in_discount": bool(in_discount),
                "bars_since_choch": int(bars_since_choch),
                "risk_pct": round(risk_pct * 100.0, 2),
                "ob_atr": round(ob_atr, 4),
                "sl_buffer_mode": sl_buffer_mode,
                "stop_loss_price": round(stop_loss_price, 4),
                "target_price": round(target_price, 4),
                "tp_is_swing_high": tp_is_swing,
                "rr_ratio": round(rr_ratio, 2),
                "vol_ratio": round(vol_ratio, 2),
                "vol_confirmed": bool(vol_confirmed),
                "ob_fvg_adjacent": bool(ob_fvg_adjacent),
                "score": int(score),
                "score_grade": score_grade,
            }

    if best_setup is None and diag is not None:
        diag["reason"] = furthest_reason or "SMC 4단계 조건 불충족"

    return best_setup
