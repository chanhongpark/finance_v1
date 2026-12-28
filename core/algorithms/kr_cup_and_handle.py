"""
KR Cup & Handle Breakout Algorithm (R4, R15).
Migrated from dalpan_kis/core/strategy/cup_and_handle.py into unified Algorithm interface.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from core.algorithms.base import (
    Algorithm,
    Condition,
    Market,
    ParamSpec,
    PriceType,
    Signal,
    SignalAction,
)
from core.algorithms.registry import register_algorithm
from core.indicators import (
    calculate_technical_indicators,
    detect_cup_and_handle,
    expected_intraday_volume_fraction,
)
from core.ledger.models import Lot
from core.market_calendar import last_closed_session, market_now, regular_session_elapsed_minutes

_HIGH_52W_BARS = 250
_PRIOR_GAIN_LOOKBACK_BARS = 60
_STAGE2_MAX_PIVOT_GAP_PCT = 0.05
_INTRADAY_RESOLVABLE_CONDS = frozenset({"피봇 돌파", "거래량 배수"})

CUP_PRESET_LABELS: Dict[str, str] = {
    "strict": "엄격 (현재 값)",
    "balanced": "보통 (균형안)",
    "aggressive": "적극 (적극안)",
    "manual": "매뉴얼 (직접 설정)",
}

CUP_PRESETS: Dict[str, Dict[str, Any]] = {
    "strict": {
        "min_cup_bars": 20,
        "max_cup_bars": 80,
        "min_handle_depth": 0.02,
        "min_bottom_ratio": 0.40,
        "min_bottom_bars": 8,
        "require_cup_volume_pattern": True,
        "require_golden_cross": True,
        "min_prior_gain": 0.15,
        "vol_breakout_mult": 1.3,
        "max_chase_pct": 0.05,
        "max_drawdown_from_52w_high": 0.25,
        "allow_near_pivot": False,
        "buy_score_threshold": 65,
        "max_rim_diff": 0.08,
        "peak_order": 3,
        "pre_high_tol": 1.02,
        "wide_pre_high_tol": 1.05,
    },
    "balanced": {
        "min_cup_bars": 15,
        "max_cup_bars": 100,
        "min_handle_depth": 0.01,
        "min_bottom_ratio": 0.25,
        "min_bottom_bars": 6,
        "require_cup_volume_pattern": False,
        "require_golden_cross": False,
        "min_prior_gain": 0.08,
        "vol_breakout_mult": 1.1,
        "max_chase_pct": 0.07,
        "max_drawdown_from_52w_high": 0.35,
        "allow_near_pivot": True,
        "buy_score_threshold": 55,
        "max_rim_diff": 0.12,
        "peak_order": 2,
        "pre_high_tol": 1.05,
        "wide_pre_high_tol": 1.10,
    },
    "aggressive": {
        "min_cup_bars": 12,
        "max_cup_bars": 120,
        "min_handle_depth": 0.005,
        "min_bottom_ratio": 0.20,
        "min_bottom_bars": 4,
        "require_cup_volume_pattern": False,
        "require_golden_cross": False,
        "min_prior_gain": 0.05,
        "vol_breakout_mult": 1.0,
        "max_chase_pct": 0.10,
        "max_drawdown_from_52w_high": 0.45,
        "allow_near_pivot": True,
        "buy_score_threshold": 50,
        "max_rim_diff": 0.15,
        "peak_order": 2,
        "pre_high_tol": 1.08,
        "wide_pre_high_tol": 1.15,
    },
}

CUP_PRESET_KEYS = frozenset(CUP_PRESETS["strict"].keys())


def _shared_param_specs() -> List[ParamSpec]:
    """Market-independent Cup & Handle parameters (budget spec is appended per market)."""
    return [
        ParamSpec("min_cup_bars", "컵 최소 봉수", "int", 20, "컵 패턴 최소 거래일수", 10, 60, 1),
        ParamSpec("max_cup_bars", "컵 최대 봉수", "int", 80, "컵 패턴 최대 거래일수", 30, 150, 5),
        ParamSpec("min_handle_bars", "핸들 최소 봉수", "int", 3, "핸들 최소 거래일수", 2, 10, 1),
        ParamSpec("max_handle_bars", "핸들 최대 봉수", "int", 20, "핸들 최대 거래일수", 5, 30, 1),
        ParamSpec("min_cup_depth", "컵 최소 깊이", "float", 0.08, "좌측 고점 대비 최소 하락률", 0.03, 0.20, 0.01),
        ParamSpec("max_cup_depth", "컵 최대 깊이", "float", 0.38, "좌측 고점 대비 최대 하락률", 0.15, 0.60, 0.01),
        ParamSpec("min_handle_depth", "핸들 최소 조정폭", "float", 0.02, "우측 고점 대비 핸들 최소 하락률 (평평한 횡보 제외)", 0.0, 0.10, 0.005),
        ParamSpec("min_bottom_ratio", "U자 바닥 비율", "float", 0.40, "컵 하단 1/3 구간에 머문 봉 비율 하한 (직선 V자 ≈ 0.33)", 0.20, 0.70, 0.05),
        ParamSpec("min_bottom_bars", "U자 바닥 최소 체류 봉수", "int", 8, "컵 하단 1/3 구간에 머물러야 하는 최소 거래일수 (약 2주=10봉)", 3, 25, 1),
        ParamSpec("require_cup_volume_pattern", "컵 내부 거래량 패턴 필수", "bool", True, "하락 구간 대비 바닥 거래량 건조(≤90%) 및 바닥 대비 우측 회복 거래량 증가(≥110%) 필수"),
        ParamSpec("min_prior_gain", "선행 상승률", "float", 0.15, "좌측 고점 이전 60봉(약 3개월) 내 최소 상승률", 0.05, 0.60, 0.01),
        ParamSpec("max_rim_diff", "좌우 림 높이 차이 상한", "float", 0.08, "좌측 고점(p1)과 우측 고점(p2)의 최대 허용 높이 차이 비율", 0.02, 0.25, 0.01),
        ParamSpec("peak_order", "스윙 고점 판정 봉수", "int", 3, "좌우 몇 개 봉보다 높아야 스윙 고점으로 인정할지 기준", 1, 5, 1),
        ParamSpec("pre_high_tol", "직전 25봉 저항 허용 배수", "float", 1.02, "좌측 고점 직전 25봉 최고가 허용 배수 (1.02 = +2%)", 1.0, 1.20, 0.01),
        ParamSpec("wide_pre_high_tol", "직전 60봉 저항 허용 배수", "float", 1.05, "좌측 고점 이전 60봉 최고가 허용 배수 (1.05 = +5%)", 1.0, 1.30, 0.01),
        ParamSpec("vol_breakout_mult", "돌파 거래량 배수", "float", 1.3, "20일 평균 거래량 대비 돌파 최소 배수", 1.0, 4.0, 0.1),
        ParamSpec("intraday_grace_minutes", "장 초반 거래량 판정 유예(분)", "int", 30, "정규장 시작 후 이 시간 전에는 장중 예상 거래량이 불안정하므로 돌파 판정 보류", 0, 120, 5),
        ParamSpec("max_chase_pct", "돌파 추격 상한", "float", 0.05, "피봇 대비 현재가 최대 상승률 (초과 시 추격 매수 제외)", 0.01, 0.15, 0.005),
        ParamSpec("require_trend_filter", "추세 필터 (종가 > MA60)", "bool", True, "현재가가 60일 이동평균 위일 때만 매수"),
        ParamSpec("require_golden_cross", "정배열 필터 (MA50 > MA200 우상향)", "bool", True, "50일선이 200일선 위에 있고 200일선이 우상향(20봉 전 이상)일 때만 매수 (200봉 미만은 판정 제외)"),
        ParamSpec("max_drawdown_from_52w_high", "52주 고점 대비 최대 하락률", "float", 0.25, "현재가가 52주 고점 대비 이 비율 이상 낮으면 하락 추세 반등으로 보고 제외", 0.05, 0.60, 0.01),
        ParamSpec("allow_near_pivot", "피봇 근접 선제 진입", "bool", False, "피봇선 -2% 이내 근접 시 조기 진입 허용"),
        ParamSpec("target_profit_rate", "기본 목표 익절률", "float", 0.10, "기본 목표 익절 수익률", 0.03, 0.50, 0.01),
        ParamSpec("stop_loss_rate", "손절 기준 수익률", "float", -0.05, "손절 기준 수익률", -0.20, -0.01, 0.005),
        ParamSpec("buy_score_threshold", "최소 매수 점수", "int", 65, "매수 추천 최소 종합 점수", 0, 100, 5),
    ]


@register_algorithm
class KRCupAndHandleAlgorithm(Algorithm):
    id = "kr_cup_and_handle"
    version = "1.1.0"
    icon = "☕"
    name = "☕ 컵앤핸들 돌파 (Cup & Handle)"
    description = (
        "U자형 바닥(컵)과 얕은 조정(핸들) 이후 거래량 증가와 함께 피봇 저항선을 돌파할 때 매수하고, "
        "목표 익절·손절·핸들 저점 이탈 시 청산합니다. 장중에는 경과 시간 기준 예상 일 거래량으로 돌파를 확인합니다."
    )
    market = Market.KR
    _budget_param_key: str = "budget_per_stock_krw"
    _price_decimals: int = 0
    _currency_symbol: str = "원"
    params_schema = _shared_param_specs() + [
        ParamSpec("budget_per_stock_krw", "종목당 기본 예산(원)", "float", 500_000.0, "1회 진입 시 배정 예산", 100_000.0, 20_000_000.0, 100_000.0),
    ]

    def merge_params(self, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ov = dict(overrides or {})
        raw_preset = ov.get("preset")
        preset = str(raw_preset or "").strip().lower()
        if preset in CUP_PRESETS:
            merged = super().merge_params(None)
            merged.update(CUP_PRESETS[preset])
            for k, v in ov.items():
                if k != "preset" and k not in CUP_PRESET_KEYS:
                    merged[k] = v
            merged["preset"] = preset
            return merged
        merged = super().merge_params(ov)
        merged["preset"] = "manual" if preset == "manual" else "strict"
        return merged

    def _intraday_volume_state(self, df: pd.DataFrame, now: Optional[datetime]) -> Optional[Dict[str, float]]:
        """
        If the last bar is today's still-forming regular-session candle, return
        `{elapsed_min, total_min, fraction}` (fraction = expected share of full-day volume traded so far).
        Returns None for a completed daily candle (history, post-close, or holidays).
        """
        if df is None or df.empty or "date" not in df.columns:
            return None
        mkt = self.market.value
        session = regular_session_elapsed_minutes(mkt, dt=now)
        if session is None:
            return None
        today_str = market_now(mkt, now).strftime("%Y-%m-%d")
        if str(df["date"].iloc[-1])[:10] != today_str:
            return None
        elapsed, total = session
        return {
            "elapsed_min": elapsed,
            "total_min": total,
            "fraction": expected_intraday_volume_fraction(elapsed / max(1.0, total)),
        }

    def _round_price(self, price: float) -> float:
        return round(price, self._price_decimals)

    def _fmt_price(self, price: float) -> str:
        if self._price_decimals == 0:
            return f"{price:,.0f}{self._currency_symbol}"
        return f"{self._currency_symbol}{price:,.{self._price_decimals}f}"

    def evaluate_entry(
        self,
        symbol: str,
        data: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Signal]:
        p = self.merge_params(params)
        existing_lot = (extra or {}).get("existing_lot")
        if existing_lot is not None and int(getattr(existing_lot, "qty", 0) or 0) > 0:
            self._diag(extra, note="이미 보유 중 → 중복 매수 제외")
            return None
        df = calculate_technical_indicators(data, min_bars=35)
        if df is None or len(df) < 35:
            self._diag(extra, note=f"일봉 데이터 부족 ({0 if df is None else len(df)}봉 < 35봉)")
            return None

        # Time-of-day volume correction: a live (stitched) candle carries only the volume traded so far,
        # so project it to a full-session estimate before comparing with the 20-day average.
        # During the opening grace window, skip projection so diagnostics don't display a wildly inflated ratio.
        intraday = self._intraday_volume_state(df, (extra or {}).get("now"))
        grace_min = max(0, int(p["intraday_grace_minutes"]))
        in_grace = intraday is not None and intraday["elapsed_min"] < grace_min
        vol_fraction = intraday["fraction"] if (intraday is not None and not in_grace) else 1.0
        if intraday is not None:
            if in_grace:
                self._diag(
                    extra,
                    note=(
                        f"장 초반 유예: 정규장 {intraday['elapsed_min']:.0f}/{intraday['total_min']:.0f}분 경과 "
                        f"(< {grace_min}분) → 거래량 판정 보류"
                    ),
                )
            else:
                self._diag(
                    extra,
                    note=(
                        f"장중 거래량 보정: 정규장 {intraday['elapsed_min']:.0f}/{intraday['total_min']:.0f}분 경과 · "
                        f"예상 누적 비율 {vol_fraction * 100:.0f}% → 예상 일 거래량 기준 판정"
                    ),
                )

        pattern_diag: Dict[str, Any] = {}
        pattern = detect_cup_and_handle(
            df=df,
            min_cup_bars=int(p["min_cup_bars"]),
            max_cup_bars=int(p["max_cup_bars"]),
            min_handle_bars=int(p["min_handle_bars"]),
            max_handle_bars=int(p["max_handle_bars"]),
            min_cup_depth=float(p["min_cup_depth"]),
            max_cup_depth=float(p["max_cup_depth"]),
            vol_breakout_mult=float(p["vol_breakout_mult"]),
            prior_gain_lookback=_PRIOR_GAIN_LOOKBACK_BARS,
            min_prior_gain=float(p["min_prior_gain"]),
            min_handle_depth=float(p["min_handle_depth"]),
            min_bottom_ratio=float(p["min_bottom_ratio"]),
            min_bottom_bars=int(p["min_bottom_bars"]),
            require_cup_volume_pattern=bool(p["require_cup_volume_pattern"]),
            max_rim_diff=float(p["max_rim_diff"]),
            peak_order=int(p["peak_order"]),
            pre_high_tol=float(p["pre_high_tol"]),
            wide_pre_high_tol=float(p["wide_pre_high_tol"]),
            curr_vol_fraction=vol_fraction,
            diag=pattern_diag,
        )
        if not pattern or not pattern.get("is_pattern"):
            detail = pattern_diag.get("reason") or "컵 깊이·대칭·핸들 조건 불충족"
            self._diag(extra, note=f"컵앤핸들 패턴 미검출: {detail}")
            return None
        bottom_pct = pattern.get("bottom_ratio_pct")
        bottom_part = f" · U자 바닥 {bottom_pct}%" if bottom_pct is not None else ""
        cup_pattern_payload: Dict[str, Any] = {
            "p1_date": pattern.get("p1_date"),
            "p1_price": self._round_price(float(pattern["p1_price"])),
            "cup_low_date": pattern.get("cup_low_date"),
            "cup_low_price": self._round_price(float(pattern["cup_low_price"])),
            "p2_date": pattern.get("p2_date"),
            "p2_price": self._round_price(float(pattern["p2_price"])),
            "handle_low_date": pattern.get("handle_low_date"),
            "handle_low_price": self._round_price(float(pattern["handle_low_price"])),
            "handle_end_date": pattern.get("handle_end_date"),
            "breakout_date": pattern.get("breakout_date"),
            "pivot_price": self._round_price(float(pattern["pivot_price"])),
            "target_price": self._round_price(float(pattern["target_price"])),
            "stop_loss_price": self._round_price(float(pattern["stop_loss_price"])),
            "cup_depth_pct": pattern.get("cup_depth_pct"),
            "handle_depth_pct": pattern.get("handle_depth_pct"),
            "bottom_ratio_pct": bottom_pct,
            "bottom_bars": pattern.get("bottom_bars"),
            "cup_vol_dryup": pattern.get("cup_vol_dryup"),
            "cup_vol_recovery": pattern.get("cup_vol_recovery"),
            "bottom_vol_ratio": pattern.get("bottom_vol_ratio"),
            "recovery_vol_ratio": pattern.get("recovery_vol_ratio"),
            "status": pattern.get("status"),
        }
        if isinstance((extra or {}).get("diagnostics"), dict):
            extra["diagnostics"]["cup_pattern"] = dict(cup_pattern_payload)
        self._diag(
            extra,
            note=(
                f"패턴 검출: 피봇 {self._fmt_price(float(pattern['pivot_price']))} · "
                f"컵 깊이 {pattern.get('cup_depth_pct')}% · 핸들 깊이 {pattern.get('handle_depth_pct')}%"
                f"{bottom_part} · 상태 {pattern.get('status')}"
            ),
        )

        is_breakout = bool(pattern["is_breakout"])
        status = str(pattern["status"])
        allow_near = bool(p["allow_near_pivot"])
        vol_ratio = float(pattern["vol_ratio"])
        vol_mult = float(p["vol_breakout_mult"])

        curr_price = float(df["close"].iloc[-1])
        pivot_price = float(pattern["pivot_price"])
        target_price = float(pattern["target_price"])

        cond_pivot = Condition(
            name="피봇 돌파",
            value=self._round_price(curr_price),
            threshold=self._round_price(pivot_price),
            op=">=",
            passed=is_breakout or (allow_near and status == "near_pivot"),
            desc="피봇 저항선 돌파 또는 허용된 근접 구간",
        )
        max_chase = float(p["max_chase_pct"])
        chase_pct = (curr_price / pivot_price - 1.0) if pivot_price > 0 else 0.0
        cond_chase = Condition(
            name="돌파 추격 상한(%)",
            value=round(chase_pct * 100.0, 2),
            threshold=round(max_chase * 100.0, 2),
            op="<=",
            passed=chase_pct <= max_chase,
            desc="피봇 대비 과도하게 오른 갭상승·급등 추격 매수 방지",
        )
        cond_target = Condition(
            name="목표가 여유",
            value=self._round_price(target_price),
            threshold=self._round_price(curr_price),
            op=">",
            passed=target_price > curr_price,
            desc="패턴 목표가가 현재가보다 높아야 함 (매수 직후 즉시 익절 방지)",
        )
        vol_desc = "20일 평균 대비 돌파 거래량 확인"
        if intraday is not None:
            vol_desc += f" (장중 예상 일 거래량 기준, 누적 비율 {vol_fraction * 100:.0f}%)"
        if in_grace:
            vol_desc = f"정규장 시작 {grace_min}분 전에는 장중 거래량 추정이 불안정하여 판정 보류"
        cond_vol = Condition(
            name="거래량 배수",
            value=round(vol_ratio, 2),
            threshold=round(vol_mult, 2),
            op=">=",
            passed=(not in_grace) and ((vol_ratio >= 1.0) if not is_breakout else (vol_ratio >= vol_mult)),
            desc=vol_desc,
        )
        conditions: List[Condition] = [cond_pivot, cond_chase, cond_target, cond_vol]

        ma60_now = float(df["ma60"].iloc[-1])
        if bool(p["require_trend_filter"]):
            conditions.append(
                Condition(
                    "추세 (종가 > MA60)",
                    self._round_price(curr_price),
                    self._round_price(ma60_now),
                    ">",
                    ma60_now > 0 and curr_price > ma60_now,
                    "60일 이동평균 위에서 형성된 상승 추세 내 컵만 매수",
                )
            )
        if bool(p["require_golden_cross"]) and len(df) >= 200 and "ma50" in df.columns and "ma200" in df.columns:
            ma50_now = float(df["ma50"].iloc[-1])
            ma200_now = float(df["ma200"].iloc[-1])
            ma200_prev = float(df["ma200"].iloc[-21]) if len(df) >= 220 else float(df["ma200"].iloc[0])
            ma200_rising = ma200_now >= ma200_prev
            gc_passed = ma200_now > 0 and ma50_now > ma200_now and ma200_rising
            gc_desc = "50일선이 200일선 위에 있고 200일선이 우상향(20봉 전 이상)일 때만 매수"
            if ma50_now > ma200_now and not ma200_rising:
                gc_desc = f"200일선 하향 추세 ({self._round_price(ma200_now)} < 20봉 전 {self._round_price(ma200_prev)})"
            conditions.append(
                Condition(
                    "정배열 (MA50 > MA200)",
                    self._round_price(ma50_now),
                    self._round_price(ma200_now),
                    ">",
                    gc_passed,
                    gc_desc,
                )
            )
        high_52w = float(df["high"].iloc[-_HIGH_52W_BARS:].max())
        max_dd = float(p["max_drawdown_from_52w_high"])
        dd_from_high = (1.0 - curr_price / high_52w) if high_52w > 0 else 0.0
        conditions.append(
            Condition(
                "52주 고점 대비 하락률(%)",
                round(dd_from_high * 100.0, 2),
                round(max_dd * 100.0, 2),
                "<=",
                dd_from_high <= max_dd,
                "장기 하락 추세 중 반등으로 만들어진 컵 제외",
            )
        )
        self._diag(extra, *conditions)
        if not all(c.passed for c in conditions):
            failed_names = [c.name for c in conditions if not c.passed]
            self._diag(extra, note=f"미추천 사유: {', '.join(failed_names)} 미충족")
            # Stage 1 evaluates yesterday's completed candle, so a stock near the pivot that only lacks
            # today's breakout/volume (or trend/52w-drawdown that clear at `pivot_price`) may trigger intraday.
            # Promote it to Stage 2 (KIS live quote) only when:
            # - the last bar is strictly the previous completed trading session (not stale/delayed data),
            # - every failed condition is resolvable if price reaches `pivot_price` intraday,
            # - price is within `_STAGE2_MAX_PIVOT_GAP_PCT` below the pivot, and
            # - the regular session is past the opening grace window.
            resolvable = set(_INTRADAY_RESOLVABLE_CONDS)
            if pivot_price > 0:
                if ma60_now > 0 and pivot_price > ma60_now:
                    resolvable.add("추세 (종가 > MA60)")
                dd_at_pivot = (1.0 - pivot_price / high_52w) if high_52w > 0 else 0.0
                if dd_at_pivot <= max_dd:
                    resolvable.add("52주 고점 대비 하락률(%)")
            if (
                extra is not None
                and extra.get("allow_stage2_candidate")
                and intraday is None
                and not is_breakout
                and set(failed_names) <= resolvable
                and pivot_price > 0
                and "date" in df.columns
            ):
                pivot_gap = (pivot_price - curr_price) / pivot_price
                now_dt = extra.get("now")
                expected_prev = last_closed_session(self.market.value, dt=now_dt).strftime("%Y-%m-%d")
                last_bar_date = str(df["date"].iloc[-1])[:10]
                if last_bar_date == expected_prev and 0.0 <= pivot_gap <= _STAGE2_MAX_PIVOT_GAP_PCT:
                    session = regular_session_elapsed_minutes(self.market.value, dt=now_dt)
                    if session is not None and session[0] >= grace_min:
                        extra["stage2_candidate"] = True
                        extra["stage2_pivot_gap"] = round(pivot_gap, 6)
                        self._diag(
                            extra,
                            note=(
                                f"장중 돌파 대기 후보 (피봇 대비 -{pivot_gap * 100:.1f}%) "
                                "→ Stage 2 실시간 시세 점검 대상 승격"
                            ),
                        )
            return None

        score = float(pattern["score"])
        if vol_ratio >= 2.0:
            score += 10.0
        elif vol_ratio >= 1.5:
            score += 5.0
        # Trend (close > MA60) is a hard filter above, so it earns no score bonus: a bonus that nearly every
        # trend-passing stock receives would push bare breakouts back over the threshold.
        score = min(100.0, score)

        threshold_score = float(p["buy_score_threshold"])
        cond_score = Condition("종합점수", round(score, 1), threshold_score, ">=", score >= threshold_score, "최소 점수 충족")
        conditions.append(cond_score)
        self._diag(extra, cond_score)
        if not cond_score.passed:
            self._diag(
                extra,
                note=f"미추천 사유: 종합점수 미달 ({score:.1f}점 < 기준 {threshold_score:.0f}점 · 림 대칭·거래량 건조 등 품질 가점 부족)",
            )
            return None

        budget = float(p[self._budget_param_key])
        qty = max(1, int(budget // curr_price)) if budget >= curr_price else 0
        if qty <= 0:
            self._diag(extra, note=f"종목당 예산({self._fmt_price(budget)})으로 1주({self._fmt_price(curr_price)}) 매수 불가")
            return None

        return Signal(
            action=SignalAction.BUY,
            algo_id=self.id,
            algo_version=self.version,
            symbol=symbol,
            market=self.market,
            price_type=PriceType.LIMIT,
            price=self._round_price(curr_price),
            qty=qty,
            conditions=conditions,
            score=score,
            reason_text=(
                f"컵앤핸들 피봇({self._fmt_price(pivot_price)}) {'돌파' if is_breakout else '근접'} "
                f"(컵 깊이 -{pattern['cup_depth_pct']}%, 거래량 {vol_ratio:.1f}x"
                f"{' 장중 예상' if intraday is not None else ''})"
            ),
            metadata={
                "target_price": self._round_price(target_price),
                "stop_loss_price": self._round_price(float(pattern["stop_loss_price"])),
                "pivot_price": self._round_price(pivot_price),
                # Same payload as the screening diagnostics so the screening chart and the
                # order-dialog overlay can never disagree about the same pattern.
                "cup_pattern": dict(cup_pattern_payload),
            },
        )

    def evaluate_exit(
        self,
        lot: Lot,
        data: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Signal]:
        if lot.qty <= 0 or lot.avg_price <= 0:
            return None
        p = self.merge_params(params)
        df = calculate_technical_indicators(data, min_bars=5)
        if df is None or df.empty:
            return None

        curr_price = float(df["close"].iloc[-1])
        pnl_rate = (curr_price - lot.avg_price) / lot.avg_price
        target_profit = float(p["target_profit_rate"])
        stop_loss = float(p["stop_loss_rate"])

        custom_stop = float(lot.algo_state.get("stop_loss_price", 0.0) or 0.0)
        custom_target = float(lot.algo_state.get("target_price", 0.0) or 0.0)

        conditions: List[Condition] = []
        reason = ""

        if pnl_rate <= stop_loss or (custom_stop > 0 and curr_price <= custom_stop):
            conditions.append(
                Condition("수익률(%)", round(pnl_rate * 100, 2), round(stop_loss * 100, 2), "<=", True, "손절 기준 도달")
            )
            reason = f"컵앤핸들 손절 도달 ({pnl_rate*100:+.1f}%)"
        elif pnl_rate >= target_profit or (custom_target > 0 and curr_price >= custom_target):
            conditions.append(
                Condition("수익률(%)", round(pnl_rate * 100, 2), round(target_profit * 100, 2), ">=", True, "목표 익절 도달")
            )
            reason = f"컵앤핸들 목표 익절 도달 ({pnl_rate*100:+.1f}%)"

        if not reason:
            return None

        state = lot.algo_state or {}
        exit_meta: Dict[str, Any] = {}
        if custom_target > 0:
            exit_meta["target_price"] = custom_target
        if custom_stop > 0:
            exit_meta["stop_loss_price"] = custom_stop
        if state.get("pivot_price"):
            exit_meta["pivot_price"] = float(state["pivot_price"])
        if isinstance(state.get("cup_pattern"), dict):
            exit_meta["cup_pattern"] = dict(state["cup_pattern"])

        return Signal(
            action=SignalAction.SELL,
            algo_id=self.id,
            algo_version=self.version,
            symbol=lot.symbol,
            market=self.market,
            price_type=PriceType.LIMIT,
            price=self._round_price(curr_price),
            qty=lot.qty,
            qty_ratio=1.0,
            conditions=conditions,
            score=100.0,
            reason_text=reason,
            lot_id=lot.lot_id,
            metadata=exit_meta,
        )


@register_algorithm
class USCupAndHandleAlgorithm(KRCupAndHandleAlgorithm):
    id = "us_cup_and_handle"
    version = "1.1.0"
    icon = "☕"
    name = "☕ 컵앤핸들 돌파 (Cup & Handle)"
    description = (
        "미국 주식/ETF 대상 U자형 바닥(컵)과 얕은 조정(핸들) 이후 거래량 증가와 함께 피봇 저항선을 돌파할 때 매수하고, "
        "목표 익절·손절·핸들 저점 이탈 시 청산합니다. 장중에는 경과 시간 기준 예상 일 거래량으로 돌파를 확인합니다."
    )
    market = Market.US
    _budget_param_key = "budget_per_stock_usd"
    _price_decimals = 2
    _currency_symbol = "$"
    params_schema = _shared_param_specs() + [
        ParamSpec("budget_per_stock_usd", "종목당 기본 예산(USD)", "float", 500.0, "1회 진입 시 배정 예산 ($)", 100.0, 50_000.0, 100.0),
    ]
