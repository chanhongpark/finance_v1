"""
KR & US Smart Money Concepts (SMC) 4-Stage Reversal Algorithm.

Stages:
  1) Liquidity Sweep below prior swing low / equal lows with long lower wick & quick reclaim
  2) CHoCH (Change of Character): close breakout above the most recent Lower High
  3) Institutional footprint: Order Block (last bearish candle before impulse) + FVG (3-candle gap)
  4) Pullback LIMIT entry at FVG/OB zone (supports pre-placed limit orders), SL below OB low, TP at prior major high
"""
from __future__ import annotations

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
from core.indicators import calculate_technical_indicators, detect_htf_bos, detect_smc_setup
from core.ledger.models import Lot
from core.market_calendar import last_closed_session, regular_session_elapsed_minutes


def _shared_smc_param_specs() -> List[ParamSpec]:
    return [
        ParamSpec("swing_order", "스윙 고/저점 판정 봉수", "int", 3, "좌우 몇 개 봉 기준으로 스윙 고점·저점을 판정할지 설정", 1, 7, 1),
        ParamSpec("sweep_lookback", "지지선 탐색 기간(봉)", "int", 60, "직전 저점 또는 동일 저점(Equal Lows) 탐색 기간", 15, 180, 5),
        ParamSpec("eq_low_tol", "동일 저점 허용 오차", "float", 0.015, "2회 지지(Equal Lows)로 인정할 가격 차이 비율 (0.015 = 1.5%)", 0.003, 0.05, 0.005),
        ParamSpec("min_lower_wick_ratio", "최소 아래꼬리 비율", "float", 0.40, "스윕 캔들 전체 길이 대비 아래꼬리 하한 비율", 0.15, 0.80, 0.05),
        ParamSpec("max_sweep_depth", "최대 스윕 깊이", "float", 0.05, "지지선 하향 이탈 최대 허용폭 (초과 시 추세 붕괴로 제외)", 0.01, 0.15, 0.01),
        ParamSpec("reclaim_max_bars", "지지선 복귀 유예(봉)", "int", 2, "지지선 이탈 후 종가 기준 복귀까지 허용하는 봉 수", 0, 5, 1),
        ParamSpec("choch_max_bars", "CHoCH 돌파 제한(봉)", "int", 20, "유동성 스윕 후 직전 고점(Lower High) 돌파까지 허용 봉 수", 3, 60, 1),
        ParamSpec("min_fvg_pct", "FVG 최소 갭 비율", "float", 0.005, "연속 3캔들 가격 불균형(FVG) 최소 폭 비율 (0.005 = 0.5%)", 0.001, 0.05, 0.001),
        ParamSpec("require_fvg", "FVG 동반 필수", "bool", True, "유효한 FVG(시초가 갭 제외·몸통 확장)가 동반될 때만 셋업 인정"),
        ParamSpec("max_gap_ratio", "시초가 갭 필터 임계치", "float", 0.02, "가운데 임펄스 캔들 시초가가 1번 캔들 고점 대비 이 비율을 초과해 점프하면 가짜 FVG로 제외 (0.02 = 2%)", 0.005, 0.10, 0.005),
        ParamSpec("max_pullback_wait_bars", "눌림목 대기 한도(봉)", "int", 12, "CHoCH 돌파 이후 눌림목 지정가 대기 유효 기간(봉)", 3, 60, 1),
        ParamSpec("max_entry_gap_pct", "현재가·진입가 최대 괴리율", "float", 0.15, "진입가가 현재가 대비 이 비율 이상 낮으면 비현실적 지정가로 제외 (0.15 = -15%, 0 = 비활성)", 0.0, 0.50, 0.01),
        ParamSpec("max_ob_fvg_gap_pct", "OB·FVG 최대 괴리율", "float", 0.10, "OB 상단과 FVG 하단 간격이 이 비율을 초과하면 단절된 임펄스로 제외 (0.10 = 10%, 0 = 비활성)", 0.0, 0.50, 0.01),
        ParamSpec(
            "entry_zone_mode",
            "진입 구간 기준",
            "select",
            "ob_top",
            "지정가 매수 가격 산출 방식 (ob_top: OB 상단, overlap: max(OB상단, FVG중간), fvg_mid/fvg_top)",
            options=["ob_top", "overlap", "fvg_mid", "fvg_top"],
        ),
        ParamSpec("sl_buffer_pct", "손절 버퍼 비율(폴백)", "float", 0.005, "ATR 배수가 0일 때 오더블록(OB) 최저점 아래 추가 손절 여유 비율", 0.0, 0.05, 0.005),
        ParamSpec("atr_period", "ATR 기간(봉)", "int", 14, "손절 버퍼 및 트레일링 스탑에 사용할 ATR 기간", 5, 50, 1),
        ParamSpec("sl_atr_mult", "손절 ATR 버퍼 배수", "float", 0.5, "0 초과 시 OB 저점에서 ATR × 배수만큼 차감해 손절가 산출 (0 = 고정 비율 sl_buffer_pct 사용)", 0.0, 4.0, 0.1),
        ParamSpec("min_rr_ratio", "최소 손익비 (R:R)", "float", 2.0, "목표 수익폭 ÷ 손절폭 최소 기준", 1.0, 6.0, 0.2),
        ParamSpec("tp_lookback", "목표가 탐색 기간(봉)", "int", 120, "직전 주요 고점(TP)을 탐색할 과거 봉 수", 30, 250, 10),
        ParamSpec("vol_confirm_mult", "거래량 가점 배수", "float", 1.3, "CHoCH 돌파 봉 거래량이 20일 평균의 이 배수 이상이면 점수 가점", 1.0, 4.0, 0.1),
        ParamSpec("min_trading_value", "최소 20일 평균 거래대금", "float", 0.0, "유동성 최소 필터 (0 = 비활성, 권장: 국내 100억 원 / 미국 1,000만 달러)", 0.0, 100_000_000_000.0, 1_000_000.0),
        ParamSpec("require_uptrend_ma", "상위 추세 이평선(봉)", "int", 0, "종가가 해당 이동평균 이상일 때만 추천 (0 = 미사용, 권장: 120 또는 200)", 0, 250, 10),
        ParamSpec("htf_bos_swing_order", "주봉 BOS 스윙 봉수", "int", 2, "주봉(상위 추세) 스윙 고/저점 판정 좌우 주수", 1, 5, 1),
        ParamSpec("htf_bos_penalty", "주봉 하락 BOS 감점", "int", 10, "최근 4주 내 주봉 하락 BOS 발생 시 종합점수 감점 (0 = 경고만 표시)", 0, 30, 5),
        ParamSpec("htf_bos_bonus", "주봉 상승 BOS 가점", "int", 5, "최근 4주 내 주봉 상승 BOS 추세 정렬 시 종합점수 가점 (0 = 가점 없음)", 0, 20, 5),
        ParamSpec("hard_stop_buffer_pct", "장중 하드 스탑 버퍼", "float", 0.03, "장중 저가가 손절가 대비 이 비율만큼 추가 이탈 시 즉시 청산 (0 = 비활성, 기본 3%)", 0.0, 0.15, 0.01),
        ParamSpec("breakeven_trigger_ratio", "본전 스탑 발동 비율", "float", 0.60, "목표 수익폭의 이 비율 이상 도달 후 복귀 시 본전(평단가) 청산 (0 = 비활성, 기본 60%)", 0.0, 0.95, 0.05),
        ParamSpec("partial_tp_ratio", "1차 목표가 분할 익절 비율", "float", 0.5, "1차 목표가 도달 시 청산할 수량 비율 (1.0 = 전량 고정 익절, 0.5 = 50% 익절 후 잔여 ATR 트레일링)", 0.1, 1.0, 0.1),
        ParamSpec("trailing_atr_mult", "ATR 트레일링 스탑 배수", "float", 2.0, "1차 분할 익절 이후 보유 중 최고가 대비 ATR × 배수 하락 시 청산 (0 = 비활성)", 0.0, 6.0, 0.25),
        ParamSpec("max_hold_bars", "시간 손절 보유 한도(봉)", "int", 30, "진입 후 목표가·손절가 미도달 횡보 시 강제 청산(Time Stop) 거래일수 (0 = 비활성)", 0, 120, 5),
        ParamSpec("target_profit_rate", "기본 목표 익절률(폴백)", "float", 0.10, "저장된 목표가가 없는 수동 Lot의 기본 익절률", 0.03, 0.50, 0.01),
        ParamSpec("stop_loss_rate", "기본 손절률(폴백)", "float", -0.05, "저장된 손절가가 없는 수동 Lot의 기본 손절률", -0.20, -0.01, 0.005),
        ParamSpec("buy_score_threshold", "최소 매수 점수", "int", 65, "매수 추천 최소 종합 점수", 0, 100, 5),
    ]


@register_algorithm
class KRSMCAlgorithm(Algorithm):
    id = "kr_smc"
    version = "1.0.0"
    icon = "🧲"
    name = "🧲 SMC 유동성 스윕 (OB·FVG)"
    description = (
        "1단계 유동성 사냥(직전 저점 스윕+아래꼬리 복귀) → 2단계 추세 전환(CHoCH 돌파) → "
        "3단계 오더블록(OB)·가격불균형(FVG) 구간 탐지 → 4단계 눌림목 지정가 진입(대기 포함)·"
        "OB 저점 손절·직전 주요 고점 익절 전략입니다. 거래량 배수는 가점으로 반영합니다."
    )
    market = Market.KR
    _budget_param_key: str = "budget_per_stock_krw"
    _price_decimals: int = 0
    _currency_symbol: str = "원"
    params_schema = _shared_smc_param_specs() + [
        ParamSpec("budget_per_stock_krw", "종목당 기본 예산(원)", "float", 500_000.0, "1회 진입 시 배정 예산", 100_000.0, 20_000_000.0, 100_000.0),
    ]

    def _round_price(self, price: float) -> float:
        p = float(price)
        if self._price_decimals > 0:
            return round(p, self._price_decimals)
        # KRX tick size rounding (KOSPI/KOSDAQ unified since 2023)
        if p < 2_000:
            tick = 1
        elif p < 5_000:
            tick = 5
        elif p < 20_000:
            tick = 10
        elif p < 50_000:
            tick = 50
        elif p < 200_000:
            tick = 100
        elif p < 500_000:
            tick = 500
        else:
            tick = 1_000
        return float(round(p / tick) * tick)

    def _fmt_price(self, price: float) -> str:
        if self._price_decimals == 0:
            return f"{price:,.0f}{self._currency_symbol}"
        return f"{self._currency_symbol}{price:,.{self._price_decimals}f}"

    def _build_smc_payload(self, pattern: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(pattern)
        for key in (
            "support_low",
            "sweep_low",
            "choch_level",
            "ob_low",
            "ob_high",
            "fvg_low",
            "fvg_high",
            "fvg_mid",
            "entry_price",
            "stop_loss_price",
            "target_price",
        ):
            val = payload.get(key)
            if isinstance(val, (int, float)):
                payload[key] = self._round_price(float(val))
        return payload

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

        df = calculate_technical_indicators(data, atr_period=int(p["atr_period"]), min_bars=25)
        if df is None or len(df) < 25:
            self._diag(extra, note=f"일봉 데이터 부족 ({0 if df is None else len(df)}봉 < 25봉)")
            return None

        pattern_diag: Dict[str, Any] = {}
        pattern = detect_smc_setup(
            df=df,
            swing_order=int(p["swing_order"]),
            sweep_lookback=int(p["sweep_lookback"]),
            eq_low_tol=float(p["eq_low_tol"]),
            min_lower_wick_ratio=float(p["min_lower_wick_ratio"]),
            max_sweep_depth=float(p["max_sweep_depth"]),
            reclaim_max_bars=int(p["reclaim_max_bars"]),
            choch_max_bars=int(p["choch_max_bars"]),
            min_fvg_pct=float(p["min_fvg_pct"]),
            require_fvg=bool(p["require_fvg"]),
            max_gap_ratio=float(p["max_gap_ratio"]),
            max_pullback_wait_bars=int(p["max_pullback_wait_bars"]),
            max_entry_gap_pct=float(p["max_entry_gap_pct"]),
            max_ob_fvg_gap_pct=float(p["max_ob_fvg_gap_pct"]),
            entry_zone_mode=str(p["entry_zone_mode"]),
            sl_buffer_pct=float(p["sl_buffer_pct"]),
            atr_period=int(p["atr_period"]),
            sl_atr_mult=float(p["sl_atr_mult"]),
            min_rr_ratio=float(p["min_rr_ratio"]),
            tp_lookback=int(p["tp_lookback"]),
            vol_confirm_mult=float(p["vol_confirm_mult"]),
            min_trading_value=float(p["min_trading_value"]),
            require_uptrend_ma=int(p["require_uptrend_ma"]),
            diag=pattern_diag,
        )
        if not pattern or not pattern.get("is_pattern"):
            detail = pattern_diag.get("reason") or "SMC 4단계 조건 불충족"
            self._diag(extra, note=f"SMC 셋업 미검출: {detail}")
            if (
                extra is not None
                and extra.get("allow_stage2_candidate")
                and pattern_diag.get("stage2_candidate")
                and "date" in df.columns
            ):
                now_dt = extra.get("now")
                expected_prev = last_closed_session(self.market.value, dt=now_dt).strftime("%Y-%m-%d")
                last_bar_date = str(df["date"].iloc[-1])[:10]
                if last_bar_date == expected_prev and regular_session_elapsed_minutes(self.market.value, dt=now_dt) is not None:
                    gap = float(pattern_diag.get("stage2_gap", 1.0))
                    extra["stage2_candidate"] = True
                    extra["stage2_pivot_gap"] = round(gap, 6)
                    self._diag(
                        extra,
                        note=(
                            f"장중 CHoCH 돌파 대기 후보 (직전 고점 대비 -{gap * 100:.1f}%) "
                            "→ Stage 2 실시간 시세 점검 대상 승격"
                        ),
                    )
            return None

        smc_payload = self._build_smc_payload(pattern)
        if isinstance((extra or {}).get("diagnostics"), dict):
            extra["diagnostics"]["smc_pattern"] = dict(smc_payload)

        entry_price = float(smc_payload["entry_price"])
        stop_loss_price = float(smc_payload["stop_loss_price"])
        target_price = float(smc_payload["target_price"])
        choch_level = float(smc_payload["choch_level"])

        # Re-verify R:R after tick-size / decimal rounding (prevents low-price KRX rounding drift)
        min_rr = float(p["min_rr_ratio"])
        if entry_price <= stop_loss_price or stop_loss_price <= 0:
            self._diag(extra, note="미추천 사유: 호가 반올림 후 진입가·손절가 구간 역전")
            return None
        rounded_risk = entry_price - stop_loss_price
        rr_ratio = round((target_price - entry_price) / rounded_risk, 2)
        smc_payload["rr_ratio"] = rr_ratio
        smc_payload["risk_pct"] = round((rounded_risk / entry_price) * 100.0, 2)
        if isinstance((extra or {}).get("diagnostics"), dict):
            extra["diagnostics"]["smc_pattern"] = dict(smc_payload)
        if rr_ratio < min_rr:
            self._diag(extra, note=f"미추천 사유: 호가 반올림 후 손익비 미달 (R:R {rr_ratio:.2f} < 기준 {min_rr:.2f})")
            return None

        score = float(smc_payload["score"])
        htf_bos = detect_htf_bos(df, swing_order=int(p["htf_bos_swing_order"]))
        htf_state = str(htf_bos.get("state") or "insufficient")
        htf_recent = bool(htf_bos.get("is_recent"))
        htf_bars_ago = htf_bos.get("bars_ago")
        htf_delta = 0
        if htf_state == "bearish" and htf_recent:
            htf_delta = -max(0, int(p["htf_bos_penalty"]))
            htf_label = f"⚠️ 하락 BOS ({htf_bars_ago}주 전)"
        elif htf_state == "bullish" and htf_recent:
            htf_delta = max(0, int(p["htf_bos_bonus"]))
            htf_label = f"🟢 상승 BOS ({htf_bars_ago}주 전)"
        elif htf_state == "bearish":
            htf_label = f"하락 BOS (이전, {htf_bars_ago}주 전)"
        elif htf_state == "bullish":
            htf_label = f"상승 BOS (이전, {htf_bars_ago}주 전)"
        elif htf_state == "neutral":
            htf_label = "중립 (구조 미돌파)"
        else:
            htf_label = "주봉 데이터 부족"

        if htf_delta != 0:
            score = max(0.0, min(100.0, score + htf_delta))
        score_grade = "A" if score >= 80 else ("B" if score >= 65 else "C")
        smc_payload["score"] = int(round(score))
        smc_payload["score_grade"] = score_grade
        smc_payload["htf_bos"] = dict(htf_bos)
        smc_payload["htf_bos_delta"] = int(htf_delta)
        smc_payload["htf_bos_label"] = htf_label
        if isinstance((extra or {}).get("diagnostics"), dict):
            extra["diagnostics"]["smc_pattern"] = dict(smc_payload)

        status = str(smc_payload["status"])
        status_label = "눌림목 구간 도달" if status == "in_zone" else "지정가 대기"
        vol_ratio = float(smc_payload["vol_ratio"])
        vol_confirmed = bool(smc_payload["vol_confirmed"])

        self._diag(
            extra,
            note=(
                f"SMC 검출 ({status_label}): 스윕 {self._fmt_price(float(smc_payload['sweep_low']))} · "
                f"CHoCH {self._fmt_price(choch_level)} 돌파 · 진입 {self._fmt_price(entry_price)} · "
                f"손절 {self._fmt_price(stop_loss_price)} · 목표 {self._fmt_price(target_price)} · "
                f"R:R {rr_ratio:.2f} · CHoCH 거래량 {vol_ratio:.1f}x"
                f"{' (고거래량 가점)' if vol_ratio >= 1.5 else ''} · "
                f"주봉 BOS {htf_label}"
                f"{f' ({htf_delta:+d}점)' if htf_delta != 0 else ''} · "
                f"등급 {score_grade}"
            ),
        )

        conditions: List[Condition] = [
            Condition(
                name="유동성 스윕",
                value=f"-{smc_payload['sweep_depth_pct']}% / 꼬리 {smc_payload['lower_wick_ratio_pct']}%",
                threshold=f"이탈≤{float(p['max_sweep_depth']) * 100:.1f}% / 꼬리≥{float(p['min_lower_wick_ratio']) * 100:.0f}%",
                op="✓",
                passed=True,
                desc="직전 저점(지지선) 하향 이탈 후 긴 아래꼬리로 복귀 확인",
            ),
            Condition(
                name="CHoCH 돌파",
                value=self._round_price(choch_level),
                threshold=str(smc_payload.get("choch_date") or ""),
                op="돌파",
                passed=True,
                desc="직전 하락 파동의 고점(Lower High) 종가 돌파 확인",
            ),
            Condition(
                name="OB/FVG 영역",
                value=(
                    f"OB {self._fmt_price(float(smc_payload['ob_low']))}~{self._fmt_price(float(smc_payload['ob_high']))}"
                    + (
                        f" / FVG {self._fmt_price(float(smc_payload['fvg_low']))}~{self._fmt_price(float(smc_payload['fvg_high']))}"
                        if smc_payload.get("fvg_low") is not None
                        else " / FVG 없음"
                    )
                ),
                threshold=status_label,
                op="지정가",
                passed=True,
                desc="기관 매집 흔적(OB/FVG) 기반 눌림목 지정가 진입 구간",
            ),
            Condition(
                name="손익비(R:R)",
                value=round(rr_ratio, 2),
                threshold=round(float(p["min_rr_ratio"]), 2),
                op=">=",
                passed=rr_ratio >= float(p["min_rr_ratio"]),
                desc="목표 수익폭 대비 손절폭 비율",
            ),
            Condition(
                name="CHoCH 거래량(가점)",
                value=round(vol_ratio, 2),
                threshold=round(float(p["vol_confirm_mult"]), 2),
                op=">=",
                passed=True,
                desc="필수 조건이 아닌 점수 가점 항목 (+10점)",
            ),
            Condition(
                name="주봉 BOS(상위 추세)",
                value=htf_label,
                threshold=f"점수 {htf_delta:+d}" if htf_delta != 0 else "점수 변동 없음",
                op="참고",
                passed=True,
                desc="최근 4주 내 주봉 하락 BOS 시 역추세 경고 및 감점, 상승 BOS 시 가점",
            ),
        ]

        threshold_score = float(p["buy_score_threshold"])
        cond_score = Condition(
            name="종합점수",
            value=round(score, 1),
            threshold=threshold_score,
            op=">=",
            passed=score >= threshold_score,
            desc="SMC 셋업 최소 종합 점수 충족",
        )
        conditions.append(cond_score)
        self._diag(extra, *conditions)

        if not cond_score.passed:
            self._diag(extra, note=f"미추천 사유: 종합점수 미달 ({score:.1f}점 < 기준 {threshold_score:.0f}점)")
            return None

        budget = float(p[self._budget_param_key])
        qty = max(1, int(budget // entry_price)) if budget >= entry_price and entry_price > 0 else 0
        if qty <= 0:
            self._diag(extra, note=f"종목당 예산({self._fmt_price(budget)})으로 1주({self._fmt_price(entry_price)}) 매수 불가")
            return None

        return Signal(
            action=SignalAction.BUY,
            algo_id=self.id,
            algo_version=self.version,
            symbol=symbol,
            market=self.market,
            price_type=PriceType.LIMIT,
            price=entry_price,
            qty=qty,
            conditions=conditions,
            score=score,
            reason_text=(
                f"SMC {status_label} 지정가 {self._fmt_price(entry_price)} "
                f"(CHoCH {self._fmt_price(choch_level)}, R:R {rr_ratio:.1f}"
                f"{', ⚠️주봉 하락 BOS' if (htf_state == 'bearish' and htf_recent) else ''})"
            ),
            metadata={
                "target_price": target_price,
                "stop_loss_price": stop_loss_price,
                "smc_pattern": dict(smc_payload),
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
        atr_period = int(p["atr_period"])
        df = calculate_technical_indicators(data, atr_period=atr_period, min_bars=5)
        if df is None or df.empty:
            return None

        curr_price = float(df["close"].iloc[-1])
        curr_low = float(df["low"].iloc[-1]) if "low" in df.columns else curr_price
        curr_atr = float(df["atr"].iloc[-1]) if "atr" in df.columns else 0.0
        pnl_rate = (curr_price - lot.avg_price) / lot.avg_price
        fallback_tp = float(p["target_profit_rate"])
        fallback_sl = float(p["stop_loss_rate"])
        hard_stop_buf = max(0.0, float(p["hard_stop_buffer_pct"]))
        be_ratio = max(0.0, float(p["breakeven_trigger_ratio"]))
        partial_tp_ratio = min(1.0, max(0.1, float(p["partial_tp_ratio"])))
        trailing_atr_mult = max(0.0, float(p["trailing_atr_mult"]))

        state = lot.algo_state or {}
        custom_stop = float(state.get("stop_loss_price", 0.0) or 0.0)
        custom_target = float(state.get("target_price", 0.0) or 0.0)
        exit_stage = int(state.get("exit_stage", 0) or 0)

        held_df = df.iloc[0:0]
        if lot.buy_date and "date" in df.columns:
            buy_date_str = str(lot.buy_date)[:10]
            held_df = df[df["date"].astype(str).str[:10] >= buy_date_str]
        highest_high = (
            float(held_df["high"].astype(float).max())
            if (not held_df.empty and "high" in held_df.columns)
            else (float(df["high"].iloc[-1]) if "high" in df.columns else curr_price)
        )

        # Break-even Stop: if price reached `be_ratio` of the way to target since buy_date (or 1st partial TP done),
        # raise stop floor to avg_price.
        be_active = False
        eff_stop = custom_stop
        if exit_stage >= 1 and (eff_stop <= 0 or lot.avg_price > eff_stop):
            eff_stop = lot.avg_price
            be_active = True
        elif be_ratio > 0 and custom_target > lot.avg_price and not held_df.empty and "high" in held_df.columns:
            be_trigger_px = lot.avg_price + (custom_target - lot.avg_price) * be_ratio
            if highest_high >= be_trigger_px:
                if eff_stop <= 0 or lot.avg_price > eff_stop:
                    eff_stop = lot.avg_price
                    be_active = True

        # ATR Trailing Stop (active after 1st partial TP, i.e., exit_stage >= 1)
        trail_stop_px = 0.0
        trail_active = False
        if exit_stage >= 1 and trailing_atr_mult > 0 and curr_atr > 0 and highest_high > 0:
            trail_stop_px = highest_high - trailing_atr_mult * curr_atr
            if trail_stop_px > eff_stop:
                eff_stop = trail_stop_px
                trail_active = True

        conditions: List[Condition] = []
        reason = ""
        is_urgent_exit = False
        sell_qty = int(lot.qty)
        qty_ratio = 1.0
        next_exit_stage: Optional[int] = None

        max_hold_bars = int(p["max_hold_bars"])
        bars_held = 0
        if max_hold_bars > 0 and lot.buy_date and "date" in df.columns:
            buy_date_str = str(lot.buy_date)[:10]
            bars_held = int((df["date"].astype(str).str[:10] > buy_date_str).sum())

        hard_stop_px = custom_stop * (1.0 - hard_stop_buf) if (custom_stop > 0 and hard_stop_buf > 0) else 0.0
        if hard_stop_px > 0 and curr_low <= hard_stop_px:
            conditions.append(
                Condition("장중 저가(하드스탑)", self._round_price(curr_low), self._round_price(hard_stop_px), "<=", True, "급락 방어 하드 스탑 도달")
            )
            reason = f"SMC 하드 스탑 도달 (저가 {self._fmt_price(curr_low)} ≤ {self._fmt_price(hard_stop_px)}, {pnl_rate * 100:+.1f}%)"
            is_urgent_exit = True
        elif (eff_stop > 0 and curr_price <= eff_stop) or (eff_stop <= 0 and pnl_rate <= fallback_sl):
            if trail_active and eff_stop == trail_stop_px:
                conditions.append(
                    Condition(
                        "ATR 트레일링 스탑",
                        self._round_price(curr_price),
                        self._round_price(trail_stop_px),
                        "<=",
                        True,
                        f"고점 대비 {trailing_atr_mult:.2f}×ATR 하락 추적 손절",
                    )
                )
                reason = (
                    f"SMC ATR 트레일링 스탑 도달 "
                    f"(고점 {self._fmt_price(highest_high)} - {trailing_atr_mult:.2f}×ATR = {self._fmt_price(trail_stop_px)}, "
                    f"{pnl_rate * 100:+.1f}%)"
                )
            elif be_active and eff_stop == lot.avg_price:
                conditions.append(
                    Condition("본전 스탑", self._round_price(curr_price), self._round_price(eff_stop), "<=", True, "수익권 도달 후 본전 복귀 청산")
                )
                reason = f"SMC 본전 스탑 도달 ({pnl_rate * 100:+.1f}%)"
            else:
                ref = self._round_price(eff_stop) if eff_stop > 0 else round(fallback_sl * 100, 2)
                val = self._round_price(curr_price) if eff_stop > 0 else round(pnl_rate * 100, 2)
                conditions.append(
                    Condition("OB 손절가" if eff_stop > 0 else "수익률(%)", val, ref, "<=", True, "OB 저점 손절 도달")
                )
                reason = f"SMC 손절 도달 ({pnl_rate * 100:+.1f}%)"
            is_urgent_exit = True
        elif exit_stage == 0 and (
            (custom_target > 0 and curr_price >= custom_target) or (custom_target <= 0 and pnl_rate >= fallback_tp)
        ):
            ref = self._round_price(custom_target) if custom_target > 0 else round(fallback_tp * 100, 2)
            val = self._round_price(curr_price) if custom_target > 0 else round(pnl_rate * 100, 2)
            use_partial = partial_tp_ratio < 1.0 and trailing_atr_mult > 0 and int(lot.qty) >= 2
            if use_partial:
                sell_qty = max(1, int(lot.qty * partial_tp_ratio))
                if sell_qty >= int(lot.qty):
                    sell_qty = int(lot.qty) - 1
                qty_ratio = round(sell_qty / float(lot.qty), 4)
                next_exit_stage = 1
                conditions.append(
                    Condition("1차 목표가 익절", val, ref, ">=", True, "분할 익절 후 잔여 수량 ATR 트레일링 전환")
                )
                reason = (
                    f"SMC 1차 분할 익절 ({int(round(qty_ratio * 100))}%, "
                    f"잔여 ATR 트레일링 전환, {pnl_rate * 100:+.1f}%)"
                )
            else:
                conditions.append(
                    Condition("주요고점 익절가" if custom_target > 0 else "수익률(%)", val, ref, ">=", True, "목표 익절 도달")
                )
                reason = f"SMC 목표 익절 도달 ({pnl_rate * 100:+.1f}%)"
        elif exit_stage == 0 and max_hold_bars > 0 and bars_held >= max_hold_bars:
            conditions.append(
                Condition("보유 거래일수", bars_held, max_hold_bars, ">=", True, "횡보 기간 초과 시간 손절 (Time Stop)")
            )
            reason = f"SMC 시간 손절 ({bars_held}봉 ≥ {max_hold_bars}봉, {pnl_rate * 100:+.1f}%)"
            is_urgent_exit = True

        if not reason:
            return None

        # KR supports MARKET sells for guaranteed stop-loss fills on gap-downs.
        # US KIS Open API does not support MARKET sells, so apply a 1% downside-buffered LIMIT price.
        if is_urgent_exit:
            if self.market == Market.KR:
                exit_price_type = PriceType.MARKET
                exit_price = self._round_price(curr_price)
            else:
                exit_price_type = PriceType.LIMIT
                exit_price = self._round_price(curr_price * 0.99)
        else:
            exit_price_type = PriceType.LIMIT
            exit_price = self._round_price(curr_price)

        exit_meta: Dict[str, Any] = {}
        if custom_target > 0:
            exit_meta["target_price"] = custom_target
        if custom_stop > 0:
            exit_meta["stop_loss_price"] = custom_stop
        if isinstance(state.get("smc_pattern"), dict):
            exit_meta["smc_pattern"] = dict(state["smc_pattern"])
        if next_exit_stage is not None:
            exit_meta["next_exit_stage"] = next_exit_stage

        return Signal(
            action=SignalAction.SELL,
            algo_id=self.id,
            algo_version=self.version,
            symbol=lot.symbol,
            market=self.market,
            price_type=exit_price_type,
            price=exit_price,
            qty=sell_qty,
            qty_ratio=qty_ratio,
            conditions=conditions,
            score=100.0,
            reason_text=reason,
            lot_id=lot.lot_id,
            metadata=exit_meta,
        )


@register_algorithm
class USSMCAlgorithm(KRSMCAlgorithm):
    id = "us_smc"
    version = "1.0.0"
    icon = "🧲"
    name = "🧲 SMC 유동성 스윕 (OB·FVG)"
    description = (
        "미국 주식/ETF 대상 1단계 유동성 사냥(직전 저점 스윕+아래꼬리 복귀) → 2단계 추세 전환(CHoCH 돌파) → "
        "3단계 오더블록(OB)·가격불균형(FVG) 구간 탐지 → 4단계 눌림목 지정가 진입(대기 포함)·"
        "OB 저점 손절·직전 주요 고점 익절 전략입니다. 거래량 배수는 가점으로 반영합니다."
    )
    market = Market.US
    _budget_param_key = "budget_per_stock_usd"
    _price_decimals = 2
    _currency_symbol = "$"
    params_schema = _shared_smc_param_specs() + [
        ParamSpec("budget_per_stock_usd", "종목당 기본 예산(USD)", "float", 500.0, "1회 진입 시 배정 예산 ($)", 100.0, 50_000.0, 100.0),
    ]
