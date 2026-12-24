"""
KR Fujimoto Shigeru 1:2:6 Split-Entry & Split-Exit Algorithm (R4.4, R15).

Entry stages (1 : 2 : 6 = total 9 units):
- Fundamental gate (all stages, KR default on): 3증 = 매출 증가 · 영업이익 증가(흑자) · 현금 DPS 증가
  from Naver Finance annual financials. Missing/unverifiable fundamentals block the entry (fail-closed).
- Stage 1 (1/9): RSI(14) oversold rebound (prev <= 30 and curr > 30, or curr <= 32 turning up)
- Stage 2 (2/9): MACD bullish momentum (macd_hist > 0 and macd_hist >= prev_macd_hist)
  + close >= SMA(stage2_ma_period, default 20) (이평선 회복 확인)
  + price >= lot avg * (1 + max_add_drawdown) (맹목적 물타기 방지)
- Stage 3 (6/9): Ichimoku Cloud breakout (close > cloud_top) + Tenkan > Kijun
  + price >= lot avg * (1 + max_add_drawdown)

Exit stages (reverse 1 : 2 : 6, migrated from dalpan_kis/core/indicators.py):
- Exit 1 (1/9): RSI(14) overbought >= 70 then drops below 70 (or profit >= 3% & RSI turning down below tenkan)
- Exit 2 (2/9): MACD Dead Cross (macd_hist < 0)
- Exit 3 (6/9, all remaining): Close breaks below Ichimoku cloud_bottom (entry_stage >= 3),
  stop loss, or close breaks below kijun_sen after Exit 2 (when exit3_kijun_break is enabled)

Exit gating by entry stage:
- Cloud-bottom exit applies only once Stage 3 (cloud breakout) has been entered. Stage 1/2 entries
  happen below the cloud by design, so "below cloud_bottom" is not a trend-end signal for them.
- The "MACD was positive within the last 10 bars and is now negative" fallback applies only once
  Stage 2 (MACD golden cross) has been entered. A fresh MACD cross-down still counts at any stage.
- Emergency stop loss applies at every stage and protects Stage 1/2 positions.

Once any split exit has been executed on a lot (exit_stage > 0), no further split-buy stages are
recommended for that lot; otherwise a later full position would keep a stale exit_stage and skip
the 1st/2nd partial exits.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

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
from core.data.fundamentals import evaluate_three_up
from core.indicators import calculate_technical_indicators
from core.ledger.models import Lot
from core.market_calendar import last_closed_session, regular_session_elapsed_minutes


_TREND_INDICATOR_MIN_BARS = 26  # Kijun-sen (26) & MACD slow EMA (26)
_ICHIMOKU_CLOUD_MIN_BARS = 78  # Senkou Span B (52) shifted forward (26)


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def _common_entry_params(require_three_up_default: bool) -> List[ParamSpec]:
    return [
        ParamSpec("rsi_oversold", "1단계 RSI 과매도 기준", "float", 30.0, "1단계 매수 RSI 기준선", 15.0, 45.0, 1.0),
        ParamSpec("rsi_overbought", "1차 청산 RSI 과열 기준", "float", 70.0, "1차 청산 RSI 과열 기준선", 60.0, 85.0, 1.0),
        ParamSpec("stop_loss_rate", "비상 손절률", "float", -0.05, "비상 손절 기준 수익률 (-0.05 = -5%)", -0.20, -0.01, 0.005),
        ParamSpec("stage2_stop_loss_rate", "2단계 비상 손절률", "float", -0.035, "2단계 보유 중 비상 손절 기준 수익률 (-0.035 = -3.5%)", -0.20, -0.01, 0.005),
        ParamSpec(
            "require_three_up", "3증(증수·증익·증배) 필터", "bool", require_three_up_default,
            "네이버 금융 연간 재무제표 기준 매출·영업이익·현금배당이 모두 증가한 종목만 매수 (확인 불가 시 매수 보류)",
        ),
        ParamSpec(
            "stage2_ma_period", "2단계 이평선 회복 기준(일)", "int", 20,
            "2단계 추가매수 시 종가가 이 기간 단순이평 이상이어야 함 (0 = 사용 안 함)", 0, 200, 5,
        ),
        ParamSpec(
            "max_add_drawdown", "추가매수 허용 최대 하락률", "float", -0.10,
            "2·3단계 추가매수는 현재가가 보유 평단 대비 이 비율 이상일 때만 허용 (물타기 방지)", -0.30, 0.0, 0.01,
        ),
        ParamSpec(
            "exit3_kijun_break", "2차 청산 후 기준선 이탈 전량 청산", "bool", True,
            "2차 분할 청산 완료(exit_stage=2) 후 종가가 일목 기준선(kijun_sen)을 하회하면 남은 6/9 물량을 전량 청산",
        ),
    ]


@register_algorithm
class KRFujimoto126Algorithm(Algorithm):
    id = "kr_fujimoto_126"
    version = "1.0.0"
    icon = "🪜"
    name = "🪜 후지모토 1:2:6 분할매매"
    description = (
        "3증(증수·증익·증배) 종목에 한해 1단계(RSI 과매도 반등, 1/9) → 2단계(MACD 양수·상승+20일선 회복, 2/9) → "
        "3단계(구름대 돌파+전환선>기준선, 6/9)로 분할 매수하고, 역방향 1:2:6(RSI 과열이탈 → MACD 데드크로스 → "
        "구름대 하단이탈)으로 분할 청산합니다."
    )
    market = Market.KR
    _budget_param_key: str = "total_budget_krw"
    _price_decimals: int = 0
    _currency_symbol: str = "원"
    params_schema = [
        ParamSpec("total_budget_krw", "종목당 총 9유닛 예산(원)", "float", 1_800_000.0, "1:2:6 전체(9유닛) 합산 예산", 90_000.0, 50_000_000.0, 90_000.0),
        *_common_entry_params(require_three_up_default=True),
    ]

    def _three_up_check(self, p: Dict[str, Any], extra: Dict[str, Any]) -> Tuple[bool, Optional[Condition]]:
        """3증 fundamental gate. Fundamentals are fetched lazily via `extra['fundamentals_fn']` only when needed."""
        if not _as_bool(p.get("require_three_up", False)):
            return True, None
        snap = extra.get("fundamentals")
        fn = extra.get("fundamentals_fn")
        if snap is None and callable(fn):
            try:
                snap = fn()
            except Exception:
                snap = None
        missing_reason = ""
        if snap is None:
            reason_fn = extra.get("fundamentals_reason_fn")
            if callable(reason_fn):
                try:
                    missing_reason = str(reason_fn() or "")
                except Exception:
                    missing_reason = ""
        res = evaluate_three_up(snap, missing_reason=missing_reason)
        src_label = "네이버 금융" if (snap and snap.source == "NAVER") else "연간 재무제표"
        cond = Condition("3증(증수·증익·증배)", res.summary, "모두 충족", "==", res.passed, f"{src_label} 기준 펀더멘털 필터")
        return res.passed, cond

    @staticmethod
    def _drawdown_ok(existing_lot: Optional[Lot], curr_price: float, max_dd: float) -> Tuple[bool, Optional[Condition]]:
        if existing_lot is None or float(existing_lot.avg_price or 0) <= 0:
            return True, None
        avg = float(existing_lot.avg_price)
        change = (curr_price - avg) / avg
        ok = change >= max_dd
        return ok, Condition(
            "평단 대비 등락률(%)", round(change * 100, 2), round(max_dd * 100, 2), ">=", ok, "추가매수 물타기 방지 한도"
        )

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
        """
        Evaluate Stage 1 (initial) or Stage 2 / Stage 3 add-on entry.
        Pass `extra={"existing_lot": lot}` to check next split-buy stage on an existing OPEN lot.
        """
        p = self.merge_params(params)
        extra = extra or {}
        df = calculate_technical_indicators(data, min_bars=26)
        if df is None or len(df) < 26:
            self._diag(extra, note=f"일봉 데이터 부족 ({0 if df is None else len(df)}봉 < 26봉)")
            return None

        last = df.iloc[-1]
        prev = df.iloc[-2]
        curr_price = float(last["close"])
        curr_rsi = float(last["rsi14"])
        prev_rsi = float(prev["rsi14"])
        macd_hist = float(last["macd_hist"])
        prev_macd_hist = float(prev["macd_hist"])
        cloud_top = float(last["cloud_top"])
        tenkan = float(last["tenkan_sen"])
        kijun = float(last["kijun_sen"])

        existing_lot: Optional[Lot] = extra.get("existing_lot")
        curr_entry_stage = int(existing_lot.algo_state.get("entry_stage", 0)) if existing_lot else 0

        # Once split exits have started on this lot, no further split-buys (avoids exit_stage lock-out)
        if existing_lot is not None and int(existing_lot.algo_state.get("exit_stage", 0) or 0) > 0:
            self._diag(extra, note=f"보유 lot 분할 청산 진행 중 ({curr_entry_stage}/3단계) → 추가 매수 중단")
            return None
        if curr_entry_stage >= 3:
            self._diag(extra, note="3단계(6/9) 매수 완료 → 추가 매수 없음")
            return None
        self._diag(extra, note=f"{curr_entry_stage + 1}단계 진입 조건 평가" + (" (보유 lot 추가 매수)" if existing_lot else ""))

        rsi_th = float(p["rsi_oversold"])
        unit_budget = float(p[self._budget_param_key]) / 9.0
        max_dd = float(p.get("max_add_drawdown", -0.10))

        # Technical conditions for the next stage (all evaluated & recorded, then decided together)
        tech: List[Condition] = []
        if curr_entry_stage == 0:
            # Stage 1 (1/9): RSI oversold bounce
            crossed_up = (prev_rsi <= rsi_th) and (curr_rsi > rsi_th)
            near_bounce = (curr_rsi <= rsi_th + 2.0) and (curr_rsi > prev_rsi)
            if crossed_up:
                tech.append(Condition(
                    "RSI(14) 과매도 돌파", f"{prev_rsi:.1f}→{curr_rsi:.1f}", rsi_th, ">", True,
                    f"전일 RSI({prev_rsi:.1f}) <= {rsi_th:.0f} 후 상향 반등",
                ))
            else:
                tech.append(Condition(
                    "RSI(14) 과매도 반등", f"{prev_rsi:.1f}→{curr_rsi:.1f}", round(rsi_th + 2.0, 1), "<=",
                    near_bounce, f"RSI {rsi_th:.0f} 부근({rsi_th + 2.0:.0f} 이하) 상승 전환",
                ))
        elif curr_entry_stage == 1:
            # Stage 2 (2/9): MACD bullish momentum (hist > 0 and non-declining) + MA reclaim + drawdown guard
            tech.append(Condition(
                "MACD Hist 양수", round(macd_hist, 2), 0.0, ">", macd_hist > 0.0,
                "MACD 히스토그램 양수 유지 (시그널선 상회)",
            ))
            tech.append(Condition(
                "MACD Hist 상승/유지", f"{prev_macd_hist:.2f}→{macd_hist:.2f}", round(prev_macd_hist, 2), ">=",
                macd_hist >= prev_macd_hist,
                "MACD 히스토그램이 전일 대비 상승 또는 유지 (모멘텀 둔화 구간 진입 방지)",
            ))
            ma_period = int(float(p.get("stage2_ma_period", 20) or 0))
            if ma_period > 0:
                ma_val = df["close"].rolling(window=ma_period, min_periods=ma_period).mean().iloc[-1]
                ma_ok = (not pd.isna(ma_val)) and curr_price >= float(ma_val)
                tech.append(Condition(
                    f"종가 ≥ {ma_period}일선", self._round_price(curr_price),
                    "N/A" if pd.isna(ma_val) else self._round_price(float(ma_val)), ">=", ma_ok, "이평선 회복 확인",
                ))
        else:
            # Stage 3 (6/9): Ichimoku Cloud breakout + Tenkan > Kijun
            cloud_ready = len(df) >= _ICHIMOKU_CLOUD_MIN_BARS
            tech.append(Condition(
                f"일봉 데이터 ≥ {_ICHIMOKU_CLOUD_MIN_BARS}봉", len(df), _ICHIMOKU_CLOUD_MIN_BARS, ">=",
                cloud_ready, "일목 선행스팬2(52+26) 정확한 구름대 계산 요구 봉수",
            ))
            tech.append(Condition(
                "일목 구름대 돌파", self._round_price(curr_price), self._round_price(cloud_top), ">",
                cloud_ready and (curr_price > cloud_top), "구름대 상단 돌파",
            ))
            tech.append(Condition(
                "전환선 > 기준선", self._round_price(tenkan), self._round_price(kijun), ">",
                tenkan > kijun, "일목 추세 전환 확인",
            ))
        if curr_entry_stage >= 1:
            dd_ok, dd_cond = self._drawdown_ok(existing_lot, curr_price, max_dd)
            if dd_cond:
                tech.append(dd_cond)

        self._diag(extra, *tech)
        if not all(c.passed for c in tech):
            if _as_bool(p.get("require_three_up", False)):
                self._diag(extra, note="기술적 조건 미충족 → 3증(재무) 조회 생략")
            if extra.get("allow_stage2_candidate") and "date" in df.columns:
                now_dt = extra.get("now")
                expected_prev = last_closed_session(self.market.value, dt=now_dt).strftime("%Y-%m-%d")
                last_bar_date = str(df["date"].iloc[-1])[:10]
                if last_bar_date == expected_prev and regular_session_elapsed_minutes(self.market.value, dt=now_dt) is not None:
                    if curr_entry_stage == 0 and curr_rsi <= rsi_th + 5.0:
                        gap = max(0.0, (curr_rsi - rsi_th) / 100.0)
                        extra["stage2_candidate"] = True
                        extra["stage2_pivot_gap"] = round(gap, 6)
                        self._diag(
                            extra,
                            note=(
                                f"장중 RSI 과매도 반등 대기 후보 (RSI {curr_rsi:.1f} / 기준 {rsi_th:.0f}) "
                                "→ Stage 2 실시간 시세 점검 대상 승격"
                            ),
                        )
                    elif curr_entry_stage in (1, 2):
                        # Held lots already fetch live quotes in Stage 2 (0 extra API calls); promote so
                        # intraday Stage 2/3 add-on breakouts match the dashboard's live evaluation.
                        extra["stage2_candidate"] = True
                        extra["stage2_pivot_gap"] = 0.0
                        self._diag(
                            extra,
                            note=(
                                f"보유 lot {curr_entry_stage + 1}단계 추가매수 대기 후보 "
                                "→ Stage 2 실시간 시세 점검 대상 승격"
                            ),
                        )
            return None

        # Fundamental 3증 gate (fetched lazily only after the technical conditions pass)
        fund_ok, fund_cond = self._three_up_check(p, extra)
        if fund_cond:
            self._diag(extra, fund_cond)
        if not fund_ok:
            return None
        conds = tech + ([fund_cond] if fund_cond else [])

        stage_spec = {
            0: (1, 1.0, 70.0, f"후지모토 1단계 탐색 매수(1/9) - RSI={curr_rsi:.1f}"),
            1: (2, 2.0, 80.0, f"후지모토 2단계 추가 매수(2/9) - MACD 양수·상승(Hist={macd_hist:.2f})"),
            2: (3, 6.0, 90.0, f"후지모토 3단계 본격 매수(6/9) - 구름대 상단({self._fmt_price(cloud_top)}) 돌파"),
        }
        next_stage, units, score, reason = stage_spec[curr_entry_stage]
        stage_budget = unit_budget * units
        qty = max(1, int(stage_budget // curr_price)) if stage_budget >= curr_price else 1
        return Signal(
            action=SignalAction.BUY,
            algo_id=self.id,
            algo_version=self.version,
            symbol=symbol,
            market=self.market,
            price_type=PriceType.LIMIT,
            price=self._round_price(curr_price),
            qty=qty,
            qty_ratio=round(units / 9.0, 4),
            conditions=conds,
            score=score,
            reason_text=reason,
            lot_id=existing_lot.lot_id if (existing_lot and next_stage > 1) else None,
            metadata={"next_entry_stage": next_stage},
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
        if df is None or len(df) < 2:
            return None

        last = df.iloc[-1]
        prev = df.iloc[-2]
        curr_price = float(last["close"])
        curr_rsi = float(last["rsi14"])
        prev_rsi = float(prev["rsi14"])
        macd_hist = float(last["macd_hist"])
        prev_macd_hist = float(prev["macd_hist"])
        tenkan = float(last["tenkan_sen"])
        kijun = float(last["kijun_sen"])
        cloud_bottom = float(last["cloud_bottom"])

        pnl_rate = (curr_price - lot.avg_price) / lot.avg_price
        entry_stage = int(lot.algo_state.get("entry_stage", 1) or 1)
        stop_loss = (
            float(p.get("stage2_stop_loss_rate", -0.035))
            if entry_stage == 2
            else float(p["stop_loss_rate"])
        )
        rsi_ob = float(p["rsi_overbought"])
        exit3_kijun_enabled = _as_bool(p.get("exit3_kijun_break", True))
        current_exit_stage = int(lot.algo_state.get("exit_stage", 0))

        recent_max_rsi = float(df["rsi14"].tail(6).iloc[:-1].max())

        # Cloud-bottom exit is a trend-end signal only after the cloud breakout entry (Stage 3)
        # and only when enough bars exist to compute Senkou Span B (52+26=78) without distortion.
        cloud_ready = len(df) >= _ICHIMOKU_CLOUD_MIN_BARS
        stage3_cloud = entry_stage >= 3 and cloud_ready and curr_price < cloud_bottom
        stage3_stop = pnl_rate <= stop_loss
        # Kijun-sen (26) & MACD slow EMA (26) require at least 26 bars to avoid distorted signals.
        indicator_ready = len(df) >= _TREND_INDICATOR_MIN_BARS
        kijun_valid = indicator_ready and (not pd.isna(kijun)) and kijun > 0.0
        # Protect remaining 6/9 position after Exit 2 by exiting on a Kijun-sen breakdown.
        stage3_kijun = (
            exit3_kijun_enabled
            and current_exit_stage >= 2
            and kijun_valid
            and curr_price < kijun
        )
        # Protect Stage 2 (3/9) positions from sitting in a -2.0% ~ -3.4% grind below Kijun-sen.
        stage2_kijun_loss = (
            entry_stage == 2
            and kijun_valid
            and curr_price < kijun
            and pnl_rate <= -0.02
        )
        below_tenkan = (not pd.isna(tenkan)) and tenkan > 0.0 and curr_price < tenkan
        macd_cross_down = prev_macd_hist >= 0.0 and macd_hist < 0.0
        macd_stayed_negative = (
            entry_stage >= 2
            and macd_hist < 0.0
            and current_exit_stage < 2
            and float(df["macd_hist"].tail(10).max()) > 0.0
            and (pnl_rate <= -0.015 or below_tenkan)
        )
        stage2_macd = indicator_ready and (macd_cross_down or macd_stayed_negative)
        stage1_rsi = pnl_rate >= 0.03 and (
            (recent_max_rsi >= rsi_ob and curr_rsi < rsi_ob)
            or (recent_max_rsi >= (rsi_ob - 5.0) and curr_rsi < prev_rsi and curr_price < tenkan)
        )

        target_stage = 0
        conditions: List[Condition] = []
        reason = ""

        if stage3_stop or stage3_cloud or stage3_kijun or stage2_kijun_loss:
            target_stage = 3
            if stage3_stop:
                conditions.append(Condition("수익률(%)", round(pnl_rate * 100, 2), round(stop_loss * 100, 2), "<=", True, "비상 손절 도달"))
                reason = f"3차 전량 청산 (비상 손절 {pnl_rate*100:+.1f}%)"
            elif stage3_cloud:
                conditions.append(Condition("일목 구름대 하단 이탈", self._round_price(curr_price), self._round_price(cloud_bottom), "<", True, "추세 종료"))
                reason = f"3차 전량 청산 (구름대 하단 {self._fmt_price(cloud_bottom)} 이탈)"
            elif stage3_kijun:
                conditions.append(Condition("일목 기준선 이탈", self._round_price(curr_price), self._round_price(kijun), "<", True, "2차 청산 후 잔여 물량 수익 보호"))
                reason = f"3차 전량 청산 (2차 청산 후 기준선 {self._fmt_price(kijun)} 이탈)"
            else:
                conditions.append(Condition("일목 기준선 이탈", self._round_price(curr_price), self._round_price(kijun), "<", True, "2단계 보유 중 손실 구간 기준선 이탈"))
                conditions.append(Condition("수익률(%)", round(pnl_rate * 100, 2), -2.0, "<=", True, "2단계 보호 손절선(-2.0%) 도달"))
                reason = f"3차 전량 청산 (2단계 기준선 {self._fmt_price(kijun)} 이탈 · 수익률 {pnl_rate*100:+.1f}%)"
        elif stage2_macd:
            target_stage = 2
            conditions.append(Condition("MACD Hist 데드크로스", round(macd_hist, 2), 0.0, "<", True, "모멘텀 음전환"))
            reason = f"2차 분할 청산 (MACD 데드크로스 Hist={macd_hist:.2f})"
        elif stage1_rsi:
            target_stage = 1
            conditions.append(Condition("RSI(14) 과열 이탈", round(curr_rsi, 1), rsi_ob, "<", True, f"최근 고점 RSI {recent_max_rsi:.1f} 후 이탈"))
            reason = f"1차 분할 청산 (RSI {recent_max_rsi:.1f} -> {curr_rsi:.1f})"

        if target_stage <= current_exit_stage:
            return None

        if target_stage == 3:
            sell_qty = lot.qty
            ratio = 1.0
        else:
            # Map held position to cumulative 1:2:6 units (Stage 1: 1, Stage 2: 3, Stage 3: 9)
            # so partial exits peel off the actual 1-unit (Exit 1) or 2-unit (Exit 2) slices.
            if entry_stage <= 1:
                ratio = 1.0
            elif entry_stage == 2:
                ratio = (1.0 / 3.0) if target_stage == 1 else 1.0
            elif target_stage == 2:
                ratio = (3.0 / 9.0) if current_exit_stage == 0 else (2.0 / 8.0)
            else:
                ratio = 1.0 / 9.0

            if ratio >= 1.0:
                sell_qty = lot.qty
                ratio = 1.0
                target_stage = 3
                reason = f"{reason} → {entry_stage}단계 보유 전량 청산"
            else:
                rounded_qty = int(round(lot.qty * ratio))
                if rounded_qty < 1:
                    # Too few shares to split proportionally -> exit in full instead of distorting into equal splits
                    sell_qty = lot.qty
                    ratio = 1.0
                    target_stage = 3
                    reason = f"{reason} → 소량 보유 전량 청산"
                else:
                    sell_qty = min(lot.qty, rounded_qty)

        return Signal(
            action=SignalAction.SELL,
            algo_id=self.id,
            algo_version=self.version,
            symbol=lot.symbol,
            market=self.market,
            price_type=PriceType.LIMIT,
            price=self._round_price(curr_price),
            qty=sell_qty,
            qty_ratio=round(ratio, 4),
            conditions=conditions,
            score=100.0,
            reason_text=reason,
            lot_id=lot.lot_id,
            metadata={"next_exit_stage": target_stage},
        )


@register_algorithm
class USFujimoto126Algorithm(KRFujimoto126Algorithm):
    id = "us_fujimoto_126"
    version = "1.0.0"
    icon = "🪜"
    name = "🪜 후지모토 1:2:6 분할매매"
    description = (
        "미국 주식/ETF 대상 1단계(RSI 과매도 반등, 1/9) → 2단계(MACD 양수·상승+20일선 회복, 2/9) → "
        "3단계(일목 구름대 돌파, 6/9)로 분할 매수하고, 역방향 1:2:6으로 분할 청산합니다."
    )
    market = Market.US
    _budget_param_key = "total_budget_usd"
    _price_decimals = 2
    _currency_symbol = "$"
    # US: no fundamentals source, so the 3증 gate defaults off (can be enabled with an injected fundamentals provider)
    params_schema = [
        ParamSpec("total_budget_usd", "종목당 총 9유닛 예산(USD)", "float", 1_800.0, "1:2:6 전체(9유닛) 합산 예산 ($)", 90.0, 100_000.0, 90.0),
        *_common_entry_params(require_three_up_default=False),
    ]
