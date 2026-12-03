"""
KR Fujimoto Shigeru 1:2:6 Split-Entry & Split-Exit Algorithm (R4.4, R15).

Entry stages (1 : 2 : 6 = total 9 units):
- Fundamental gate (all stages, KR default on): 3증 = 매출 증가 · 영업이익 증가(흑자) · 현금 DPS 증가
  from DART annual reports. Missing/unverifiable fundamentals block the entry (fail-closed).
- Stage 1 (1/9): RSI(14) oversold rebound (prev <= 30 and curr > 30, or curr <= 32 turning up)
- Stage 2 (2/9): MACD Golden Cross (macd_hist turns positive)
  + close >= SMA(stage2_ma_period, default 20) (이평선 회복 확인)
  + price >= lot avg * (1 + max_add_drawdown) (맹목적 물타기 방지)
- Stage 3 (6/9): Ichimoku Cloud breakout (close > cloud_top) + Tenkan > Kijun
  + price >= lot avg * (1 + max_add_drawdown)

Exit stages (reverse 1 : 2 : 6, migrated from dalpan_kis/core/indicators.py):
- Exit 1 (1/9): RSI(14) overbought >= 70 then drops below 70 (or profit >= 3% & RSI turning down below tenkan)
- Exit 2 (2/9): MACD Dead Cross (macd_hist < 0)
- Exit 3 (6/9, all remaining): Close breaks below Ichimoku cloud_bottom or stop loss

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


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def _common_entry_params(require_three_up_default: bool) -> List[ParamSpec]:
    return [
        ParamSpec("rsi_oversold", "1단계 RSI 과매도 기준", "float", 30.0, "1단계 매수 RSI 기준선", 15.0, 45.0, 1.0),
        ParamSpec("rsi_overbought", "1차 청산 RSI 과열 기준", "float", 70.0, "1차 청산 RSI 과열 기준선", 60.0, 85.0, 1.0),
        ParamSpec("stop_loss_rate", "비상 손절률", "float", -0.05, "비상 손절 기준 수익률 (-0.05 = -5%)", -0.20, -0.01, 0.005),
        ParamSpec(
            "require_three_up", "3증(증수·증익·증배) 필터", "bool", require_three_up_default,
            "DART 사업보고서 기준 매출·영업이익·현금배당이 모두 증가한 종목만 매수 (확인 불가 시 매수 보류)",
        ),
        ParamSpec(
            "stage2_ma_period", "2단계 이평선 회복 기준(일)", "int", 20,
            "2단계 추가매수 시 종가가 이 기간 단순이평 이상이어야 함 (0 = 사용 안 함)", 0, 200, 5,
        ),
        ParamSpec(
            "max_add_drawdown", "추가매수 허용 최대 하락률", "float", -0.10,
            "2·3단계 추가매수는 현재가가 보유 평단 대비 이 비율 이상일 때만 허용 (물타기 방지)", -0.30, 0.0, 0.01,
        ),
    ]


@register_algorithm
class KRFujimoto126Algorithm(Algorithm):
    id = "kr_fujimoto_126"
    version = "1.0.0"
    name = "후지모토 1:2:6 분할매매"
    description = (
        "3증(증수·증익·증배) 종목에 한해 1단계(RSI 과매도 반등, 1/9) → 2단계(MACD 골든크로스+20일선 회복, 2/9) → "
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
        res = evaluate_three_up(snap)
        cond = Condition("3증(증수·증익·증배)", res.summary, "모두 충족", "==", res.passed, "DART 사업보고서 기준 펀더멘털 필터")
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
        df = calculate_technical_indicators(data, min_bars=26)
        if df is None or len(df) < 26:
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

        extra = extra or {}
        existing_lot: Optional[Lot] = extra.get("existing_lot")
        curr_entry_stage = int(existing_lot.algo_state.get("entry_stage", 0)) if existing_lot else 0

        # Once split exits have started on this lot, no further split-buys (avoids exit_stage lock-out)
        if existing_lot is not None and int(existing_lot.algo_state.get("exit_stage", 0) or 0) > 0:
            return None

        rsi_th = float(p["rsi_oversold"])
        unit_budget = float(p[self._budget_param_key]) / 9.0

        # Stage 1 (1/9): RSI oversold bounce
        if curr_entry_stage == 0:
            crossed_up = (prev_rsi <= rsi_th) and (curr_rsi > rsi_th)
            near_bounce = (curr_rsi <= rsi_th + 2.0) and (curr_rsi > prev_rsi)
            rsi_bounce = crossed_up or near_bounce
            if crossed_up:
                cond = Condition(
                    "RSI(14) 과매도 돌파",
                    f"{prev_rsi:.1f}→{curr_rsi:.1f}",
                    rsi_th,
                    ">",
                    True,
                    f"전일 RSI({prev_rsi:.1f}) <= {rsi_th:.0f} 후 상향 반등",
                )
            else:
                cond = Condition(
                    "RSI(14) 과매도 반등",
                    f"{prev_rsi:.1f}→{curr_rsi:.1f}",
                    round(rsi_th + 2.0, 1),
                    "<=",
                    rsi_bounce,
                    f"RSI {rsi_th:.0f} 부근({rsi_th + 2.0:.0f} 이하) 상승 전환",
                )
            if not rsi_bounce:
                return None
            fund_ok, fund_cond = self._three_up_check(p, extra)
            if not fund_ok:
                return None
            conds = [cond] + ([fund_cond] if fund_cond else [])
            qty = max(1, int((unit_budget * 1.0) // curr_price)) if (unit_budget * 1.0) >= curr_price else 1
            return Signal(
                action=SignalAction.BUY,
                algo_id=self.id,
                algo_version=self.version,
                symbol=symbol,
                market=self.market,
                price_type=PriceType.LIMIT,
                price=self._round_price(curr_price),
                qty=qty,
                qty_ratio=round(1.0 / 9.0, 4),
                conditions=conds,
                score=70.0,
                reason_text=f"후지모토 1단계 탐색 매수(1/9) - RSI={curr_rsi:.1f}",
                metadata={"next_entry_stage": 1},
            )

        max_dd = float(p.get("max_add_drawdown", -0.10))

        # Stage 2 (2/9): MACD Golden Cross + MA reclaim + drawdown guard + 3증 re-check
        if curr_entry_stage == 1:
            macd_golden = (prev_macd_hist <= 0.0) and (macd_hist > 0.0)
            if not macd_golden:
                return None
            conds = [Condition("MACD Hist 골든크로스", round(macd_hist, 2), 0.0, ">", True, "MACD 시그널 상향 돌파")]
            ma_period = int(float(p.get("stage2_ma_period", 20) or 0))
            if ma_period > 0:
                ma_series = df["close"].rolling(window=ma_period, min_periods=ma_period).mean()
                ma_val = ma_series.iloc[-1]
                if pd.isna(ma_val) or curr_price < float(ma_val):
                    return None
                conds.append(
                    Condition(f"종가 ≥ {ma_period}일선", self._round_price(curr_price), self._round_price(float(ma_val)), ">=", True, "이평선 회복 확인")
                )
            dd_ok, dd_cond = self._drawdown_ok(existing_lot, curr_price, max_dd)
            if not dd_ok:
                return None
            if dd_cond:
                conds.append(dd_cond)
            fund_ok, fund_cond = self._three_up_check(p, extra)
            if not fund_ok:
                return None
            if fund_cond:
                conds.append(fund_cond)
            qty = max(1, int((unit_budget * 2.0) // curr_price)) if (unit_budget * 2.0) >= curr_price else 1
            return Signal(
                action=SignalAction.BUY,
                algo_id=self.id,
                algo_version=self.version,
                symbol=symbol,
                market=self.market,
                price_type=PriceType.LIMIT,
                price=self._round_price(curr_price),
                qty=qty,
                qty_ratio=round(2.0 / 9.0, 4),
                conditions=conds,
                score=80.0,
                reason_text=f"후지모토 2단계 추가 매수(2/9) - MACD 골든크로스(Hist={macd_hist:.2f})",
                lot_id=existing_lot.lot_id if existing_lot else None,
                metadata={"next_entry_stage": 2},
            )

        # Stage 3 (6/9): Ichimoku Cloud breakout + Tenkan > Kijun + drawdown guard + 3증 re-check
        if curr_entry_stage == 2:
            cloud_break = curr_price > cloud_top
            tk_bull = tenkan > kijun
            if not (cloud_break and tk_bull):
                return None
            conds = [
                Condition("일목 구름대 돌파", self._round_price(curr_price), self._round_price(cloud_top), ">", True, "구름대 상단 돌파"),
                Condition("전환선 > 기준선", self._round_price(tenkan), self._round_price(kijun), ">", True, "일목 추세 전환 확인"),
            ]
            dd_ok, dd_cond = self._drawdown_ok(existing_lot, curr_price, max_dd)
            if not dd_ok:
                return None
            if dd_cond:
                conds.append(dd_cond)
            fund_ok, fund_cond = self._three_up_check(p, extra)
            if not fund_ok:
                return None
            if fund_cond:
                conds.append(fund_cond)
            qty = max(1, int((unit_budget * 6.0) // curr_price)) if (unit_budget * 6.0) >= curr_price else 1
            return Signal(
                action=SignalAction.BUY,
                algo_id=self.id,
                algo_version=self.version,
                symbol=symbol,
                market=self.market,
                price_type=PriceType.LIMIT,
                price=self._round_price(curr_price),
                qty=qty,
                qty_ratio=round(6.0 / 9.0, 4),
                conditions=conds,
                score=90.0,
                reason_text=f"후지모토 3단계 본격 매수(6/9) - 구름대 상단({self._fmt_price(cloud_top)}) 돌파",
                lot_id=existing_lot.lot_id if existing_lot else None,
                metadata={"next_entry_stage": 3},
            )

        return None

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
        cloud_bottom = float(last["cloud_bottom"])

        pnl_rate = (curr_price - lot.avg_price) / lot.avg_price
        stop_loss = float(p["stop_loss_rate"])
        rsi_ob = float(p["rsi_overbought"])
        current_exit_stage = int(lot.algo_state.get("exit_stage", 0))
        entry_stage = int(lot.algo_state.get("entry_stage", 1) or 1)

        recent_max_rsi = float(df["rsi14"].tail(6).iloc[:-1].max())

        # Cloud-bottom exit is a trend-end signal only after the cloud breakout entry (Stage 3).
        stage3_cloud = entry_stage >= 3 and curr_price < cloud_bottom
        stage3_stop = pnl_rate <= stop_loss
        macd_cross_down = prev_macd_hist >= 0.0 and macd_hist < 0.0
        macd_stayed_negative = (
            entry_stage >= 2
            and macd_hist < 0.0
            and current_exit_stage < 2
            and float(df["macd_hist"].tail(10).max()) > 0.0
        )
        stage2_macd = macd_cross_down or macd_stayed_negative
        stage1_rsi = (recent_max_rsi >= rsi_ob and curr_rsi < rsi_ob) or (
            pnl_rate >= 0.03 and recent_max_rsi >= (rsi_ob - 5.0) and curr_rsi < prev_rsi and curr_price < tenkan
        )

        target_stage = 0
        conditions: List[Condition] = []
        reason = ""

        if stage3_stop or stage3_cloud:
            target_stage = 3
            if stage3_stop:
                conditions.append(Condition("수익률(%)", round(pnl_rate * 100, 2), round(stop_loss * 100, 2), "<=", True, "비상 손절 도달"))
                reason = f"3차 전량 청산 (비상 손절 {pnl_rate*100:+.1f}%)"
            else:
                conditions.append(Condition("일목 구름대 하단 이탈", self._round_price(curr_price), self._round_price(cloud_bottom), "<", True, "추세 종료"))
                reason = f"3차 전량 청산 (구름대 하단 {self._fmt_price(cloud_bottom)} 이탈)"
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
        elif target_stage == 2:
            ratio = (3.0 / 9.0) if current_exit_stage == 0 else (2.0 / 8.0)
            sell_qty = min(lot.qty, max(1, int(round(lot.qty * ratio))))
        else:
            ratio = 1.0 / 9.0
            sell_qty = min(lot.qty, max(1, int(round(lot.qty * ratio))))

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
    name = "후지모토 1:2:6 분할매매"
    description = (
        "미국 주식/ETF 대상 1단계(RSI 과매도 반등, 1/9) → 2단계(MACD 골든크로스, 2/9) → "
        "3단계(일목 구름대 돌파, 6/9)로 분할 매수하고, 역방향 1:2:6으로 분할 청산합니다."
    )
    market = Market.US
    _budget_param_key = "total_budget_usd"
    _price_decimals = 2
    _currency_symbol = "$"
    # US: no DART source, so the 3증 gate defaults off (can be enabled with an injected fundamentals provider)
    params_schema = [
        ParamSpec("total_budget_usd", "종목당 총 9유닛 예산(USD)", "float", 1_800.0, "1:2:6 전체(9유닛) 합산 예산 ($)", 90.0, 100_000.0, 90.0),
        *_common_entry_params(require_three_up_default=False),
    ]
