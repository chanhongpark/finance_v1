"""
US Laor Infinite Buying V4.0 Algorithm (R4.4, R11, R15).
Synced with KIS_Auto_Trader V4.0 (fill-based T, star% formula, quarter+limit split sell, reverse mode).
State (current_round / T, v4_mode, reverse_first_sell_done, realized_pnl, status, budget)
is stored in Lot.algo_state (Google Sheet), eliminating all Git-committed JSON state files (R1.5).
"""
from __future__ import annotations

import logging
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
from core.indicators import normalize_ohlcv
from core.ledger.models import Lot

logger = logging.getLogger(__name__)

# V4.0 종목별 기본 목표수익률 (지정가 매도 목표 = 별% 시작값 = 리버스 복귀 기준)
V4_DEFAULT_TARGET_ROI: Dict[str, float] = {
    "TQQQ": 0.15,
    "SOXL": 0.20,
}

# V4.0 허용 분할수
V4_DIVISION_CHOICES: Tuple[int, ...] = (20, 30, 40)

# V4.0 전략 상태 기본 필드
V4_STATE_DEFAULTS: Dict[str, Any] = {
    "v4_mode": "NORMAL",               # "NORMAL" | "REVERSE"
    "reverse_first_sell_done": False,  # 리버스모드 1단계 무조건 매도 체결 여부
    "realized_pnl": 0.0,               # 현 사이클 실현손익 ($) - 잔금 = 예산 + 실현손익 - 보유원가
}

# v2.x 소진 대응 잔여 상태 키 (이관 시 자동 정리)
LEGACY_STATE_KEYS: Tuple[str, ...] = (
    "exhaust_action",
    "exhaust_target_roi",
    "exhausted",
    "quarter_phase",
    "quarter_base_qty",
    "quarter_sell_qty",
    "quarter_cash",
    "quarter_round",
    "quarter_last_qty",
    "auto_decision",
)


@register_algorithm
class USInfiniteBuyingAlgorithm(Algorithm):
    id = "us_infinite_buying"
    version = "4.0.0"
    icon = "♾️"
    name = "♾️ 라오어 무한매수법 V4.0 (미국)"
    description = (
        "라오어 무한매수법 V4.0 (체결 기반 T값, 별% 공식, 리버스모드). "
        "일반모드: 전반전(T < 분할수/2) 별지점·평단 LOC 절반씩 매수, 후반전(T >= 분할수/2) 별지점 LOC 1회 매수, "
        "매도는 보유 1/4 별지점 LOC(쿼터매도) + 3/4 목표가 지정가. "
        "원금 소진(T > 분할수-1) 시 리버스모드로 전환하여 1단계 무조건 매도 후 2단계(5일 평균 기준가 LOC 매도 + 잔금/4 쿼터매수)를 수행합니다."
    )
    market = Market.US
    params_schema = [
        ParamSpec(
            "division_count",
            "총 분할 횟수",
            "select",
            40,
            "원금 분할 횟수 (V4.0: 20 / 30 / 40분할)",
            options=[20, 30, 40],
        ),
        ParamSpec(
            "total_budget_usd",
            "종목당 총 예산($)",
            "float",
            10_000.0,
            "종목당 배정 총 USD 예산",
            500.0,
            200_000.0,
            500.0,
        ),
        ParamSpec(
            "target_roi",
            "목표 익절률",
            "float",
            0.15,
            "기본 목표 익절 수익률 (0.15 = +15%, 종목별 미설정 시 TQQQ 15% / SOXL 20%)",
            0.03,
            0.30,
            0.01,
        ),
        ParamSpec(
            "max_loc_premium_ratio",
            "LOC 상한 캡 비율",
            "float",
            0.10,
            "현재가 대비 LOC 과도 괴리 방지 캡 (Limit Price too aggressive 방어)",
            0.03,
            0.25,
            0.01,
        ),
    ]

    # ------------------------------------------------------------------
    # V4.0 공식 및 유틸리티
    # ------------------------------------------------------------------
    @staticmethod
    def default_target_roi(symbol: str, fallback: float = 0.15) -> float:
        """V4.0 종목별 기본 목표수익률 (TQQQ 15%, SOXL 20%, 그 외 fallback)"""
        return float(V4_DEFAULT_TARGET_ROI.get(str(symbol).strip().upper(), fallback))

    @classmethod
    def resolve_target_roi(
        cls,
        symbol: str,
        state: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Lot 상태 > 종목별 설정(symbol_configs) > 명시적 전역 파라미터 > 종목별 V4.0 기본 목표수익률 순으로 결정."""
        if state and state.get("target_roi") not in (None, "", 0, 0.0):
            return float(state["target_roi"])
        sym_u = str(symbol).strip().upper()
        if isinstance(params, dict):
            sym_cfgs = params.get("symbol_configs")
            if isinstance(sym_cfgs, dict):
                sc = sym_cfgs.get(sym_u)
                if isinstance(sc, dict) and sc.get("target_roi") not in (None, "", 0, 0.0):
                    return float(sc["target_roi"])
            if params.get("target_roi") not in (None, "", 0, 0.0):
                return float(params["target_roi"])
        return cls.default_target_roi(sym_u, fallback=0.15)

    @classmethod
    def resolve_symbol_params(
        cls,
        symbol: str,
        state: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """종목별 예산·분할수·목표익절률·상한캡 결정 (Lot 상태 > symbol_configs[SYM] > 전역 파라미터 > 기본값)."""
        sym_u = str(symbol).strip().upper()
        defaults = {spec.key: spec.default for spec in cls.params_schema}
        sym_cfg: Dict[str, Any] = {}
        if isinstance(params, dict):
            raw_sc = params.get("symbol_configs")
            if isinstance(raw_sc, dict) and isinstance(raw_sc.get(sym_u), dict):
                sym_cfg = raw_sc[sym_u]
        st = state if isinstance(state, dict) else {}
        gl = params if isinstance(params, dict) else {}

        def _pick(key: str, fallback: Any) -> Any:
            for src in (st, sym_cfg, gl):
                v = src.get(key)
                if v not in (None, "", 0, 0.0):
                    return v
            return fallback

        return {
            "division_count": int(_pick("division_count", defaults["division_count"])),
            "total_budget_usd": float(_pick("total_budget_usd", defaults["total_budget_usd"])),
            "target_roi": cls.resolve_target_roi(sym_u, state=st, params=gl),
            "max_loc_premium_ratio": float(_pick("max_loc_premium_ratio", defaults["max_loc_premium_ratio"])),
        }

    @staticmethod
    def star_percent(t_val: float, division: int, target_roi: float) -> float:
        """별%(%) = 목표수익률(%) x (1 - 2T / 분할수)"""
        div = max(1, int(division))
        return float(target_roi) * 100.0 * (1.0 - 2.0 * float(t_val) / float(div))

    @staticmethod
    def available_cash(
        state: Dict[str, Any],
        total_qty: int,
        avg_price: float,
        default_budget: float = 10_000.0,
    ) -> float:
        """잔금 = 총 예산 + 현 사이클 실현손익 - 보유 원가"""
        budget = float(state.get("total_budget_usd", default_budget) or default_budget)
        realized = float(state.get("realized_pnl", 0.0) or 0.0)
        cost = float(total_qty) * float(avg_price) if total_qty > 0 and avg_price > 0 else 0.0
        return budget + realized - cost

    @staticmethod
    def reverse_sell_qty(total_qty: int, division: int) -> int:
        """리버스 매도 수량: 보유 수량 x 2/분할수 내림 (20분할 1/10, 40분할 1/20), 최소 1주"""
        if total_qty <= 0:
            return 0
        return min(total_qty, max(1, int(total_qty * 2 // max(1, int(division)))))

    @staticmethod
    def is_reverse_mode(state: Dict[str, Any], total_qty: int, division: int) -> bool:
        """리버스모드 여부: 상태 기록 또는 T > 분할수 - 1 (보유 수량이 있을 때만)"""
        if total_qty <= 0:
            return False
        if str(state.get("v4_mode", "NORMAL")).upper() == "REVERSE":
            return True
        return float(state.get("current_round", 0.0) or 0.0) > float(division) - 1.0

    @staticmethod
    def reverse_base_price(daily_candles: Any, session_date: Optional[str] = None) -> Optional[float]:
        """리버스 기준가: 주문 세션 이전 5거래일 종가 평균 (진행 중인 당일 캔들 제외)"""
        if daily_candles is None:
            return None
        if isinstance(daily_candles, pd.DataFrame):
            if daily_candles.empty:
                return None
            rows = daily_candles.to_dict("records")
        elif isinstance(daily_candles, list):
            rows = daily_candles
        else:
            return None

        cutoff = str(session_date or "").replace("-", "")[:8]
        closes: List[float] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            d = str(row.get("date", "") or "").replace("-", "")[:8]
            if cutoff and d and d >= cutoff:
                continue
            c = None
            for col in ("close", "stck_clpr", "Close"):
                if row.get(col) not in (None, ""):
                    c = row.get(col)
                    break
            try:
                c_val = float(c)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if c_val > 0:
                closes.append(c_val)

        if len(closes) < 5:
            return None
        return round(sum(closes[-5:]) / 5.0, 4)

    @staticmethod
    def clean_v4_state(state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """v2.x 레거시 소진 대응 키를 제거하고 V4.0 기본 필드를 보장한 사본 반환."""
        cleaned = dict(state or {})
        for legacy_key in LEGACY_STATE_KEYS:
            cleaned.pop(legacy_key, None)
        for v_key, v_default in V4_STATE_DEFAULTS.items():
            if v_key not in cleaned:
                cleaned[v_key] = v_default
        cleaned["v4_mode"] = str(cleaned.get("v4_mode", "NORMAL") or "NORMAL").upper()
        if cleaned["v4_mode"] not in ("NORMAL", "REVERSE"):
            cleaned["v4_mode"] = "NORMAL"
        cleaned["reverse_first_sell_done"] = bool(cleaned.get("reverse_first_sell_done", False))
        cleaned["realized_pnl"] = float(cleaned.get("realized_pnl", 0.0) or 0.0)
        return cleaned

    @classmethod
    def evaluate_v4_mode_transition(
        cls,
        state: Dict[str, Any],
        total_qty: int,
        avg_price: float,
        current_price: float,
        division: int,
        target_roi: float,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        리버스모드 진입(T > 분할수 - 1) 및 일반모드 복귀 판정.
        - 복귀 조건: reverse_first_sell_done == True AND T <= 분할수 - 1 AND 현재가 > 평단 x (1 - 목표수익률)
          (T > 분할수 - 1 상태에서 복귀하면 직후 다시 리버스 진입하여 1단계 매도가 반복되므로 T <= 분할수 - 1 가드 필수)
        """
        updated = cls.clean_v4_state(state)
        if total_qty <= 0:
            return updated, None

        div = float(max(1, int(division)))
        t_val = float(updated.get("current_round", 0.0) or 0.0)
        mode = updated["v4_mode"]

        if mode != "REVERSE":
            if t_val > div - 1.0:
                updated["v4_mode"] = "REVERSE"
                updated["reverse_first_sell_done"] = False
                return updated, f"T={t_val:g} > {div - 1:g}: 원금 소진으로 리버스모드 진입 (1단계 무조건 매도)"
            return updated, None

        if not updated["reverse_first_sell_done"]:
            return updated, None
        if t_val > div - 1.0:
            return updated, None
        if avg_price > 0 and current_price > avg_price * (1.0 - float(target_roi)):
            updated["v4_mode"] = "NORMAL"
            updated["reverse_first_sell_done"] = False
            return (
                updated,
                f"리버스 복귀 조건 충족: 현재가 ${current_price:.2f} > 평단 ${avg_price:.2f} x (1 - {target_roi*100:.0f}%) -> 일반모드 재개 (T={t_val:g} 유지)",
            )
        return updated, None

    @classmethod
    def apply_fill_to_state(
        cls,
        state: Dict[str, Any],
        side: str,
        v4_kind: str = "",
        fill_qty: int = 0,
        fill_price: float = 0.0,
        prev_avg_price: float = 0.0,
        division: int = 40,
        round_inc: float = 0.0,
        req_qty: Optional[int] = None,
        prev_filled_qty: int = 0,
        manual_sell_t_mult: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        V4.0 체결 결과에 따른 T값 / 실현손익 / 리버스 상태 갱신.
        - 일반모드 매수: +1.0 (첫 매수/후반전) 또는 +0.5 (전반전 절반)
        - 일반모드 매도: 쿼터매도(1/4) T x 0.75, 지정가매도(3/4) T x 0.25
        - 리버스모드 매도: T x (1 - 2/분할수), reverse_first_sell_done = True
        - 리버스모드 쿼터매수: T + (분할수 - T) x 0.25
        - 수동 매수(MANUAL_BUY): T + round_inc (주문금액 / 1회매수금, manual_order_metadata 참조)
        - 수동 매도(MANUAL_SELL): T x manual_sell_t_mult (= 1 - 매도수량/보유수량, 쿼터·지정가 매도와 동일한 비례 규칙)
        - 부분 체결 시: `req_qty` / `prev_filled_qty` 기준으로 체결 비율만큼만 T를 비례 축소하며,
          여러 번에 걸쳐 전량 체결되면 최종 T값은 일괄 체결 결과와 정확히 일치합니다.
        """
        updated = cls.clean_v4_state(state)
        div = max(1, int(updated.get("division_count", division) or division))
        t_before = float(updated.get("current_round", 0.0) or 0.0)
        realized = float(updated.get("realized_pnl", 0.0) or 0.0)
        side_u = str(side).strip().upper()
        kind_u = str(v4_kind or "").strip().upper()
        is_rev = updated["v4_mode"] == "REVERSE"

        def _sell_step_mult(full_mult: float) -> float:
            """Proportional step multiplier for partial/multi-chunk sells."""
            if req_qty is None or int(req_qty) <= 0 or int(fill_qty) <= 0:
                return full_mult
            rq = float(int(req_qty))
            prev_f = max(0.0, min(rq, float(int(prev_filled_qty or 0))))
            cum_f = max(prev_f, min(rq, prev_f + float(int(fill_qty))))
            reduction = 1.0 - full_mult
            f_prev = 1.0 - reduction * (prev_f / rq)
            f_curr = 1.0 - reduction * (cum_f / rq)
            if f_prev <= 0.0:
                return 1.0
            return max(0.0, f_curr / f_prev)

        if side_u == "BUY":
            if kind_u == "REV_BUY":
                t_val = t_before + (float(div) - t_before) * 0.25
            else:
                t_val = t_before + float(round_inc or 0.0)
        else:
            if prev_avg_price > 0 and fill_qty > 0 and fill_price > 0:
                realized += float(fill_qty) * (float(fill_price) - float(prev_avg_price))
            if kind_u == "SELL_QUARTER":
                t_val = t_before * _sell_step_mult(0.75)
            elif kind_u == "SELL_LIMIT":
                t_val = t_before * _sell_step_mult(0.25)
            elif kind_u in ("REV_SELL_FIRST", "REV_SELL"):
                t_val = t_before * _sell_step_mult(1.0 - 2.0 / float(div))
                updated["reverse_first_sell_done"] = True
            elif kind_u == "MANUAL_SELL" and manual_sell_t_mult is not None:
                t_val = t_before * _sell_step_mult(min(1.0, max(0.0, float(manual_sell_t_mult))))
            else:
                # Manual sell or SELL_PAUSED: keep T and reverse_first_sell_done untouched
                t_val = t_before

        # 원문: T값 소수점 자릿수 제한 없음 (부동소수점 오차만 정리)
        t_val = round(min(float(div), max(0.0, t_val)), 6)
        updated["current_round"] = t_val
        updated["realized_pnl"] = round(realized, 4)

        if side_u == "BUY" and updated["v4_mode"] != "REVERSE" and t_val > float(div) - 1.0:
            updated["v4_mode"] = "REVERSE"
            updated["reverse_first_sell_done"] = False

        return updated

    @classmethod
    def runtime_snapshot(
        cls,
        symbol: str,
        lot: Optional[Lot],
        params: Optional[Dict[str, Any]],
        current_price: float,
    ) -> Dict[str, Any]:
        """
        현재가 기준 V4.0 진행 상태 스냅샷 (주문 생성·주문확인 창·대시보드 안내가 공유하는 단일 계산 경로).
        반환 state는 리버스 진입/복귀 판정이 반영된 사본이며 원본 lot는 변경하지 않습니다.
        """
        raw_state = dict(lot.algo_state) if lot else {}
        state = cls.clean_v4_state(raw_state)

        eff_p = cls.resolve_symbol_params(symbol, state=raw_state, params=params)
        division = int(eff_p["division_count"])
        total_budget = float(eff_p["total_budget_usd"])
        target_roi = float(eff_p["target_roi"])
        max_prem = float(eff_p["max_loc_premium_ratio"])

        avg_price = float(lot.avg_price) if (lot and lot.qty > 0) else 0.0
        total_qty = int(lot.qty) if lot else 0
        has_pos = total_qty > 0 and avg_price > 0

        if "current_round" in raw_state:
            t_val = float(raw_state["current_round"] or 0.0)
        else:
            one_round_init = total_budget / max(1, division)
            t_val = round((avg_price * total_qty) / one_round_init, 2) if (one_round_init > 0 and has_pos) else 0.0
        state["current_round"] = t_val
        state["total_budget_usd"] = total_budget
        state["division_count"] = division

        ref_price = float(current_price) if current_price and current_price > 0 else avg_price
        eff_state, _ = cls.evaluate_v4_mode_transition(
            state, total_qty=total_qty, avg_price=avg_price,
            current_price=ref_price, division=division, target_roi=target_roi,
        )
        reverse = has_pos and cls.is_reverse_mode(eff_state, total_qty, division)
        cash = cls.available_cash(eff_state, total_qty, avg_price, default_budget=total_budget)
        star_pct = cls.star_percent(t_val, division, target_roi)

        return {
            "state": eff_state,
            "division_count": division,
            "total_budget_usd": total_budget,
            "target_roi": target_roi,
            "max_loc_premium_ratio": max_prem,
            "status": str(state.get("status", "RUNNING")).upper(),
            "paused_sell_price": float(state.get("paused_sell_price", 0.0) or 0.0),
            "current_price": ref_price,
            "avg_price": avg_price,
            "total_qty": total_qty,
            "has_pos": has_pos,
            "t_val": t_val,
            "reverse": reverse,
            "mode": "REVERSE" if reverse else "NORMAL",
            "reverse_first_sell_done": bool(eff_state.get("reverse_first_sell_done", False)),
            "first_half": t_val < division / 2.0,
            "cash": cash,
            "realized_pnl": float(eff_state.get("realized_pnl", 0.0) or 0.0),
            "one_round": max(0.0, cash) / max(1.0, float(division) - t_val),
            "cap_price": round(ref_price * (1.0 + max_prem), 2),
            "star_pct": star_pct,
            "star_point": round(max(0.01, avg_price * (1.0 + star_pct / 100.0)), 2) if has_pos else None,
            "target_price": round(avg_price * (1.0 + target_roi), 2) if has_pos else None,
            "recovery_price": round(avg_price * (1.0 - target_roi), 2) if has_pos else None,
        }

    @classmethod
    def manual_order_metadata(
        cls,
        rt: Dict[str, Any],
        action: str,
        qty: int,
        price: float,
    ) -> Dict[str, Any]:
        """
        대시보드 직접 주문(추천 외)을 T값에 반영하기 위한 메타데이터.
        - 매수: round_inc = 주문금액 / 1회매수금 (1회매수금 = 잔금 / (분할수 - T))
        - 매도: T x (1 - 매도수량 / 보유수량) (쿼터매도 1/4 → x0.75, 지정가 3/4 → x0.25 와 동일한 비례 규칙)
        """
        base = {
            "v4_mode": rt["mode"],
            "division_count": rt["division_count"],
            "total_budget_usd": rt["total_budget_usd"],
            "target_roi": rt["target_roi"],
        }
        if str(action).upper() == "BUY":
            one_round = float(rt.get("one_round", 0.0) or 0.0)
            amount = max(0, int(qty)) * max(0.0, float(price))
            inc = amount / one_round if one_round > 0 else 0.0
            return {
                **base,
                "v4_kind": "MANUAL_BUY",
                "order_role": "MANUAL_BUY",
                "round_inc": round(inc, 6),
                "one_round": round(one_round, 2),
            }
        held = int(rt.get("total_qty", 0) or 0)
        sell_q = min(max(0, int(qty)), held)
        mult = 1.0 - (sell_q / held) if held > 0 else 1.0
        return {
            **base,
            "v4_kind": "MANUAL_SELL",
            "order_role": "MANUAL_SELL",
            "manual_sell_t_mult": round(mult, 6),
            "partial_sell": 0 < sell_q < held,
        }

    @classmethod
    def project_after_fill(
        cls,
        rt: Dict[str, Any],
        action: str,
        qty: int,
        price: float,
        metadata: Dict[str, Any],
    ) -> Dict[str, float]:
        """주문이 전량 체결된다고 가정한 T값 / 잔금 변화 예측 (주문확인 창 안내용)."""
        side = str(action).upper()
        q = max(0, int(qty))
        p = max(0.0, float(price))
        after = cls.apply_fill_to_state(
            dict(rt["state"]),
            side=side,
            v4_kind=str(metadata.get("v4_kind", "") or ""),
            fill_qty=q,
            fill_price=p,
            prev_avg_price=float(rt["avg_price"]),
            division=int(rt["division_count"]),
            round_inc=float(metadata.get("round_inc", 0.0) or 0.0),
            req_qty=q or None,
            prev_filled_qty=0,
            manual_sell_t_mult=metadata.get("manual_sell_t_mult"),
        )
        amount = q * p
        cash_before = float(rt["cash"])
        return {
            "t_before": float(rt["t_val"]),
            "t_after": float(after.get("current_round", rt["t_val"]) or 0.0),
            "cash_before": cash_before,
            "cash_after": cash_before - amount if side == "BUY" else cash_before + amount,
            "mode_after": str(after.get("v4_mode", rt["mode"])),
        }

    @staticmethod
    def _latest_price(data: pd.DataFrame, extra: Optional[Dict[str, Any]] = None) -> float:
        if extra and extra.get("current_price"):
            return float(extra["current_price"])
        norm = normalize_ohlcv(data)
        if not norm.empty:
            return float(norm["close"].iloc[-1])
        return 0.0

    # ------------------------------------------------------------------
    # 당일 주문 생성 (V4.0)
    # ------------------------------------------------------------------
    def generate_daily_signals(
        self,
        symbol: str,
        data: pd.DataFrame,
        lot: Optional[Lot] = None,
        params: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> List[Signal]:
        """
        무한매수법 V4.0 당일 매도/매수 주문 시그널 생성.
        - 일반모드: 쿼터매도(1/4 별지점 LOC) + 목표가 지정가(3/4) + (첫매수 / 전반전 2건 LOC / 후반전 1건 LOC)
        - 리버스모드: 1단계 무조건 매도(현재가 하단 LOC, 매수 없음) / 2단계 5일 평균 기준가 LOC 매도 + 잔금/4 쿼터매수
        """
        current_price = self._latest_price(data, extra)
        if current_price <= 0:
            return []

        rt = self.runtime_snapshot(symbol, lot=lot, params=params, current_price=current_price)
        eff_state = rt["state"]
        division = rt["division_count"]
        total_budget = rt["total_budget_usd"]
        target_roi = rt["target_roi"]
        max_prem = rt["max_loc_premium_ratio"]
        status = rt["status"]
        paused_sell_price = rt["paused_sell_price"]
        avg_price = rt["avg_price"]
        total_qty = rt["total_qty"]
        has_pos = rt["has_pos"]
        t_val = rt["t_val"]
        reverse = rt["reverse"]
        mode_str = rt["mode"]
        cash = rt["cash"]
        cap_price = rt["cap_price"]
        session_date = (extra or {}).get("session_date")
        if not session_date:
            from core.market_calendar import market_now

            session_date = market_now("US").strftime("%Y-%m-%d")

        signals: List[Signal] = []

        # 1. 매도 주문
        if has_pos:
            if status == "PAUSED" and paused_sell_price > 0:
                sp = round(paused_sell_price, 2)
                signals.append(
                    Signal(
                        action=SignalAction.SELL,
                        algo_id=self.id,
                        algo_version=self.version,
                        symbol=symbol,
                        market=self.market,
                        price_type=PriceType.LIMIT,
                        price=sp,
                        qty=total_qty,
                        qty_ratio=1.0,
                        conditions=[
                            Condition("일시중지 지정가($)", sp, round(avg_price, 2), ">", sp > avg_price, f"투자 일시중지 지정가 ${sp:.2f}")
                        ],
                        score=100.0,
                        reason_text=f"전량 매도 (투자 일시중지 지정가: ${sp:.2f})",
                        lot_id=lot.lot_id if lot else None,
                        metadata={
                            "v4_kind": "SELL_PAUSED",
                            "v4_mode": mode_str,
                            "order_role": "SELL_PAUSED",
                            "partial_sell": False,
                        },
                    )
                )
            elif reverse:
                signals.extend(
                    self._reverse_sell_signals(
                        symbol, current_price, eff_state, total_qty, division,
                        max_prem, data, session_date, lot,
                    )
                )
            else:
                signals.extend(
                    self._normal_sell_signals(
                        symbol, avg_price, total_qty, t_val, division, target_roi, lot,
                    )
                )

        if status in {"STOPPED", "PAUSED"}:
            return signals

        # 2. 매수 주문
        if reverse:
            signals.extend(
                self._reverse_buy_signals(
                    symbol, eff_state, cash, cap_price, data, session_date, lot,
                )
            )
        else:
            signals.extend(
                self._normal_buy_signals(
                    symbol, current_price, avg_price, total_qty, t_val,
                    division, total_budget, target_roi, cash, cap_price, max_prem, lot,
                )
            )

        return signals

    def _normal_sell_signals(
        self,
        symbol: str,
        avg_price: float,
        total_qty: int,
        t_val: float,
        division: int,
        target_roi: float,
        lot: Optional[Lot],
    ) -> List[Signal]:
        signals: List[Signal] = []
        star_pct = self.star_percent(t_val, division, target_roi)
        star_point = round(max(0.01, avg_price * (1.0 + star_pct / 100.0)), 2)
        target_price = round(avg_price * (1.0 + target_roi), 2)
        quarter_qty = total_qty // 4
        limit_qty = total_qty - quarter_qty

        if quarter_qty > 0:
            desc_q = f"쿼터매도: 보유 1/4 별지점(☆{star_pct:+.2f}%) LOC 매도 ({quarter_qty}주, ${star_point:.2f})"
            signals.append(
                Signal(
                    action=SignalAction.SELL,
                    algo_id=self.id,
                    algo_version=self.version,
                    symbol=symbol,
                    market=self.market,
                    price_type=PriceType.LOC,
                    price=star_point,
                    qty=quarter_qty,
                    qty_ratio=round(quarter_qty / total_qty, 4),
                    conditions=[
                        Condition("별지점(☆%)", round(star_pct, 2), round(star_point, 2), "==", True, desc_q)
                    ],
                    score=95.0,
                    reason_text=desc_q,
                    lot_id=lot.lot_id if lot else None,
                    metadata={
                        "v4_kind": "SELL_QUARTER",
                        "v4_mode": "NORMAL",
                        "order_role": "SELL_QUARTER",
                        "partial_sell": True,
                        "division_count": division,
                        "star_pct": round(star_pct, 4),
                        "star_point": star_point,
                    },
                )
            )

        if limit_qty > 0:
            desc_l = (
                f"{'보유 3/4' if quarter_qty > 0 else '전량'} 목표가 지정가 매도 "
                f"({limit_qty}주, ${target_price:.2f}, +{target_roi * 100:.1f}%)"
            )
            signals.append(
                Signal(
                    action=SignalAction.SELL,
                    algo_id=self.id,
                    algo_version=self.version,
                    symbol=symbol,
                    market=self.market,
                    price_type=PriceType.LIMIT,
                    price=target_price,
                    qty=limit_qty,
                    qty_ratio=round(limit_qty / total_qty, 4),
                    conditions=[
                        Condition("목표 익절가($)", target_price, round(avg_price, 2), ">", True, desc_l)
                    ],
                    score=100.0,
                    reason_text=desc_l,
                    lot_id=lot.lot_id if lot else None,
                    metadata={
                        "v4_kind": "SELL_LIMIT",
                        "v4_mode": "NORMAL",
                        "order_role": "SELL_LIMIT",
                        "partial_sell": quarter_qty > 0,
                        "division_count": division,
                        "target_price": target_price,
                    },
                )
            )
        return signals

    def _normal_buy_signals(
        self,
        symbol: str,
        current_price: float,
        avg_price: float,
        total_qty: int,
        t_val: float,
        division: int,
        total_budget: float,
        target_roi: float,
        cash: float,
        cap_price: float,
        max_prem: float,
        lot: Optional[Lot],
    ) -> List[Signal]:
        signals: List[Signal] = []
        remaining_rounds = max(1.0, float(division) - t_val)
        one_round = max(0.0, cash) / remaining_rounds
        if one_round <= 0:
            return signals

        common_meta = {
            "v4_mode": "NORMAL",
            "division_count": division,
            "total_budget_usd": total_budget,
            "target_roi": target_roi,
            "one_round": round(one_round, 2),
        }

        if total_qty <= 0 or avg_price <= 0:
            # 첫 매수: 현재가 + max_prem LOC 매수로 당일 종가 체결 유도
            price = cap_price
            qty = int(one_round / price) if price > 0 else 0
            if qty <= 0:
                return signals
            desc = f"첫 매수: 현재가 +{max_prem * 100:.0f}% LOC 매수 ({qty}주, ${price:.2f}, 1회매수금 ${one_round:,.2f})"
            signals.append(
                Signal(
                    action=SignalAction.BUY,
                    algo_id=self.id,
                    algo_version=self.version,
                    symbol=symbol,
                    market=self.market,
                    price_type=PriceType.LOC,
                    price=price,
                    qty=qty,
                    conditions=[
                        Condition("첫 매수 LOC($)", price, round(current_price, 2), ">=", True, desc)
                    ],
                    score=90.0,
                    reason_text=desc,
                    lot_id=lot.lot_id if lot else None,
                    metadata={**common_meta, "v4_kind": "BUY_FIRST", "order_role": "BUY_FIRST", "round_inc": 1.0},
                )
            )
            return signals

        star_pct = self.star_percent(t_val, division, target_roi)
        star_point = round(max(0.01, avg_price * (1.0 + star_pct / 100.0)), 2)
        raw_star_buy = round(max(0.01, star_point - 0.01), 2)
        star_buy = round(min(raw_star_buy, cap_price), 2)
        star_cap_str = " (상한캡)" if star_buy < raw_star_buy else ""
        half_division = division / 2.0

        if t_val < half_division:
            # 전반전: 절반 별지점 LOC + 절반 평단 LOC
            half = one_round / 2.0
            raw_avg_buy = round(avg_price, 2)
            avg_buy = round(min(raw_avg_buy, cap_price), 2)
            if avg_buy >= star_buy:
                avg_buy = round(max(0.01, star_buy - 0.01), 2)
            avg_cap_str = " (상한캡)" if avg_buy < raw_avg_buy else ""

            q_star = int(half / star_buy) if star_buy > 0 else 0
            q_avg = int(half / avg_buy) if avg_buy > 0 else 0

            if q_star > 0:
                desc_s = f"전반전 0.5회 별지점(☆{star_pct:+.2f}%) LOC 매수 ({q_star}주, ${star_buy:.2f}){star_cap_str}"
                signals.append(
                    Signal(
                        action=SignalAction.BUY,
                        algo_id=self.id,
                        algo_version=self.version,
                        symbol=symbol,
                        market=self.market,
                        price_type=PriceType.LOC,
                        price=star_buy,
                        qty=q_star,
                        conditions=[
                            Condition("회차(T)", round(t_val, 2), half_division, "<", True, desc_s),
                            Condition("별지점 LOC가($)", star_buy, cap_price, "<=", True, "상한 캡 이내"),
                        ],
                        score=85.0,
                        reason_text=desc_s,
                        lot_id=lot.lot_id if lot else None,
                        metadata={
                            **common_meta,
                            "v4_kind": "BUY_STAR",
                            "order_role": "BUY_STAR",
                            "round_inc": 0.5,
                            "star_pct": round(star_pct, 4),
                            "star_point": star_point,
                        },
                    )
                )
            if q_avg > 0:
                desc_a = f"전반전 0.5회 평단 LOC 매수 ({q_avg}주, ${avg_buy:.2f}){avg_cap_str}"
                signals.append(
                    Signal(
                        action=SignalAction.BUY,
                        algo_id=self.id,
                        algo_version=self.version,
                        symbol=symbol,
                        market=self.market,
                        price_type=PriceType.LOC,
                        price=avg_buy,
                        qty=q_avg,
                        conditions=[
                            Condition("회차(T)", round(t_val, 2), half_division, "<", True, desc_a),
                            Condition("평단 LOC가($)", avg_buy, cap_price, "<=", True, "상한 캡 이내"),
                        ],
                        score=85.0,
                        reason_text=desc_a,
                        lot_id=lot.lot_id if lot else None,
                        metadata={
                            **common_meta,
                            "v4_kind": "BUY_AVG",
                            "order_role": "BUY_AVG",
                            "round_inc": 0.5,
                        },
                    )
                )
        else:
            # 후반전: 1회매수금 전체 별지점 LOC
            qty = int(one_round / star_buy) if star_buy > 0 else 0
            if qty <= 0:
                return signals
            desc = f"후반전 1회 별지점(☆{star_pct:+.2f}%) LOC 매수 ({qty}주, ${star_buy:.2f}){star_cap_str}"
            signals.append(
                Signal(
                    action=SignalAction.BUY,
                    algo_id=self.id,
                    algo_version=self.version,
                    symbol=symbol,
                    market=self.market,
                    price_type=PriceType.LOC,
                    price=star_buy,
                    qty=qty,
                    conditions=[
                        Condition("회차(T)", round(t_val, 2), division, "<", True, desc),
                        Condition("별지점 LOC가($)", star_buy, cap_price, "<=", True, "상한 캡 이내"),
                    ],
                    score=80.0,
                    reason_text=desc,
                    lot_id=lot.lot_id if lot else None,
                    metadata={
                        **common_meta,
                        "v4_kind": "BUY_STAR",
                        "order_role": "BUY_STAR",
                        "round_inc": 1.0,
                        "star_pct": round(star_pct, 4),
                        "star_point": star_point,
                    },
                )
            )
        return signals

    def _reverse_sell_signals(
        self,
        symbol: str,
        current_price: float,
        state: Dict[str, Any],
        total_qty: int,
        division: int,
        max_prem: float,
        data: pd.DataFrame,
        session_date: Optional[str],
        lot: Optional[Lot],
    ) -> List[Signal]:
        signals: List[Signal] = []
        sell_qty = self.reverse_sell_qty(total_qty, division)
        if sell_qty <= 0:
            return signals

        first_day = not bool(state.get("reverse_first_sell_done", False))
        if first_day:
            floor_price = round(max(0.01, current_price * (1.0 - max_prem)), 2)
            desc = (
                f"리버스 1단계 무조건 매도: 보유 {total_qty}주의 2/{division} "
                f"({sell_qty}주, MOC 대용 LOC 하한 ${floor_price:.2f})"
            )
            signals.append(
                Signal(
                    action=SignalAction.SELL,
                    algo_id=self.id,
                    algo_version=self.version,
                    symbol=symbol,
                    market=self.market,
                    price_type=PriceType.LOC,
                    price=floor_price,
                    qty=sell_qty,
                    qty_ratio=round(sell_qty / total_qty, 4),
                    conditions=[
                        Condition("리버스모드", "1단계", "무조건 매도", "==", True, desc)
                    ],
                    score=95.0,
                    reason_text=desc,
                    lot_id=lot.lot_id if lot else None,
                    metadata={
                        "v4_kind": "REV_SELL_FIRST",
                        "v4_mode": "REVERSE",
                        "order_role": "REV_SELL_FIRST",
                        "partial_sell": True,
                        "division_count": division,
                    },
                )
            )
            return signals

        base = self.reverse_base_price(data, session_date=session_date)
        if base is None:
            logger.warning("[%s] 리버스 기준가(5일 종가 평균) 계산 불가: 일봉 데이터 부족", symbol)
            return signals

        price = round(base, 2)
        desc = f"리버스 매도: 5일 평균 기준가 LOC 매도 ({sell_qty}주, ${price:.2f})"
        signals.append(
            Signal(
                action=SignalAction.SELL,
                algo_id=self.id,
                algo_version=self.version,
                symbol=symbol,
                market=self.market,
                price_type=PriceType.LOC,
                price=price,
                qty=sell_qty,
                qty_ratio=round(sell_qty / total_qty, 4),
                conditions=[
                    Condition("리버스 기준가($)", price, round(current_price, 2), "==", True, desc)
                ],
                score=90.0,
                reason_text=desc,
                lot_id=lot.lot_id if lot else None,
                metadata={
                    "v4_kind": "REV_SELL",
                    "v4_mode": "REVERSE",
                    "order_role": "REV_SELL",
                    "partial_sell": True,
                    "division_count": division,
                    "base_price": base,
                },
            )
        )
        return signals

    def _reverse_buy_signals(
        self,
        symbol: str,
        state: Dict[str, Any],
        cash: float,
        cap_price: float,
        data: pd.DataFrame,
        session_date: Optional[str],
        lot: Optional[Lot],
    ) -> List[Signal]:
        if not bool(state.get("reverse_first_sell_done", False)):
            return []  # 리버스 1단계는 매수 없음

        base = self.reverse_base_price(data, session_date=session_date)
        if base is None:
            return []

        amount = max(0.0, cash) / 4.0
        raw_price = round(max(0.01, base - 0.01), 2)
        price = round(min(raw_price, cap_price), 2)
        qty = int(amount / price) if price > 0 else 0
        if qty <= 0:
            return []

        desc = f"리버스 쿼터매수: 잔금/4 기준가 LOC 매수 ({qty}주, ${price:.2f}, ${amount:,.2f})"
        return [
            Signal(
                action=SignalAction.BUY,
                algo_id=self.id,
                algo_version=self.version,
                symbol=symbol,
                market=self.market,
                price_type=PriceType.LOC,
                price=price,
                qty=qty,
                conditions=[
                    Condition("리버스 쿼터매수($)", round(amount, 2), price, ">=", True, desc)
                ],
                score=80.0,
                reason_text=desc,
                lot_id=lot.lot_id if lot else None,
                metadata={
                    "v4_kind": "REV_BUY",
                    "v4_mode": "REVERSE",
                    "order_role": "REV_BUY",
                    "round_inc": 0.0,
                    "base_price": base,
                    "quarter_buy_amount": round(amount, 2),
                },
            )
        ]

    def evaluate_entry(
        self,
        symbol: str,
        data: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Signal]:
        lot = (extra or {}).get("existing_lot")
        signals = self.generate_daily_signals(symbol, data, lot=lot, params=params, extra=extra)
        buys = [s for s in signals if s.action == SignalAction.BUY]
        return buys[0] if buys else None

    def evaluate_exit(
        self,
        lot: Lot,
        data: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Signal]:
        signals = self.generate_daily_signals(lot.symbol, data, lot=lot, params=params, extra=extra)
        sells = [s for s in signals if s.action == SignalAction.SELL]
        return sells[0] if sells else None
