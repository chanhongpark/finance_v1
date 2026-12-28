"""
Pure calculation engine for HAA (50%) + LAA (50%) pension savings asset allocation.
All calculations are deterministic and side-effect free for straightforward unit testing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


@dataclass
class MomentumDetail:
    us_ticker: str
    kr_symbol: str
    kr_name: str
    role: str
    r1m: Optional[float] = None
    r3m: Optional[float] = None
    r6m: Optional[float] = None
    r12m: Optional[float] = None
    score: Optional[float] = None
    selected: bool = False
    allocated_weight: float = 0.0
    note: str = ""


@dataclass
class HAAResult:
    method: str
    canary_ticker: str
    canary_score: Optional[float]
    is_offensive: bool
    mode_label: str
    selected_defensive: str
    offensive_details: List[MomentumDetail] = field(default_factory=list)
    defensive_details: List[MomentumDetail] = field(default_factory=list)
    weights_by_kr_symbol: Dict[str, float] = field(default_factory=dict)
    weights_by_us_ticker: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


@dataclass
class LAAResult:
    trend_method: str
    sp500_price: Optional[float]
    sp500_ma: Optional[float]
    sp500_above_ma: Optional[bool]
    unrate_value: Optional[float]
    unrate_ma12: Optional[float]
    unrate_below_ma12: Optional[bool]
    is_risk_on: bool
    regime_label: str
    timing_ticker: str
    weights_by_kr_symbol: Dict[str, float] = field(default_factory=dict)
    weights_by_us_ticker: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


@dataclass
class RebalanceRow:
    symbol: str
    name: str
    classification: str           # "STRATEGY" | "EXISTING"
    haa_target_weight: float
    laa_target_weight: float
    target_weight: float
    current_weight: float
    target_value_krw: float
    current_value_krw: float
    diff_value_krw: float
    qty: int
    price: float
    order_side: str               # "BUY" | "SELL" | "HOLD"
    order_qty: int
    order_amount_krw: float


def to_monthly_closes(daily_closes: pd.Series) -> pd.Series:
    """Resample daily close prices to month-end closing prices."""
    if daily_closes is None or daily_closes.empty:
        return pd.Series(dtype=float)
    s = daily_closes.dropna().sort_index()
    if not isinstance(s.index, pd.DatetimeIndex):
        s.index = pd.to_datetime(s.index, errors="coerce")
        s = s[~s.index.isna()].sort_index()
    return s.resample("ME").last().dropna()


def calc_haa_momentum(
    monthly_closes: pd.Series,
    method: str = "avg_13612",
) -> Tuple[Optional[float], Dict[str, Optional[float]]]:
    """
    Compute 1/3/6/12-month momentum score.
    - `avg_13612`: (r1 + r3 + r6 + r12) / 4  (original HAA paper)
    - `weighted_13612w`: 12*r1 + 4*r3 + 2*r6 + 1*r12 (classic Keller 13612W)
    """
    returns: Dict[str, Optional[float]] = {"r1m": None, "r3m": None, "r6m": None, "r12m": None}
    if monthly_closes is None or len(monthly_closes) < 13:
        return None, returns
    s = monthly_closes.dropna().sort_index()
    if len(s) < 13:
        return None, returns

    last = float(s.iloc[-1])
    if last <= 0:
        return None, returns

    lookbacks = [("r1m", 1), ("r3m", 3), ("r6m", 6), ("r12m", 12)]
    for key, months in lookbacks:
        prev = float(s.iloc[-(months + 1)])
        if prev <= 0:
            return None, returns
        returns[key] = (last / prev) - 1.0

    r1, r3, r6, r12 = returns["r1m"], returns["r3m"], returns["r6m"], returns["r12m"]
    if any(v is None for v in (r1, r3, r6, r12)):
        return None, returns
    if method == "weighted_13612w":
        score = (12.0 * float(r1)) + (4.0 * float(r3)) + (2.0 * float(r6)) + (1.0 * float(r12))
    else:
        score = (float(r1) + float(r3) + float(r6) + float(r12)) / 4.0
    return score, returns


def _is_enabled(row: Dict[str, Any]) -> bool:
    return str(row.get("enabled", "true")).strip().lower() in {"true", "1", "yes", "y", "on"}


def evaluate_haa(
    daily_closes_by_ticker: Dict[str, pd.Series],
    asset_map: List[Dict[str, Any]],
    method: str = "avg_13612",
    top_n: int = 4,
) -> HAAResult:
    """Evaluate HAA strategy signals and output normalized weights (sum = 1.0)."""
    warnings: List[str] = []
    canary_rows = [r for r in asset_map if r.get("strategy") == "HAA" and r.get("role") == "CANARY" and _is_enabled(r)]
    offensive_rows = [r for r in asset_map if r.get("strategy") == "HAA" and r.get("role") == "OFFENSIVE" and _is_enabled(r)]
    defensive_rows = [r for r in asset_map if r.get("strategy") == "HAA" and r.get("role") == "DEFENSIVE" and _is_enabled(r)]

    canary_ticker = str(canary_rows[0]["us_ticker"]).upper() if canary_rows else "TIP"
    canary_monthly = to_monthly_closes(daily_closes_by_ticker.get(canary_ticker, pd.Series(dtype=float)))
    canary_score, _ = calc_haa_momentum(canary_monthly, method=method)
    if canary_score is None:
        warnings.append(f"카나리아 자산({canary_ticker}) 데이터 부족 → 보수적으로 방어 모드 적용")
    is_offensive = (canary_score is not None) and (canary_score > 0.0)

    defensive_details: List[MomentumDetail] = []
    for row in defensive_rows:
        t = str(row.get("us_ticker", "")).upper()
        kr_sym = str(row.get("kr_symbol", "")).strip()
        kr_name = str(row.get("kr_name", "")).strip() or kr_sym
        monthly = to_monthly_closes(daily_closes_by_ticker.get(t, pd.Series(dtype=float)))
        score, rets = calc_haa_momentum(monthly, method=method)
        if score is None:
            warnings.append(f"HAA 방어 자산({t}) 데이터 부족")
        defensive_details.append(
            MomentumDetail(
                us_ticker=t,
                kr_symbol=kr_sym,
                kr_name=kr_name,
                role="DEFENSIVE",
                r1m=rets["r1m"],
                r3m=rets["r3m"],
                r6m=rets["r6m"],
                r12m=rets["r12m"],
                score=score,
            )
        )

    best_def: Optional[MomentumDetail] = None
    scored_def = [d for d in defensive_details if d.score is not None]
    if scored_def:
        best_def = max(scored_def, key=lambda d: float(d.score))
    elif defensive_details:
        best_def = defensive_details[0]

    offensive_details: List[MomentumDetail] = []
    for row in offensive_rows:
        t = str(row.get("us_ticker", "")).upper()
        kr_sym = str(row.get("kr_symbol", "")).strip()
        kr_name = str(row.get("kr_name", "")).strip() or kr_sym
        monthly = to_monthly_closes(daily_closes_by_ticker.get(t, pd.Series(dtype=float)))
        score, rets = calc_haa_momentum(monthly, method=method)
        if score is None:
            warnings.append(f"HAA 공격 자산({t}) 데이터 부족")
        offensive_details.append(
            MomentumDetail(
                us_ticker=t,
                kr_symbol=kr_sym,
                kr_name=kr_name,
                role="OFFENSIVE",
                r1m=rets["r1m"],
                r3m=rets["r3m"],
                r6m=rets["r6m"],
                r12m=rets["r12m"],
                score=score,
            )
        )

    weights_us: Dict[str, float] = {}
    weights_kr: Dict[str, float] = {}
    selected_def_ticker = best_def.us_ticker if best_def else ""

    if not is_offensive:
        if best_def is not None:
            best_def.selected = True
            best_def.allocated_weight = 1.0
            best_def.note = "방어 모드 100%"
            weights_us[best_def.us_ticker] = 1.0
            if best_def.kr_symbol:
                weights_kr[best_def.kr_symbol] = 1.0
    else:
        ranked = sorted(
            [d for d in offensive_details if d.score is not None],
            key=lambda d: float(d.score),
            reverse=True,
        )
        slot_count = max(1, min(top_n, len(ranked) if ranked else top_n))
        slot_weight = 1.0 / slot_count
        defensive_overflow = 0.0
        for d in ranked[:slot_count]:
            if d.score is not None and d.score > 0.0:
                d.selected = True
                d.allocated_weight = slot_weight
                d.note = f"상위 {slot_count}개 진입"
                weights_us[d.us_ticker] = weights_us.get(d.us_ticker, 0.0) + slot_weight
                if d.kr_symbol:
                    weights_kr[d.kr_symbol] = weights_kr.get(d.kr_symbol, 0.0) + slot_weight
            else:
                d.note = "모멘텀 ≤ 0 → 방어 대체"
                defensive_overflow += slot_weight
        missing_slots = slot_count - len(ranked[:slot_count])
        if missing_slots > 0:
            defensive_overflow += missing_slots * slot_weight
        if defensive_overflow > 0 and best_def is not None:
            best_def.selected = True
            best_def.allocated_weight += defensive_overflow
            best_def.note = f"대체 비중 {defensive_overflow * 100:.1f}%"
            weights_us[best_def.us_ticker] = weights_us.get(best_def.us_ticker, 0.0) + defensive_overflow
            if best_def.kr_symbol:
                weights_kr[best_def.kr_symbol] = weights_kr.get(best_def.kr_symbol, 0.0) + defensive_overflow

    return HAAResult(
        method=method,
        canary_ticker=canary_ticker,
        canary_score=canary_score,
        is_offensive=is_offensive,
        mode_label="공격 모드 (ON)" if is_offensive else "방어 모드 (OFF)",
        selected_defensive=selected_def_ticker,
        offensive_details=sorted(
            offensive_details,
            key=lambda d: (d.score is not None, float(d.score) if d.score is not None else -999.0),
            reverse=True,
        ),
        defensive_details=sorted(
            defensive_details,
            key=lambda d: (d.score is not None, float(d.score) if d.score is not None else -999.0),
            reverse=True,
        ),
        weights_by_kr_symbol=weights_kr,
        weights_by_us_ticker=weights_us,
        warnings=warnings,
    )


def evaluate_laa(
    daily_closes_by_ticker: Dict[str, pd.Series],
    unrate_series: Optional[pd.Series],
    asset_map: List[Dict[str, Any]],
    trend_method: str = "sma200",
    manual_unrate_value: Optional[float] = None,
    manual_unrate_ma12: Optional[float] = None,
) -> LAAResult:
    """
    Evaluate LAA (Lethargic Asset Allocation) strategy:
    - Fixed 75%: 25% each of IWD, GLD, IEF
    - Timing 25%: QQQ if (S&P500 > MA AND UNRATE < 12M MA) else SHY
    """
    warnings: List[str] = []
    spy_series = daily_closes_by_ticker.get("SPY", pd.Series(dtype=float)).dropna().sort_index()
    sp500_price: Optional[float] = None
    sp500_ma: Optional[float] = None
    sp500_above_ma: Optional[bool] = None

    if trend_method == "monthly_sma10":
        monthly_spy = to_monthly_closes(spy_series)
        if len(monthly_spy) >= 10:
            sp500_price = float(monthly_spy.iloc[-1])
            sp500_ma = float(monthly_spy.iloc[-10:].mean())
            sp500_above_ma = sp500_price > sp500_ma
        else:
            warnings.append("SPY 월봉 데이터 부족 (10개월 미만)")
    else:
        if len(spy_series) >= 200:
            sp500_price = float(spy_series.iloc[-1])
            sp500_ma = float(spy_series.iloc[-200:].mean())
            sp500_above_ma = sp500_price > sp500_ma
        else:
            warnings.append("SPY 일봉 데이터 부족 (200거래일 미만)")

    unrate_value: Optional[float] = None
    unrate_ma12: Optional[float] = None
    unrate_below_ma12: Optional[bool] = None

    if manual_unrate_value is not None and manual_unrate_ma12 is not None:
        unrate_value = float(manual_unrate_value)
        unrate_ma12 = float(manual_unrate_ma12)
        unrate_below_ma12 = unrate_value < unrate_ma12
    elif unrate_series is not None and len(unrate_series.dropna()) >= 12:
        u = unrate_series.dropna().sort_index()
        unrate_value = float(u.iloc[-1])
        unrate_ma12 = float(u.iloc[-12:].mean())
        unrate_below_ma12 = unrate_value < unrate_ma12
    else:
        warnings.append("미국 실업률(UNRATE) 데이터 부족 → 설정에서 수동 입력하거나 방어(SHY)로 처리")

    # Classic LAA rule: hold SHY only when BOTH SPY < MA AND UNRATE > 12M MA (recession + downtrend).
    # Note: wait — original LAA holds QQQ unless (SPY < MA200 AND UNRATE > MA12).
    if sp500_above_ma is None or unrate_below_ma12 is None:
        is_risk_on = False
    else:
        is_risk_on = not ((not sp500_above_ma) and (not unrate_below_ma12))

    regime_label = "확장/성장 (QQQ)" if is_risk_on else "침체/방어 (SHY)"
    laa_rows = [r for r in asset_map if r.get("strategy") == "LAA" and _is_enabled(r)]
    fixed_rows = [r for r in laa_rows if r.get("role") == "FIXED"]
    timing_role = "TIMING_ON" if is_risk_on else "TIMING_OFF"
    timing_rows = [r for r in laa_rows if r.get("role") == timing_role]

    weights_us: Dict[str, float] = {}
    weights_kr: Dict[str, float] = {}
    for row in fixed_rows:
        w = 0.25 if len(fixed_rows) == 3 else (0.75 / max(len(fixed_rows), 1))
        t = str(row.get("us_ticker", "")).upper()
        kr_sym = str(row.get("kr_symbol", "")).strip()
        if t:
            weights_us[t] = weights_us.get(t, 0.0) + w
        if kr_sym:
            weights_kr[kr_sym] = weights_kr.get(kr_sym, 0.0) + w

    timing_ticker = ""
    if timing_rows:
        row = timing_rows[0]
        timing_ticker = str(row.get("us_ticker", "")).upper()
        kr_sym = str(row.get("kr_symbol", "")).strip()
        if timing_ticker:
            weights_us[timing_ticker] = weights_us.get(timing_ticker, 0.0) + 0.25
        if kr_sym:
            weights_kr[kr_sym] = weights_kr.get(kr_sym, 0.0) + 0.25

    return LAAResult(
        trend_method=trend_method,
        sp500_price=sp500_price,
        sp500_ma=sp500_ma,
        sp500_above_ma=sp500_above_ma,
        unrate_value=unrate_value,
        unrate_ma12=unrate_ma12,
        unrate_below_ma12=unrate_below_ma12,
        is_risk_on=is_risk_on,
        regime_label=regime_label,
        timing_ticker=timing_ticker,
        weights_by_kr_symbol=weights_kr,
        weights_by_us_ticker=weights_us,
        warnings=warnings,
    )


def combine_allocations(
    haa: HAAResult,
    laa: LAAResult,
    haa_weight: float = 0.5,
    laa_weight: float = 0.5,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Combine HAA and LAA target weights by KR symbol (Netting overlapping ETFs).
    Returns `(combined_weights, haa_contrib_weights, laa_contrib_weights)`.
    """
    total = float(haa_weight) + float(laa_weight)
    if total <= 0:
        hw, lw = 0.5, 0.5
    else:
        hw, lw = float(haa_weight) / total, float(laa_weight) / total

    haa_contrib = {sym: w * hw for sym, w in haa.weights_by_kr_symbol.items() if w > 0}
    laa_contrib = {sym: w * lw for sym, w in laa.weights_by_kr_symbol.items() if w > 0}

    combined: Dict[str, float] = {}
    for sym in set(haa_contrib) | set(laa_contrib):
        combined[sym] = haa_contrib.get(sym, 0.0) + laa_contrib.get(sym, 0.0)
    return combined, haa_contrib, laa_contrib


def build_rebalance_plan(
    combined_weights: Dict[str, float],
    haa_contrib: Dict[str, float],
    laa_contrib: Dict[str, float],
    kr_names: Dict[str, str],
    holdings: List[Dict[str, Any]],
    cash_krw: float,
    live_prices: Dict[str, float],
    include_existing_in_equity: bool = False,
    min_trade_krw: float = 100_000.0,
) -> Tuple[List[RebalanceRow], Dict[str, float]]:
    """
    Build rebalance rows for ALL holdings (both strategy-mapped and existing unmapped).
    - Existing unmapped holdings are ALWAYS displayed with `classification='EXISTING'`
      and `order_side='HOLD'` (never auto-sold).
    - When `include_existing_in_equity=False`, strategy target values are computed from
      `(strategy_holdings_value + cash_krw)` so existing long-term holdings stay untouched.
    """
    holding_by_sym: Dict[str, Dict[str, Any]] = {}
    for h in holdings:
        sym = str(h.get("symbol", "")).strip()
        if sym:
            holding_by_sym[sym] = h

    strategy_syms = set(combined_weights.keys())
    all_syms = sorted(strategy_syms | set(holding_by_sym.keys()))

    strategy_stock_value = 0.0
    existing_stock_value = 0.0
    for sym in all_syms:
        h = holding_by_sym.get(sym, {})
        qty = int(float(h.get("qty", 0) or 0))
        price = float(live_prices.get(sym) or h.get("current_price") or h.get("avg_price") or 0.0)
        val = qty * price
        if sym in strategy_syms:
            strategy_stock_value += val
        else:
            existing_stock_value += val

    total_account_value = strategy_stock_value + existing_stock_value + max(0.0, float(cash_krw))
    rebalance_base_equity = (
        total_account_value
        if include_existing_in_equity
        else (strategy_stock_value + max(0.0, float(cash_krw)))
    )

    rows: List[RebalanceRow] = []
    for sym in all_syms:
        h = holding_by_sym.get(sym, {})
        qty = int(float(h.get("qty", 0) or 0))
        price = float(live_prices.get(sym) or h.get("current_price") or h.get("avg_price") or 0.0)
        curr_val = qty * price
        name = kr_names.get(sym) or str(h.get("name", "")).strip() or sym
        is_strategy = sym in strategy_syms
        classification = "STRATEGY" if is_strategy else "EXISTING"

        tw = float(combined_weights.get(sym, 0.0)) if is_strategy else 0.0
        target_val = rebalance_base_equity * tw if is_strategy else curr_val
        diff_val = (target_val - curr_val) if is_strategy else 0.0
        curr_w = (curr_val / rebalance_base_equity) if (is_strategy and rebalance_base_equity > 0) else (
            (curr_val / total_account_value) if total_account_value > 0 else 0.0
        )

        order_side = "HOLD"
        order_qty = 0
        order_amount = 0.0
        if is_strategy and price > 0 and abs(diff_val) >= float(min_trade_krw):
            raw_qty = int(abs(diff_val) // price)
            if raw_qty > 0:
                if diff_val > 0:
                    order_side = "BUY"
                    order_qty = raw_qty
                else:
                    order_side = "SELL"
                    order_qty = min(raw_qty, qty)
                order_amount = order_qty * price
                if order_qty == 0:
                    order_side = "HOLD"

        rows.append(
            RebalanceRow(
                symbol=sym,
                name=name,
                classification=classification,
                haa_target_weight=float(haa_contrib.get(sym, 0.0)) if is_strategy else 0.0,
                laa_target_weight=float(laa_contrib.get(sym, 0.0)) if is_strategy else 0.0,
                target_weight=tw,
                current_weight=curr_w,
                target_value_krw=target_val,
                current_value_krw=curr_val,
                diff_value_krw=diff_val,
                qty=qty,
                price=price,
                order_side=order_side,
                order_qty=order_qty,
                order_amount_krw=order_amount,
            )
        )

    rows.sort(key=lambda r: (0 if r.classification == "STRATEGY" else 1, -r.target_weight, -r.current_value_krw, r.symbol))
    summary = {
        "strategy_stock_value": strategy_stock_value,
        "existing_stock_value": existing_stock_value,
        "cash_krw": max(0.0, float(cash_krw)),
        "rebalance_base_equity": rebalance_base_equity,
        "total_account_value": total_account_value,
    }
    return rows, summary
