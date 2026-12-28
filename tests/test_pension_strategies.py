"""Unit tests for HAA(50%) + LAA(50%) pension savings strategy engine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.pension.defaults import default_asset_map_rows
from core.pension.strategies import (
    build_rebalance_plan,
    combine_allocations,
    evaluate_haa,
    evaluate_laa,
)


def _trend_series(start: float, end: float, periods: int = 320) -> pd.Series:
    idx = pd.date_range(end="2026-12-28", periods=periods, freq="B")
    vals = np.linspace(start, end, periods)
    return pd.Series(vals, index=idx)


def test_haa_offensive_and_defensive_modes() -> None:
    asset_map = default_asset_map_rows()
    closes = {
        "TIP": _trend_series(100, 115),
        "SPY": _trend_series(100, 140),
        "IWM": _trend_series(100, 130),
        "VEA": _trend_series(100, 120),
        "VWO": _trend_series(100, 110),
        "VNQ": _trend_series(100, 95),
        "DBC": _trend_series(100, 90),
        "IEF": _trend_series(100, 105),
        "TLT": _trend_series(100, 98),
        "BIL": _trend_series(100, 104),
    }
    res_on = evaluate_haa(closes, asset_map)
    assert res_on.is_offensive is True
    assert abs(sum(res_on.weights_by_kr_symbol.values()) - 1.0) < 1e-6

    # Flip canary TIP negative -> defensive mode 100% into best defensive (IEF > BIL)
    closes["TIP"] = _trend_series(115, 95)
    res_off = evaluate_haa(closes, asset_map)
    assert res_off.is_offensive is False
    assert res_off.selected_defensive == "IEF"
    assert res_off.weights_by_kr_symbol == {"305080": 1.0}


def test_haa_partial_negative_top4_redirects_to_defensive() -> None:
    asset_map = default_asset_map_rows()
    closes = {
        "TIP": _trend_series(100, 110),
        "SPY": _trend_series(100, 130),
        "IWM": _trend_series(100, 120),
        "VEA": _trend_series(100, 95),   # negative
        "VWO": _trend_series(100, 94),   # negative
        "VNQ": _trend_series(100, 93),   # negative
        "DBC": _trend_series(100, 92),   # negative
        "IEF": _trend_series(100, 91),   # negative
        "TLT": _trend_series(100, 90),   # negative
        "BIL": _trend_series(100, 104),  # positive defensive
    }
    res = evaluate_haa(closes, asset_map)
    assert res.is_offensive is True
    # 2 positive offensive (25% each) + 2 redirected to BIL (50%)
    assert abs(res.weights_by_us_ticker["SPY"] - 0.25) < 1e-6
    assert abs(res.weights_by_us_ticker["IWM"] - 0.25) < 1e-6
    assert abs(res.weights_by_us_ticker["BIL"] - 0.50) < 1e-6


def test_laa_regime_and_50_50_netting() -> None:
    asset_map = default_asset_map_rows()
    closes_up = {"SPY": _trend_series(100, 130)}
    unrate_down = pd.Series(np.linspace(4.5, 3.8, 18), index=pd.date_range("2025-07-01", periods=18, freq="ME"))
    laa_on = evaluate_laa(closes_up, unrate_down, asset_map)
    assert laa_on.is_risk_on is True
    assert laa_on.timing_ticker == "QQQ"
    assert abs(sum(laa_on.weights_by_kr_symbol.values()) - 1.0) < 1e-6

    # Both SPY < MA200 AND UNRATE > MA12 -> SHY
    closes_dn = {"SPY": _trend_series(130, 100)}
    unrate_up = pd.Series(np.linspace(3.5, 4.6, 18), index=pd.date_range("2025-07-01", periods=18, freq="ME"))
    laa_off = evaluate_laa(closes_dn, unrate_up, asset_map)
    assert laa_off.is_risk_on is False
    assert laa_off.timing_ticker == "SHY"

    haa_closes = {t: _trend_series(100, 102) for t in ("TIP", "SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT", "BIL")}
    haa_closes["TIP"] = _trend_series(110, 95)  # force defensive IEF 100%
    haa_closes["IEF"] = _trend_series(100, 110)
    haa_res = evaluate_haa(haa_closes, asset_map)
    combined, haa_c, laa_c = combine_allocations(haa_res, laa_on, 0.5, 0.5)
    assert abs(sum(combined.values()) - 1.0) < 1e-6
    # Overlapping ETF 305080 (TIGER 미국채10년선물): HAA 50% + LAA 12.5% = 62.5%
    assert abs(haa_c["305080"] - 0.50) < 1e-6
    assert abs(laa_c["305080"] - 0.125) < 1e-6
    assert abs(combined["305080"] - 0.625) < 1e-6


def test_rebalance_plan_preserves_existing_unmapped_holdings() -> None:
    combined = {"360750": 0.5, "305080": 0.5}
    haa_c = {"305080": 0.5}
    laa_c = {"360750": 0.5}
    kr_names = {"360750": "TIGER 미국S&P500", "305080": "TIGER 미국채10년선물"}
    holdings = [
        {"symbol": "360750", "name": "TIGER 미국S&P500", "qty": 10, "avg_price": 20000, "current_price": 20000},
        {"symbol": "069500", "name": "KODEX 200", "qty": 5, "avg_price": 30000, "current_price": 30000},
    ]
    rows, summary = build_rebalance_plan(
        combined_weights=combined,
        haa_contrib=haa_c,
        laa_contrib=laa_c,
        kr_names=kr_names,
        holdings=holdings,
        cash_krw=200_000,
        live_prices={"360750": 20000, "305080": 10000, "069500": 30000},
        include_existing_in_equity=False,
        min_trade_krw=50_000,
    )
    existing_row = next(r for r in rows if r.symbol == "069500")
    assert existing_row.classification == "EXISTING"
    assert existing_row.order_side == "HOLD"
    assert existing_row.order_qty == 0
    assert summary["existing_stock_value"] == 150_000
    assert summary["strategy_stock_value"] == 200_000
    assert summary["rebalance_base_equity"] == 400_000  # 200k strategy + 200k cash
    assert summary["total_account_value"] == 550_000
