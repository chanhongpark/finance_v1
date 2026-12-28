"""
Default settings and verified KRX pension-eligible ETF mappings for HAA + LAA.
All KR ETF symbols below are verified against `data/shared/listing_KRX_ETF.json`.
"""
from __future__ import annotations

from typing import Any, Dict, List


def default_pension_settings() -> Dict[str, str]:
    return {
        "haa_weight": "0.5",
        "laa_weight": "0.5",
        "haa_momentum_method": "avg_13612",   # "avg_13612" (원본 HAA) | "weighted_13612w"
        "laa_trend_method": "sma200",         # "sma200" | "monthly_sma10"
        "include_existing_in_equity": "false",
        "min_trade_krw": "100000",
        "manual_cash_krw": "0",
        "manual_unrate_value": "",
        "manual_unrate_ma12": "",
    }


def default_asset_map_rows() -> List[Dict[str, Any]]:
    """
    Default slot mapping between US signal tickers and KR-listed pension ETFs.
    Note: `TIP` is signal-only (canary asset) and has no `kr_symbol`.
    `DBC` defaults to `411060` (ACE KRX금현물) and can be changed in the UI.
    """
    return [
        # HAA Canary (signal only)
        {"slot_key": "HAA_CANARY_TIP", "strategy": "HAA", "role": "CANARY", "us_ticker": "TIP", "kr_symbol": "", "kr_name": "(시그널 전용)", "enabled": "true"},
        # HAA Offensive (8 assets, pick top 4)
        {"slot_key": "HAA_OFF_SPY", "strategy": "HAA", "role": "OFFENSIVE", "us_ticker": "SPY", "kr_symbol": "360750", "kr_name": "TIGER 미국S&P500", "enabled": "true"},
        {"slot_key": "HAA_OFF_IWM", "strategy": "HAA", "role": "OFFENSIVE", "us_ticker": "IWM", "kr_symbol": "280930", "kr_name": "KODEX 미국러셀2000(H)", "enabled": "true"},
        {"slot_key": "HAA_OFF_VEA", "strategy": "HAA", "role": "OFFENSIVE", "us_ticker": "VEA", "kr_symbol": "251350", "kr_name": "KODEX MSCI선진국", "enabled": "true"},
        {"slot_key": "HAA_OFF_VWO", "strategy": "HAA", "role": "OFFENSIVE", "us_ticker": "VWO", "kr_symbol": "195980", "kr_name": "PLUS 신흥국MSCI(합성 H)", "enabled": "true"},
        {"slot_key": "HAA_OFF_VNQ", "strategy": "HAA", "role": "OFFENSIVE", "us_ticker": "VNQ", "kr_symbol": "352560", "kr_name": "KODEX 미국부동산리츠(H)", "enabled": "true"},
        {"slot_key": "HAA_OFF_DBC", "strategy": "HAA", "role": "OFFENSIVE", "us_ticker": "DBC", "kr_symbol": "411060", "kr_name": "ACE KRX금현물", "enabled": "true"},
        {"slot_key": "HAA_OFF_IEF", "strategy": "HAA", "role": "OFFENSIVE", "us_ticker": "IEF", "kr_symbol": "305080", "kr_name": "TIGER 미국채10년선물", "enabled": "true"},
        {"slot_key": "HAA_OFF_TLT", "strategy": "HAA", "role": "OFFENSIVE", "us_ticker": "TLT", "kr_symbol": "453850", "kr_name": "ACE 미국30년국채액티브(H)", "enabled": "true"},
        # HAA Defensive (2 assets, pick top 1)
        {"slot_key": "HAA_DEF_IEF", "strategy": "HAA", "role": "DEFENSIVE", "us_ticker": "IEF", "kr_symbol": "305080", "kr_name": "TIGER 미국채10년선물", "enabled": "true"},
        {"slot_key": "HAA_DEF_BIL", "strategy": "HAA", "role": "DEFENSIVE", "us_ticker": "BIL", "kr_symbol": "456610", "kr_name": "TIGER 미국달러SOFR금리액티브(합성)", "enabled": "true"},
        # LAA Fixed (75%, 25% each)
        {"slot_key": "LAA_FIX_IWD", "strategy": "LAA", "role": "FIXED", "us_ticker": "IWD", "kr_symbol": "360750", "kr_name": "TIGER 미국S&P500", "enabled": "true"},
        {"slot_key": "LAA_FIX_GLD", "strategy": "LAA", "role": "FIXED", "us_ticker": "GLD", "kr_symbol": "411060", "kr_name": "ACE KRX금현물", "enabled": "true"},
        {"slot_key": "LAA_FIX_IEF", "strategy": "LAA", "role": "FIXED", "us_ticker": "IEF", "kr_symbol": "305080", "kr_name": "TIGER 미국채10년선물", "enabled": "true"},
        # LAA Timing (25% risk-on vs risk-off)
        {"slot_key": "LAA_TIM_QQQ", "strategy": "LAA", "role": "TIMING_ON", "us_ticker": "QQQ", "kr_symbol": "133690", "kr_name": "TIGER 미국나스닥100", "enabled": "true"},
        {"slot_key": "LAA_TIM_SHY", "strategy": "LAA", "role": "TIMING_OFF", "us_ticker": "SHY", "kr_symbol": "329750", "kr_name": "TIGER 미국달러단기채권액티브", "enabled": "true"},
    ]


def collect_required_us_tickers(asset_map: List[Dict[str, Any]]) -> List[str]:
    tickers = {"SPY"}  # Always needed for LAA S&P500 trend filter
    for row in asset_map:
        enabled = str(row.get("enabled", "true")).strip().lower() in {"true", "1", "yes", "y", "on"}
        if not enabled:
            continue
        t = str(row.get("us_ticker", "")).strip().upper()
        if t:
            tickers.add(t)
    return sorted(tickers)


def collect_mapped_kr_symbols(asset_map: List[Dict[str, Any]]) -> Dict[str, str]:
    """Return {kr_symbol: kr_name} for all active mapped KR ETF slots."""
    out: Dict[str, str] = {}
    for row in asset_map:
        enabled = str(row.get("enabled", "true")).strip().lower() in {"true", "1", "yes", "y", "on"}
        if not enabled:
            continue
        sym = str(row.get("kr_symbol", "")).strip()
        if sym:
            if sym.isdigit() and len(sym) < 6:
                sym = sym.zfill(6)
            out[sym] = str(row.get("kr_name", "")).strip() or sym
    return out
