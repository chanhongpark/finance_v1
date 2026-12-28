"""
Dedicated Google Sheet schema for the pension savings (연금저축) HAA + LAA portfolio.
Completely isolated from the main trading ledger schema in core/sheets/schema.py.
"""
from __future__ import annotations

from typing import Dict, List

PENSION_SCHEMA_VERSION = "1.0.0"

PENSION_SHEET_SCHEMAS: Dict[str, List[str]] = {
    "Settings": [
        "key",
        "value",
        "updated_at",
    ],
    "AssetMap": [
        "slot_key",
        "strategy",
        "role",
        "us_ticker",
        "kr_symbol",
        "kr_name",
        "enabled",
        "updated_at",
    ],
    "Holdings": [
        "symbol",
        "name",
        "qty",
        "avg_price",
        "current_price",
        "classification",
        "updated_at",
        "note",
    ],
    "Trades": [
        "trade_id",
        "trade_date",
        "symbol",
        "name",
        "side",
        "qty",
        "price",
        "amount",
        "fee",
        "order_no",
        "strategy_source",
        "note",
    ],
    "Rebalances": [
        "rebalance_id",
        "rebalance_date",
        "canary_score",
        "haa_mode",
        "laa_regime",
        "unrate_value",
        "unrate_ma12",
        "haa_weights_json",
        "laa_weights_json",
        "combined_weights_json",
        "total_equity_krw",
        "status",
        "note",
    ],
    "Audit": [
        "ts",
        "actor",
        "action",
        "detail",
    ],
}


def compute_missing_pension_columns(tab_name: str, existing_headers: List[str]) -> List[str]:
    """Return any required columns missing from an existing pension worksheet header row."""
    expected = PENSION_SHEET_SCHEMAS.get(tab_name, [])
    existing_set = {h.strip() for h in existing_headers if h}
    return [col for col in expected if col not in existing_set]
