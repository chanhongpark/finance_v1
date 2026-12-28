"""
UserContext-injected dedicated Google Sheet manager for pension savings (연금저축).

Features:
- Strictly bound to `ctx.pension_sheet_id` (enforces `ctx.assert_pension_sheet_access`).
- Reuses `GSpreadBackend` / `InMemorySheetBackend` from `core.sheets.user_sheet_manager`.
- Uses isolated local pending queue: `data/<safe_user_id>/pension_pending_writes.json`.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from core.context import UserContext
from core.ledger.models import utc_now_iso
from core.pension.defaults import default_asset_map_rows, default_pension_settings
from core.sheets.pension_schema import PENSION_SCHEMA_VERSION, PENSION_SHEET_SCHEMAS
from core.sheets.user_sheet_manager import (
    GSpreadBackend,
    InMemorySheetBackend,
    SheetBackend,
)

logger = logging.getLogger(__name__)


class PensionSheetManager:
    """Dedicated Google Sheet manager for one user's pension savings account."""

    _LEDGER_TABS = frozenset({"Holdings", "Trades", "Rebalances"})

    def __init__(
        self,
        ctx: UserContext,
        backend: Optional[SheetBackend] = None,
        cache_ttl_seconds: float = 180.0,
        ledger_cache_ttl_seconds: float = 45.0,
        target_sheet_id: Optional[str] = None,
    ) -> None:
        effective_sheet_id = target_sheet_id if target_sheet_id is not None else ctx.pension_sheet_id
        ctx.assert_pension_sheet_access(effective_sheet_id)

        self.ctx = ctx
        self.sheet_id = effective_sheet_id
        self.cache_ttl_seconds = cache_ttl_seconds
        self.ledger_cache_ttl_seconds = min(cache_ttl_seconds, ledger_cache_ttl_seconds)
        self._read_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self._pending_queue_path: Path = ctx.resolve_user_path("pension_pending_writes.json")

        if backend is not None:
            self._backend = backend
        elif ctx.credentials.gcp_service_account:
            self._backend = GSpreadBackend(self.sheet_id, ctx.credentials.gcp_service_account)
        else:
            logger.info(
                "No GCP service account configured for pension sheet '%s'; using InMemorySheetBackend",
                ctx.user_id,
            )
            self._backend = InMemorySheetBackend(self.sheet_id)

        self.ensure_schema()

    @property
    def is_in_memory(self) -> bool:
        return isinstance(self._backend, InMemorySheetBackend)

    def ensure_schema(self) -> None:
        """Verify all pension worksheets exist and seed defaults on first run."""
        self._backend.ensure_worksheets_batch(PENSION_SHEET_SCHEMAS)
        try:
            self.prefetch_tabs(["Settings", "AssetMap"])
        except Exception as exc:
            logger.warning("Pension startup batch prefetch skipped: %s", exc)

        settings = self.load_settings()
        if settings.get("schema_version") != PENSION_SCHEMA_VERSION:
            merged = dict(default_pension_settings())
            merged.update(settings)
            merged["schema_version"] = PENSION_SCHEMA_VERSION
            self.save_settings(merged)

        asset_map = self.load_asset_map()
        if not asset_map:
            self.save_asset_map(default_asset_map_rows())

    def invalidate_cache(self, tab_name: Optional[str] = None) -> None:
        if tab_name:
            self._read_cache.pop(tab_name, None)
        else:
            self._read_cache.clear()

    def _ttl_for_tab(self, tab_name: str) -> float:
        return self.ledger_cache_ttl_seconds if tab_name in self._LEDGER_TABS else self.cache_ttl_seconds

    def prefetch_tabs(self, tab_names: List[str] | Tuple[str, ...], force: bool = False) -> None:
        now = time.monotonic()
        to_fetch: List[str] = []
        for tab in tab_names:
            if tab in to_fetch:
                continue
            if not force and tab in self._read_cache:
                ts, _ = self._read_cache[tab]
                if (now - ts) < self._ttl_for_tab(tab):
                    continue
            to_fetch.append(tab)
        if not to_fetch:
            return
        fetched = self._backend.read_records_batch(to_fetch)
        done_ts = time.monotonic()
        for tab in to_fetch:
            if tab in fetched:
                self._read_cache[tab] = (done_ts, [dict(r) for r in fetched[tab]])

    def _read_tab(self, tab_name: str, use_cache: bool = True) -> List[Dict[str, Any]]:
        now = time.monotonic()
        if use_cache and tab_name in self._read_cache:
            ts, cached = self._read_cache[tab_name]
            if (now - ts) < self._ttl_for_tab(tab_name):
                return [dict(r) for r in cached]
        records = self._backend.read_records(tab_name)
        self._read_cache[tab_name] = (now, [dict(r) for r in records])
        return records

    def _enqueue_failed_write(self, op: str, tab_name: str, payload: Any, **extra: Any) -> None:
        queue: List[Dict[str, Any]] = []
        if self._pending_queue_path.exists():
            try:
                queue = json.loads(self._pending_queue_path.read_text(encoding="utf-8"))
            except Exception:
                queue = []
        entry: Dict[str, Any] = {"ts": utc_now_iso(), "op": op, "tab": tab_name, "payload": payload}
        entry.update(extra)
        queue.append(entry)
        self._pending_queue_path.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")

    def flush_pending_writes(self) -> int:
        if not self._pending_queue_path.exists():
            return 0
        try:
            queue = json.loads(self._pending_queue_path.read_text(encoding="utf-8"))
        except Exception:
            return 0
        if not queue:
            return 0

        remaining: List[Dict[str, Any]] = []
        flushed = 0
        for idx, item in enumerate(queue):
            try:
                op = item.get("op")
                tab = item["tab"]
                if op == "append_rows":
                    payload = item["payload"]
                    headers = self._backend.get_headers(tab) or PENSION_SHEET_SCHEMAS[tab]
                    if tab == "Trades":
                        existing = self._backend.read_records("Trades")
                        existing_ids = {
                            str(r.get("trade_id", "")).strip()
                            for r in existing
                            if r.get("trade_id")
                        }
                        payload = [
                            d for d in payload
                            if str(d.get("trade_id", "")).strip() not in existing_ids
                        ]
                    if payload:
                        rows = [[d.get(col, "") for col in headers] for d in payload]
                        self._backend.append_rows(tab, rows)
                        self.invalidate_cache(tab)
                    flushed += 1
                elif op == "upsert_rows":
                    key_col = str(item.get("key_col", "symbol"))
                    self._backend.upsert_rows_by_key(tab, key_col, item["payload"])
                    self.invalidate_cache(tab)
                    flushed += 1
            except Exception as exc:
                logger.warning("Failed to flush pension pending write for %s: %s", item.get("tab"), exc)
                remaining.extend(queue[idx:])
                break

        self._pending_queue_path.write_text(json.dumps(remaining, ensure_ascii=False, indent=2), encoding="utf-8")
        return flushed

    def _safe_append(self, tab_name: str, dicts: List[Dict[str, Any]]) -> bool:
        if not dicts:
            return True
        headers = self._backend.get_headers(tab_name) or PENSION_SHEET_SCHEMAS[tab_name]
        rows = [[d.get(col, "") for col in headers] for d in dicts]
        try:
            self._backend.append_rows(tab_name, rows)
            self.invalidate_cache(tab_name)
            return True
        except Exception as exc:
            logger.error("Pension sheet append failed for %s (%s); queuing locally", tab_name, exc)
            self._enqueue_failed_write("append_rows", tab_name, dicts)
            return False

    def _safe_upsert(self, tab_name: str, key_col: str, dicts: List[Dict[str, Any]]) -> bool:
        if not dicts:
            return True
        try:
            self._backend.upsert_rows_by_key(tab_name, key_col, dicts)
            self.invalidate_cache(tab_name)
            return True
        except Exception as exc:
            logger.error("Pension sheet upsert failed for %s (%s); queuing locally", tab_name, exc)
            self._enqueue_failed_write("upsert_rows", tab_name, dicts, key_col=key_col)
            return False

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def load_settings(self, use_cache: bool = True) -> Dict[str, str]:
        rows = self._read_tab("Settings", use_cache=use_cache)
        result = dict(default_pension_settings())
        for r in rows:
            k = str(r.get("key", "")).strip()
            if k:
                result[k] = str(r.get("value", ""))
        return result

    def save_settings(self, settings: Dict[str, Any]) -> None:
        raw = self.load_settings(use_cache=False)
        for k, v in settings.items():
            raw[str(k)] = str(v)
        ts = utc_now_iso()
        headers = PENSION_SHEET_SCHEMAS["Settings"]
        rows = [[k, v, ts] for k, v in sorted(raw.items())]
        self._backend.overwrite_table("Settings", headers, rows)
        self.invalidate_cache("Settings")

    # ------------------------------------------------------------------
    # AssetMap (US signal ticker -> KR pension ETF mapping)
    # ------------------------------------------------------------------
    def load_asset_map(self, use_cache: bool = True) -> List[Dict[str, Any]]:
        rows = self._read_tab("AssetMap", use_cache=use_cache)
        return [r for r in rows if str(r.get("slot_key", "")).strip()]

    def save_asset_map(self, rows: List[Dict[str, Any]]) -> None:
        ts = utc_now_iso()
        headers = PENSION_SHEET_SCHEMAS["AssetMap"]
        out_rows = []
        for r in rows:
            slot_key = str(r.get("slot_key", "")).strip()
            if not slot_key:
                continue
            out_rows.append([
                slot_key,
                str(r.get("strategy", "")).strip(),
                str(r.get("role", "")).strip(),
                str(r.get("us_ticker", "")).strip().upper(),
                str(r.get("kr_symbol", "")).strip().zfill(6) if str(r.get("kr_symbol", "")).strip().isdigit() else str(r.get("kr_symbol", "")).strip(),
                str(r.get("kr_name", "")).strip(),
                str(r.get("enabled", "true")).strip().lower(),
                str(r.get("updated_at") or ts),
            ])
        self._backend.overwrite_table("AssetMap", headers, out_rows)
        self.invalidate_cache("AssetMap")

    # ------------------------------------------------------------------
    # Holdings (synced from pension KIS account or manually updated)
    # ------------------------------------------------------------------
    def load_holdings(self, use_cache: bool = True) -> List[Dict[str, Any]]:
        rows = self._read_tab("Holdings", use_cache=use_cache)
        return [r for r in rows if str(r.get("symbol", "")).strip()]

    def replace_holdings(self, holdings: List[Dict[str, Any]]) -> None:
        ts = utc_now_iso()
        headers = PENSION_SHEET_SCHEMAS["Holdings"]
        out_rows = [
            [
                str(h.get("symbol", "")).strip(),
                str(h.get("name", "")).strip(),
                str(int(float(h.get("qty", 0) or 0))),
                str(round(float(h.get("avg_price", 0) or 0), 2)),
                str(round(float(h.get("current_price", 0) or 0), 2)),
                str(h.get("classification", "EXISTING")).strip(),
                str(h.get("updated_at") or ts),
                str(h.get("note", "")).strip(),
            ]
            for h in holdings
            if str(h.get("symbol", "")).strip() and int(float(h.get("qty", 0) or 0)) > 0
        ]
        self._backend.overwrite_table("Holdings", headers, out_rows)
        self.invalidate_cache("Holdings")

    def upsert_holdings(self, holdings: List[Dict[str, Any]]) -> bool:
        ts = utc_now_iso()
        normalized = []
        for h in holdings:
            sym = str(h.get("symbol", "")).strip()
            if not sym:
                continue
            normalized.append({
                "symbol": sym,
                "name": str(h.get("name", "")).strip(),
                "qty": str(int(float(h.get("qty", 0) or 0))),
                "avg_price": str(round(float(h.get("avg_price", 0) or 0), 2)),
                "current_price": str(round(float(h.get("current_price", 0) or 0), 2)),
                "classification": str(h.get("classification", "EXISTING")).strip(),
                "updated_at": str(h.get("updated_at") or ts),
                "note": str(h.get("note", "")).strip(),
            })
        return self._safe_upsert("Holdings", "symbol", normalized)

    # ------------------------------------------------------------------
    # Trades (Append-only with trade_id dedup)
    # ------------------------------------------------------------------
    def load_trades(self, use_cache: bool = True) -> List[Dict[str, Any]]:
        rows = self._read_tab("Trades", use_cache=use_cache)
        seen: Set[str] = set()
        out: List[Dict[str, Any]] = []
        for r in rows:
            tid = str(r.get("trade_id", "")).strip()
            if not tid or tid in seen:
                continue
            seen.add(tid)
            out.append(r)
        return out

    def append_trades(self, trades: List[Dict[str, Any]]) -> bool:
        if not trades:
            return True
        try:
            existing_ids = {
                str(r.get("trade_id", "")).strip()
                for r in self._backend.read_records("Trades")
                if r.get("trade_id")
            }
        except Exception:
            existing_ids = set()

        deduped: List[Dict[str, Any]] = []
        for t in trades:
            tid = str(t.get("trade_id") or f"pt_{uuid.uuid4().hex[:12]}").strip()
            if tid in existing_ids:
                continue
            existing_ids.add(tid)
            qty = int(float(t.get("qty", 0) or 0))
            price = float(t.get("price", 0) or 0)
            amount = float(t.get("amount", qty * price) or 0)
            deduped.append({
                "trade_id": tid,
                "trade_date": str(t.get("trade_date") or utc_now_iso()[:10]),
                "symbol": str(t.get("symbol", "")).strip(),
                "name": str(t.get("name", "")).strip(),
                "side": str(t.get("side", "BUY")).strip().upper(),
                "qty": str(qty),
                "price": str(round(price, 2)),
                "amount": str(round(amount, 2)),
                "fee": str(round(float(t.get("fee", 0) or 0), 2)),
                "order_no": str(t.get("order_no", "")).strip(),
                "strategy_source": str(t.get("strategy_source", "HAA+LAA")).strip(),
                "note": str(t.get("note", "")).strip(),
            })
        if not deduped:
            return True
        return self._safe_append("Trades", deduped)

    # ------------------------------------------------------------------
    # Rebalances & Audit
    # ------------------------------------------------------------------
    def load_rebalances(self, use_cache: bool = True) -> List[Dict[str, Any]]:
        return self._read_tab("Rebalances", use_cache=use_cache)

    def append_rebalance(self, record: Dict[str, Any]) -> bool:
        entry = {
            "rebalance_id": str(record.get("rebalance_id") or f"rb_{uuid.uuid4().hex[:10]}"),
            "rebalance_date": str(record.get("rebalance_date") or utc_now_iso()[:10]),
            "canary_score": str(record.get("canary_score", "")),
            "haa_mode": str(record.get("haa_mode", "")),
            "laa_regime": str(record.get("laa_regime", "")),
            "unrate_value": str(record.get("unrate_value", "")),
            "unrate_ma12": str(record.get("unrate_ma12", "")),
            "haa_weights_json": (
                record["haa_weights_json"]
                if isinstance(record.get("haa_weights_json"), str)
                else json.dumps(record.get("haa_weights_json", {}), ensure_ascii=False)
            ),
            "laa_weights_json": (
                record["laa_weights_json"]
                if isinstance(record.get("laa_weights_json"), str)
                else json.dumps(record.get("laa_weights_json", {}), ensure_ascii=False)
            ),
            "combined_weights_json": (
                record["combined_weights_json"]
                if isinstance(record.get("combined_weights_json"), str)
                else json.dumps(record.get("combined_weights_json", {}), ensure_ascii=False)
            ),
            "total_equity_krw": str(round(float(record.get("total_equity_krw", 0) or 0), 0)),
            "status": str(record.get("status", "RECORDED")),
            "note": str(record.get("note", "")),
        }
        return self._safe_append("Rebalances", [entry])

    def load_audits(self, use_cache: bool = True) -> List[Dict[str, Any]]:
        return self._read_tab("Audit", use_cache=use_cache)

    def append_audit(self, actor: str, action: str, detail: str) -> bool:
        return self._safe_append(
            "Audit",
            [{"ts": utc_now_iso(), "actor": str(actor), "action": str(action), "detail": str(detail)}],
        )
