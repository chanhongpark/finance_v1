"""
Manual onboarding & algorithm mapping for pre-existing holdings (no prior history).

Supports:
1. Direct manual registration of existing holdings (Lot + initial MANUAL_INIT Fill + Audit).
2. Assigning an algorithm (and optional quantity split) to a 'manual' lot created by reconciliation.
3. Initial algo_state builders for stateful algorithms (Fujimoto 1:2:6 stages, US Infinite Buying T-round).
"""
from __future__ import annotations

from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from core.ledger.calculator import apply_fills_to_lot
from core.ledger.models import (
    AuditRecord,
    Fill,
    FillSide,
    Lot,
    LotStatus,
    generate_id,
    normalize_symbol,
    parse_date_str,
    utc_now_iso,
)


def build_fujimoto_initial_state(
    entry_stage: int = 1,
    exit_stage: int = 0,
    base_entry_price: float = 0.0,
) -> Dict[str, Any]:
    """
    Build initial algo_state for Fujimoto 1:2:6 existing holdings.
    entry_stage: 1 (1/9), 2 (1+2/9), 3 (1+2+6 full)
    exit_stage: 0 (none), 1 (1st exit done), 2 (2nd exit done)
    """
    return {
        "entry_stage": max(1, min(3, int(entry_stage))),
        "exit_stage": max(0, min(2, int(exit_stage))),
        "base_entry_price": round(float(base_entry_price), 2),
    }


def build_infinite_buying_initial_state(
    qty: int,
    avg_price: float,
    total_budget_usd: float = 10_000.0,
    division_count: int = 40,
    current_round_override: Optional[float] = None,
    status: str = "RUNNING",
    target_roi: Optional[float] = None,
    realized_pnl: float = 0.0,
) -> Dict[str, Any]:
    """
    Build initial V4.0 algo_state for US Infinite Buying existing holdings.
    Automatically calculates current_round (T) from total invested / one_round_budget
    unless explicitly overridden by the user.
    """
    div = max(1, int(division_count))
    one_round_budget = float(total_budget_usd) / div if total_budget_usd > 0 else 250.0
    invested = float(qty) * float(avg_price)
    calc_round = round(invested / one_round_budget, 2) if one_round_budget > 0 else 0.0
    curr_round = max(0.0, round(float(current_round_override) if current_round_override is not None else calc_round, 6))
    v4_mode = "REVERSE" if (qty > 0 and curr_round > float(div) - 1.0) else "NORMAL"

    state: Dict[str, Any] = {
        "current_round": curr_round,
        "division_count": div,
        "total_budget_usd": round(float(total_budget_usd), 2),
        "status": status.upper(),
        "v4_mode": v4_mode,
        "reverse_first_sell_done": False,
        "realized_pnl": round(float(realized_pnl), 4),
    }
    if target_roi is not None and float(target_roi) > 0:
        state["target_roi"] = float(target_roi)
    return state


def register_existing_holding(
    symbol: str,
    market: str,
    qty: int,
    avg_price: float,
    algo_id: str,
    algo_version: str = "1.0.0",
    buy_date: Optional[str] = None,
    algo_state: Optional[Dict[str, Any]] = None,
    params_snapshot: Optional[Dict[str, Any]] = None,
    note: str = "기존 보유 종목 수동 등록",
    actor: str = "user",
) -> Tuple[Lot, Fill, AuditRecord]:
    """
    Create a new Lot, an initial append-only BUY Fill (order_no='MANUAL_INIT'),
    and an AuditRecord for a pre-existing account holding.
    """
    if qty <= 0:
        raise ValueError("qty must be > 0")
    if avg_price <= 0:
        raise ValueError("avg_price must be > 0")

    effective_buy_date = buy_date or date.today().strftime("%Y-%m-%d")
    lot_id = generate_id("lot")
    fill_id = generate_id("fill")

    lot = Lot(
        lot_id=lot_id,
        symbol=symbol.strip().upper(),
        market=market.strip().upper(),
        algo_id=algo_id.strip(),
        algo_version=algo_version,
        buy_date=effective_buy_date,
        qty=int(qty),
        avg_price=round(float(avg_price), 4),
        status=LotStatus.OPEN,
        params_snapshot=dict(params_snapshot or {}),
        algo_state=dict(algo_state or {}),
        entry_conditions=[
            {
                "name": "manual_onboarding",
                "value": f"{qty}주 @ {avg_price}",
                "threshold": "existing_holding",
                "op": "==",
                "passed": True,
                "desc": note,
            }
        ],
        note=note,
    )

    initial_fill = Fill(
        fill_id=fill_id,
        lot_id=lot_id,
        side=FillSide.BUY,
        date=effective_buy_date,
        qty=int(qty),
        price=round(float(avg_price), 4),
        fee=0.0,
        tax=0.0,
        order_no="MANUAL_INIT",
        note=note,
    )

    audit = AuditRecord(
        ts=utc_now_iso(),
        actor=actor,
        action="MANUAL_REGISTER_HOLDING",
        detail=f"symbol={lot.symbol}, qty={qty}, avg_price={avg_price}, algo_id={algo_id}, lot_id={lot_id}",
    )

    return lot, initial_fill, audit


def assign_algorithm_to_manual_lot(
    manual_lot: Lot,
    target_algo_id: str,
    target_algo_version: str = "1.0.0",
    assign_qty: Optional[int] = None,
    buy_date: Optional[str] = None,
    algo_state: Optional[Dict[str, Any]] = None,
    params_snapshot: Optional[Dict[str, Any]] = None,
    note: str = "기존 미할당 보유분 알고리즘 매핑",
    actor: str = "user",
) -> Tuple[List[Lot], List[Fill], AuditRecord]:
    """
    Assign an algorithm (and optional buy_date/state) to an existing 'manual' lot.

    - If `assign_qty` is None or equals `manual_lot.qty`, the manual lot itself is updated in place.
    - If `0 < assign_qty < manual_lot.qty`, the lot is split:
      * A correcting SELL-side adjustment Fill (-assign_qty transfer) reduces the manual lot,
      * A new Lot + initial BUY Fill is created for `target_algo_id` with `assign_qty`.

    Returns:
        (updated_or_created_lots, new_fills_to_append, audit_record)
    """
    if manual_lot.status != LotStatus.OPEN or manual_lot.qty <= 0:
        raise ValueError("Only OPEN manual lots with qty > 0 can be assigned")

    effective_qty = manual_lot.qty if assign_qty is None else int(assign_qty)
    if effective_qty <= 0 or effective_qty > manual_lot.qty:
        raise ValueError(f"assign_qty ({effective_qty}) must be between 1 and {manual_lot.qty}")

    effective_buy_date = buy_date or manual_lot.buy_date or date.today().strftime("%Y-%m-%d")

    # Case 1: Full assignment (re-tag the existing manual lot)
    if effective_qty == manual_lot.qty:
        updated = Lot(
            lot_id=manual_lot.lot_id,
            symbol=manual_lot.symbol,
            market=manual_lot.market,
            algo_id=target_algo_id,
            algo_version=target_algo_version,
            buy_date=effective_buy_date,
            qty=manual_lot.qty,
            avg_price=manual_lot.avg_price,
            status=LotStatus.OPEN,
            params_snapshot=dict(params_snapshot or manual_lot.params_snapshot),
            algo_state=dict(algo_state or manual_lot.algo_state),
            entry_conditions=list(manual_lot.entry_conditions),
            note=note,
        )
        audit = AuditRecord(
            ts=utc_now_iso(),
            actor=actor,
            action="ASSIGN_MANUAL_LOT",
            detail=f"lot_id={manual_lot.lot_id}, symbol={manual_lot.symbol}, algo_id={target_algo_id}, qty={effective_qty}",
        )
        return [updated], [], audit

    # Case 2: Partial split (keep remainder in manual_lot, create new Lot for target_algo_id)
    remainder_qty = manual_lot.qty - effective_qty
    reduced_manual_lot = Lot(
        lot_id=manual_lot.lot_id,
        symbol=manual_lot.symbol,
        market=manual_lot.market,
        algo_id=manual_lot.algo_id,
        algo_version=manual_lot.algo_version,
        buy_date=manual_lot.buy_date,
        qty=remainder_qty,
        avg_price=manual_lot.avg_price,
        status=LotStatus.OPEN,
        params_snapshot=dict(manual_lot.params_snapshot),
        algo_state=dict(manual_lot.algo_state),
        entry_conditions=list(manual_lot.entry_conditions),
        note=f"{manual_lot.note} (분할 이관: -{effective_qty}주 -> {target_algo_id})".strip(),
    )

    new_lot, new_buy_fill, _ = register_existing_holding(
        symbol=manual_lot.symbol,
        market=manual_lot.market,
        qty=effective_qty,
        avg_price=manual_lot.avg_price,
        algo_id=target_algo_id,
        algo_version=target_algo_version,
        buy_date=effective_buy_date,
        algo_state=algo_state,
        params_snapshot=params_snapshot,
        note=f"{note} (from {manual_lot.lot_id})",
        actor=actor,
    )

    # Append-only transfer-out fill on manual lot (dated on/after manual_lot.buy_date so ledger order is preserved)
    transfer_date = max(date.today().strftime("%Y-%m-%d"), manual_lot.buy_date or "")
    transfer_out_fill = Fill(
        fill_id=generate_id("fill"),
        lot_id=manual_lot.lot_id,
        side=FillSide.SELL,
        date=transfer_date,
        qty=effective_qty,
        price=manual_lot.avg_price,
        fee=0.0,
        tax=0.0,
        order_no=f"SPLIT_TO_{new_lot.lot_id}",
        note=f"Split {effective_qty} shares to {target_algo_id} ({new_lot.lot_id})",
    )

    audit = AuditRecord(
        ts=utc_now_iso(),
        actor=actor,
        action="SPLIT_MANUAL_LOT",
        detail=(
            f"source_lot={manual_lot.lot_id} (rem={remainder_qty}), "
            f"new_lot={new_lot.lot_id} (algo={target_algo_id}, qty={effective_qty})"
        ),
    )

    return [reduced_manual_lot, new_lot], [transfer_out_fill, new_buy_fill], audit


def merge_manual_lot_into_existing(
    manual_lot: Lot,
    target_lot: Lot,
    existing_fills: Sequence[Fill],
    merge_qty: Optional[int] = None,
    merge_price: Optional[float] = None,
    buy_date: Optional[str] = None,
    algo_state_override: Optional[Dict[str, Any]] = None,
    algo_state_builder: Optional[Callable[[int, float, Dict[str, Any]], Dict[str, Any]]] = None,
    preserve_status: bool = True,
    note: str = "미할당 보유분 기존 Lot 병합",
    actor: str = "user",
) -> Tuple[List[Lot], List[Fill], AuditRecord]:
    """
    Merge all or part of an OPEN `manual_lot` into an existing OPEN `target_lot` of the same
    (market, symbol) using append-only Fills:
    - If `target_lot` has no prior Fills in `existing_fills`, backfills an initial BUY Fill
      (`MANUAL_INIT_BACKFILL`) so subsequent fill-based recalculations never lose existing shares.
    - Rejects `buy_date` earlier than `target_lot`'s last fill date to avoid retroactively
      altering previously realized PnL.
    - Appends a zero-PnL transfer-out SELL Fill on `manual_lot` (closing it if fully merged)
      and a BUY Fill on `target_lot`, recalculating `target_lot` via `apply_fills_to_lot`.
    - Shallow-merges `algo_state` onto existing `target_lot.algo_state` and preserves `status`
      (e.g. PAUSED / STOPPED) unless `preserve_status=False`.
    """
    if manual_lot.status != LotStatus.OPEN or manual_lot.qty <= 0:
        raise ValueError("Only OPEN manual lots with qty > 0 can be merged")
    if target_lot.status != LotStatus.OPEN or target_lot.qty <= 0:
        raise ValueError("Only OPEN target lots with qty > 0 can receive a merge")
    if manual_lot.lot_id == target_lot.lot_id:
        raise ValueError("Cannot merge a lot into itself")

    m_mkt = manual_lot.market.strip().upper()
    t_mkt = target_lot.market.strip().upper()
    m_sym = normalize_symbol(manual_lot.symbol, m_mkt)
    t_sym = normalize_symbol(target_lot.symbol, t_mkt)
    if (m_mkt, m_sym) != (t_mkt, t_sym):
        raise ValueError(f"Symbol/market mismatch: ({m_mkt}, {m_sym}) != ({t_mkt}, {t_sym})")

    effective_qty = manual_lot.qty if merge_qty is None else int(merge_qty)
    if effective_qty <= 0 or effective_qty > manual_lot.qty:
        raise ValueError(f"merge_qty ({effective_qty}) must be between 1 and {manual_lot.qty}")

    unit_price = float(manual_lot.avg_price if merge_price is None else merge_price)
    if unit_price <= 0:
        raise ValueError("merge_price must be > 0")

    today_str = date.today().strftime("%Y-%m-%d")
    effective_buy_date = buy_date or manual_lot.buy_date or today_str
    effective_buy_dt = parse_date_str(effective_buy_date)

    # Guard against future dates and backdating a merge before target_lot's latest fill
    # (same-day MERGE_FROM_* BUY sorts after same-day SELL in calculator, so same-day merge is safe)
    target_prior_fills = [f for f in existing_fills if f.lot_id == target_lot.lot_id]
    prior_dates = [d for d in (parse_date_str(f.date) for f in target_prior_fills) if d is not None]
    if not prior_dates:
        buy_dt_parsed = parse_date_str(target_lot.buy_date)
        if buy_dt_parsed is not None:
            prior_dates.append(buy_dt_parsed)
    if effective_buy_dt is not None:
        if effective_buy_dt > date.today():
            raise ValueError(
                f"추가 매수일({effective_buy_date})은 오늘({today_str}) 이후의 미래 날짜일 수 없습니다."
            )
        if prior_dates:
            latest_prior_dt = max(prior_dates)
            if effective_buy_dt < latest_prior_dt:
                raise ValueError(
                    f"추가 매수일({effective_buy_date})은 대상 보유 건의 마지막 체결일({latest_prior_dt.strftime('%Y-%m-%d')}) 이후여야 합니다."
                )

    new_fills: List[Fill] = []
    # Backfill initial BUY Fill if target_lot has no Fills yet so apply_fills_to_lot never loses original qty
    if not target_prior_fills:
        backfill_date = target_lot.buy_date or effective_buy_date
        new_fills.append(
            Fill(
                fill_id=generate_id("fill"),
                lot_id=target_lot.lot_id,
                side=FillSide.BUY,
                date=backfill_date,
                qty=int(target_lot.qty),
                price=float(target_lot.avg_price),
                fee=0.0,
                tax=0.0,
                order_no="MANUAL_INIT_BACKFILL",
                note="병합 전 기존 보유분 최초 체결 보정",
            )
        )

    transfer_out_date = max(today_str, manual_lot.buy_date or "")
    transfer_out_fill = Fill(
        fill_id=generate_id("fill"),
        lot_id=manual_lot.lot_id,
        side=FillSide.SELL,
        date=transfer_out_date,
        qty=effective_qty,
        price=float(manual_lot.avg_price),
        fee=0.0,
        tax=0.0,
        order_no=f"MERGE_TO_{target_lot.lot_id}",
        note=f"Merge {effective_qty} shares into {target_lot.algo_id} ({target_lot.lot_id})",
    )
    transfer_in_fill = Fill(
        fill_id=generate_id("fill"),
        lot_id=target_lot.lot_id,
        side=FillSide.BUY,
        date=effective_buy_date,
        qty=effective_qty,
        price=unit_price,
        fee=0.0,
        tax=0.0,
        order_no=f"MERGE_FROM_{manual_lot.lot_id}",
        note=f"{note} (from {manual_lot.lot_id})",
    )
    new_fills.extend([transfer_out_fill, transfer_in_fill])

    def _replace_merge_tag(orig: str, tag: str) -> str:
        base = (orig or "").split(" [병합:")[0].strip()
        return f"{base} [병합: {tag}]".strip() if base else f"[병합: {tag}]"

    remainder_qty = manual_lot.qty - effective_qty
    updated_manual = Lot(
        lot_id=manual_lot.lot_id,
        symbol=manual_lot.symbol,
        market=manual_lot.market,
        algo_id=manual_lot.algo_id,
        algo_version=manual_lot.algo_version,
        buy_date=manual_lot.buy_date,
        qty=remainder_qty,
        avg_price=manual_lot.avg_price,
        status=LotStatus.CLOSED if remainder_qty == 0 else LotStatus.OPEN,
        params_snapshot=dict(manual_lot.params_snapshot),
        algo_state=dict(manual_lot.algo_state),
        entry_conditions=list(manual_lot.entry_conditions),
        note=_replace_merge_tag(manual_lot.note, f"-{effective_qty}주 -> {target_lot.lot_id}"),
    )

    # Always recalculate target_lot from append-only Fills (single source of truth)
    synced_target = apply_fills_to_lot(target_lot, list(existing_fills) + new_fills)

    # Merge algo_state without clobbering existing per-lot keys or PAUSED/STOPPED status
    base_state = dict(target_lot.algo_state or {})
    if algo_state_builder is not None:
        override_state = dict(algo_state_builder(synced_target.qty, synced_target.avg_price, base_state) or {})
    elif algo_state_override is not None:
        override_state = dict(algo_state_override)
    else:
        override_state = {}

    if override_state:
        merged_state = {**base_state, **override_state}
        if preserve_status and "status" in base_state:
            merged_state["status"] = base_state["status"]
        synced_target.algo_state = merged_state
    else:
        synced_target.algo_state = base_state

    if note:
        synced_target.note = _replace_merge_tag(target_lot.note, f"{note} (+{effective_qty}주 @ {unit_price:,.2f})")

    cost_delta = (unit_price - float(manual_lot.avg_price)) * effective_qty
    audit = AuditRecord(
        ts=utc_now_iso(),
        actor=actor,
        action="MERGE_MANUAL_LOT",
        detail=(
            f"source_lot={manual_lot.lot_id} (rem={remainder_qty}), "
            f"target_lot={target_lot.lot_id} (algo={target_lot.algo_id}, merged_qty={effective_qty}@{unit_price}, "
            f"new_qty={synced_target.qty}, new_avg={synced_target.avg_price:.4f}, cost_delta={cost_delta:+.4f})"
        ),
    )
    return [updated_manual, synced_target], new_fills, audit
