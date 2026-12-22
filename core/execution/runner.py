"""
Runners for:
1. Two-stage KR screening (FDR batch first -> KIS live quote only for final candidates & open lots)
2. US Infinite Buying automated runner (GitHub Actions - R11, R15)
3. Daily KIS <-> Sheet reconciliation (R2.3)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

from core.algorithms import Market, Signal, USInfiniteBuyingAlgorithm, default_registry
from core.context import UserContext
from core.data.market_data_provider import HybridMarketDataProvider
from core.execution.order_service import ExecutionOutcome, OrderService
from core.ledger.models import AuditRecord, LotStatus, PendingOrderStatus, utc_now_iso
from core.ledger.reconciler import ReconciliationReport, reconcile_holdings
from core.market_calendar import is_market_regular_session_open, market_now
from core.notifier.telegram import TelegramNotifier
from core.risk.risk_manager import RiskManager
from core.sheets.user_sheet_manager import UserSheetManager

logger = logging.getLogger(__name__)

# Cap intraday pre-candidates promoted from Stage 1 to Stage 2 so KIS live-quote calls stay bounded (429 guard).
_MAX_STAGE2_PRE_CANDIDATES = 20


def _was_live_stitched(base_df: Any, stitched_df: Any) -> bool:
    """Return True only when `stitch_live_quote_if_applicable` actually appended or updated a live candle."""
    if stitched_df is None or getattr(stitched_df, "empty", True) or stitched_df is base_df:
        return False
    if base_df is None or getattr(base_df, "empty", True):
        return True
    if len(stitched_df) != len(base_df):
        return True
    if "date" in stitched_df.columns and "date" in base_df.columns:
        if str(stitched_df["date"].iloc[-1])[:10] != str(base_df["date"].iloc[-1])[:10]:
            return True
    for col in ("open", "high", "low", "close", "volume"):
        if col in stitched_df.columns and col in base_df.columns:
            if float(stitched_df[col].iloc[-1]) != float(base_df[col].iloc[-1]):
                return True
    return False


def _run_market_screening(
    market: Market,
    ctx: UserContext,
    sheet_manager: UserSheetManager,
    data_provider: HybridMarketDataProvider,
    universe_symbols: Sequence[str],
    include_live_quotes_for_candidates: bool = True,
    exclude_algo_ids: Sequence[str] = (),
    selected_algo_ids: Optional[Sequence[str]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Two-stage market screening (R13, R14, R15 + API minimization):
    - Stage 1: Fetch OHLCV for entire universe via FinanceDataReader + local cache (0 KIS API calls).
      Evaluate selected (or enabled) algorithms for `market` independently (duplicate recommendations allowed).
    - Stage 2: Only for candidate symbols & OPEN lots in `market`, fetch KIS live quote and
      re-evaluate for final buy/sell signals.

    Algorithm selection precedence:
    - When `selected_algo_ids` is provided (not None), it explicitly overrides the personal Sheet's
      `Algorithms.enabled` flags for buy evaluation. Passing an empty sequence (or IDs that match no
      eligible algorithm for `market`) raises `ValueError` instead of silently returning empty buy results.
    - When `selected_algo_ids` is None, algorithms are filtered by `Algorithms.enabled` (default True).
    - Exit evaluation for existing OPEN lots always runs regardless of buy algorithm selection.
    """
    def _emit(ratio: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0.0, min(1.0, float(ratio))), message)

    mkt_str = market.value
    excluded = set(exclude_algo_ids)
    norm_universe = [
        s.strip().upper() if market == Market.US else s.strip()
        for s in universe_symbols
        if s and s.strip()
    ]
    norm_universe = list(dict.fromkeys(norm_universe))

    algo_configs = sheet_manager.load_algorithm_configs()
    if selected_algo_ids is not None:
        selected_set = {str(aid).strip() for aid in selected_algo_ids if str(aid).strip()}
        algos = [
            algo for algo in default_registry.list_all(market=market)
            if algo.id not in excluded and algo.id in selected_set
        ]
        if not algos:
            raise ValueError(
                f"selected_algo_ids must include at least one eligible algorithm for market '{mkt_str}'"
            )
    else:
        algos = [
            algo for algo in default_registry.list_all(market=market)
            if algo.id not in excluded and algo_configs.get(algo.id, {}).get("enabled", True)
        ]

    open_lots = [
        l for l in sheet_manager.load_lots()
        if l.status == LotStatus.OPEN
        and l.qty > 0
        and l.market.upper() == mkt_str
        and l.algo_id not in excluded
    ]
    lot_symbols = [
        l.symbol.strip().upper() if market == Market.US else l.symbol.strip()
        for l in open_lots
    ]
    all_symbols = list(dict.fromkeys(norm_universe + lot_symbols))

    # Stage 1: Batch historical OHLCV (0 KIS API calls)
    total_ohlcv = len(all_symbols)
    _emit(0.0, f"1/3 단계 · 주가 데이터 로드 중 (0/{total_ohlcv}종목)")
    ohlcv_map = data_provider.get_batch_daily_ohlcv(
        all_symbols,
        market=mkt_str,
        progress_callback=(
            (lambda done, total: _emit(0.55 * (done / max(1, total)), f"1/3 단계 · 주가 데이터 로드 중 ({done}/{total}종목)"))
            if progress_callback is not None
            else None
        ),
    )

    stage1_candidate_symbols: List[str] = []
    stage1_buy_signals: List[Signal] = []

    # 3증 fundamentals (KR only): fetched lazily per symbol only when a technical entry condition passes
    fund_provider = getattr(data_provider, "fundamental_provider", None) if market == Market.KR else None
    fund_status = str(getattr(data_provider, "fundamental_status", "") or "재무 데이터 소스 미연결")
    fund_memo: Dict[str, Any] = {}
    fund_reason_memo: Dict[str, str] = {}

    def _fundamentals_fn(sym: str):
        def _fetch():
            if fund_provider is None:
                fund_reason_memo[sym] = fund_status
                return None
            if sym not in fund_memo:
                try:
                    snap = fund_provider.get_snapshot(sym)
                    fund_memo[sym] = snap
                    if snap is None and hasattr(fund_provider, "get_last_error"):
                        fund_reason_memo[sym] = str(fund_provider.get_last_error(sym) or "")
                except Exception as exc:
                    logger.warning("Fundamentals lookup failed for %s: %s", sym, exc)
                    fund_memo[sym] = None
                    fund_reason_memo[sym] = f"{type(exc).__name__}"
            return fund_memo[sym]
        return _fetch

    def _fundamentals_reason_fn(sym: str):
        return lambda: fund_reason_memo.get(sym, "")

    def _entry_extra(sym: str, algo_id: str) -> Dict[str, Any]:
        return {
            "existing_lot": _find_open_lot(sym, algo_id),
            "fundamentals_fn": _fundamentals_fn(sym),
            "fundamentals_reason_fn": _fundamentals_reason_fn(sym),
        }

    def _find_open_lot(sym: str, algo_id: str):
        return next(
            (
                l for l in open_lots
                if (l.symbol.strip().upper() if market == Market.US else l.symbol.strip()) == sym
                and l.algo_id == algo_id
            ),
            None,
        )

    # Per (symbol, algo_id) evaluation trace for the screening report (shown even with no signal)
    diag_map: Dict[tuple, Dict[str, Any]] = {}
    live_stitched: set = set()
    allow_live_stage2 = bool(include_live_quotes_for_candidates and data_provider.kis_client is not None)
    allow_stage2_pre_candidates = allow_live_stage2 and is_market_regular_session_open(mkt_str)

    def _evaluate(sym: str, df: Any, algo: Any, phase: str) -> tuple[Optional[Signal], bool, float]:
        params = algo_configs.get(algo.id, {}).get("params", {})
        sink: Dict[str, Any] = {"conditions": [], "notes": []}
        extra = _entry_extra(sym, algo.id)
        extra["diagnostics"] = sink
        if phase == "daily" and allow_stage2_pre_candidates:
            extra["allow_stage2_candidate"] = True
        try:
            sig = algo.evaluate_entry(sym, df, params=params, extra=extra)
            error = ""
        except Exception as exc:  # one bad symbol must not abort the whole screening
            logger.exception("evaluate_entry failed for %s / %s", sym, algo.id)
            sig, error = None, f"{type(exc).__name__}: {exc}"
        lot = extra.get("existing_lot")
        diag_entry: Dict[str, Any] = {
            "algo_id": algo.id,
            "algo_name": algo.name,
            "verdict": "ERROR" if error else ("SIGNAL" if sig is not None else "NO_SIGNAL"),
            "phase": phase,
            "conditions": [c.to_dict() for c in sink.get("conditions", [])],
            "notes": list(sink.get("notes", [])) + ([f"평가 오류: {error}"] if error else []),
            "holding": (
                {"lot_id": lot.lot_id, "qty": int(lot.qty), "algo_state": dict(lot.algo_state)} if lot is not None else None
            ),
            "signal": (
                {"price": sig.price, "qty": sig.qty, "score": sig.score, "reason": sig.reason_text} if sig is not None else None
            ),
        }
        if isinstance(sink.get("cup_pattern"), dict):
            diag_entry["cup_pattern"] = dict(sink["cup_pattern"])
        if isinstance(sink.get("smc_pattern"), dict):
            diag_entry["smc_pattern"] = dict(sink["smc_pattern"])
        diag_map[(sym, algo.id)] = diag_entry
        return sig, bool(extra.get("stage2_candidate", False)), float(extra.get("stage2_pivot_gap", 1.0))

    total_universe = len(norm_universe)
    stage2_pre_candidates: Dict[str, float] = {}
    _emit(0.55, f"2/3 단계 · 알고리즘 1차 평가 중 (0/{total_universe}종목)")
    for idx, sym in enumerate(norm_universe, 1):
        df = ohlcv_map.get(sym)
        if df is not None and not df.empty:
            for algo in algos:
                sig, promote_stage2, pivot_gap = _evaluate(sym, df, algo, "daily")
                if sig is not None:
                    stage1_buy_signals.append(sig)
                    stage2_pre_candidates.pop(sym, None)
                    if sym not in stage1_candidate_symbols:
                        stage1_candidate_symbols.append(sym)
                elif promote_stage2 and sym not in stage1_candidate_symbols:
                    prev_gap = stage2_pre_candidates.get(sym)
                    if prev_gap is None or pivot_gap < prev_gap:
                        stage2_pre_candidates[sym] = pivot_gap
        _emit(
            0.55 + 0.30 * (idx / max(1, total_universe)),
            f"2/3 단계 · 알고리즘 1차 평가 중 ({idx}/{total_universe}종목 · 후보 {len(stage1_candidate_symbols) + min(len(stage2_pre_candidates), _MAX_STAGE2_PRE_CANDIDATES)}종목)",
        )

    if stage2_pre_candidates:
        ordered_pre = sorted(
            (s for s in stage2_pre_candidates if s not in stage1_candidate_symbols),
            key=lambda s: stage2_pre_candidates[s],
        )
        promoted_pre = ordered_pre[:_MAX_STAGE2_PRE_CANDIDATES]
        dropped_pre = ordered_pre[_MAX_STAGE2_PRE_CANDIDATES:]
        stage1_candidate_symbols.extend(promoted_pre)
        for dropped_sym in dropped_pre:
            for algo in algos:
                d = diag_map.get((dropped_sym, algo.id))
                if d is not None and any("Stage 2 실시간 시세 점검 대상 승격" in n for n in d.get("notes", [])):
                    d["notes"].append(
                        f"Stage 2 승격 상한({_MAX_STAGE2_PRE_CANDIDATES}종목) 초과로 실시간 시세 점검 제외"
                    )

    # Stage 2: Refresh live quotes via KIS ONLY for final candidates & open lots
    buy_signals: List[Signal] = []
    sell_signals: List[Signal] = []
    risk_mgr = RiskManager(ctx, sheet_manager.load_user_settings())

    if include_live_quotes_for_candidates and data_provider.kis_client is not None:
        live_targets = list(dict.fromkeys(stage1_candidate_symbols + lot_symbols))
        total_live = len(live_targets)
        if total_live > 0:
            _emit(0.85, f"3/3 단계 · KIS 실시간 시세 반영 중 (0/{total_live}종목)")

        targets_with_df = [sym for sym in live_targets if ohlcv_map.get(sym) is not None]
        if len(targets_with_df) > 1:
            # Count skipped targets (missing OHLCV) upfront so progress reaches total_live/total_live
            done_cnt = total_live - len(targets_with_df)
            max_workers = min(6, len(targets_with_df))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_to_sym = {
                    pool.submit(data_provider.get_live_quote, sym, mkt_str): sym
                    for sym in targets_with_df
                }
                for fut in as_completed(future_to_sym):
                    sym = future_to_sym[fut]
                    done_cnt += 1
                    try:
                        quote = fut.result()
                    except Exception as exc:
                        logger.warning("Parallel live quote failed for %s: %s", sym, exc)
                        quote = None
                    if quote:
                        base_df = ohlcv_map.get(sym)
                        if base_df is not None:
                            try:
                                stitched_df = data_provider.stitch_live_quote_if_applicable(base_df, quote, market=mkt_str)
                            except Exception as exc:
                                logger.warning("Live quote stitching failed for %s: %s", sym, exc)
                                stitched_df = base_df
                            ohlcv_map[sym] = stitched_df
                            if _was_live_stitched(base_df, stitched_df):
                                live_stitched.add(sym)
                    _emit(
                        0.85 + 0.12 * (done_cnt / max(1, total_live)),
                        f"3/3 단계 · KIS 실시간 시세 반영 중 ({done_cnt}/{total_live}종목)",
                    )
        else:
            for idx, sym in enumerate(live_targets, 1):
                base_df = ohlcv_map.get(sym)
                if base_df is not None:
                    try:
                        quote = data_provider.get_live_quote(sym, market=mkt_str)
                    except Exception as exc:
                        logger.warning("Live quote failed for %s: %s", sym, exc)
                        quote = None
                    if quote:
                        try:
                            stitched_df = data_provider.stitch_live_quote_if_applicable(base_df, quote, market=mkt_str)
                        except Exception as exc:
                            logger.warning("Live quote stitching failed for %s: %s", sym, exc)
                            stitched_df = base_df
                        ohlcv_map[sym] = stitched_df
                        if _was_live_stitched(base_df, stitched_df):
                            live_stitched.add(sym)
                _emit(
                    0.85 + 0.12 * (idx / max(1, total_live)),
                    f"3/3 단계 · KIS 실시간 시세 반영 중 ({idx}/{total_live}종목)",
                )

        # Re-evaluate buy candidates with stitched live candle
        _emit(0.98, f"3/3 단계 · 후보 {len(stage1_candidate_symbols)}종목 최종 평가 및 보유 청산 점검 중...")
        for sym in stage1_candidate_symbols:
            df = ohlcv_map.get(sym)
            if df is None or df.empty:
                continue
            for algo in algos:
                sig, _, _ = _evaluate(sym, df, algo, "live" if sym in live_stitched else "daily")
                if sig is not None:
                    buy_signals.append(sig)
    else:
        _emit(0.95, "3/3 단계 · 보유 종목 청산 점검 및 결과 집계 중...")
        buy_signals = stage1_buy_signals

    # Evaluate exits for all OPEN lots using latest registered version of lot.algo_id (R14)
    for lot in open_lots:
        sym_key = lot.symbol.strip().upper() if market == Market.US else lot.symbol.strip()
        df = ohlcv_map.get(sym_key)
        if df is None or df.empty:
            continue
        curr_price = float(df["close"].iloc[-1])

        # Global hard stop-loss override takes precedence (R5.2)
        override_sig = risk_mgr.check_global_stop_loss_override(lot, curr_price)
        if override_sig is not None:
            sell_signals.append(override_sig)
            continue

        algo = default_registry.get(lot.algo_id)
        if algo is None:
            continue
        params = algo_configs.get(algo.id, {}).get("params", {})
        exit_sig = algo.evaluate_exit(lot, df, params=params)
        if exit_sig is not None:
            sell_signals.append(exit_sig)

    # Drop staged split signals (Fujimoto) whose (symbol, algo, side) already has an unfilled order,
    # since the lot's stage is only advanced once that order fills.
    pending_keys = {
        (
            po.symbol.strip().upper() if market == Market.US else po.symbol.strip(),
            po.algo_id,
            po.side.upper(),
        )
        for po in sheet_manager.load_pending_orders()
        if po.status in {PendingOrderStatus.SUBMITTED, PendingOrderStatus.PARTIAL}
        and po.market.upper() == mkt_str
    }

    def _not_pending(sig: Signal) -> bool:
        if "next_entry_stage" not in sig.metadata and "next_exit_stage" not in sig.metadata:
            return True
        sym = sig.symbol.strip().upper() if market == Market.US else sig.symbol.strip()
        return (sym, sig.algo_id, sig.action.value) not in pending_keys

    if pending_keys:
        for s in buy_signals:
            if not _not_pending(s) and (s.symbol, s.algo_id) in diag_map:
                d = diag_map[(s.symbol, s.algo_id)]
                d["verdict"] = "PENDING"
                d["notes"].append("같은 종목·알고리즘의 미체결 매수 주문이 있어 추천에서 제외")
        buy_signals = [s for s in buy_signals if _not_pending(s)]
        sell_signals = [s for s in sell_signals if _not_pending(s)]

    result: Dict[str, Any] = {
        "buy": buy_signals,
        "sell": sell_signals,
        "selected_algo_ids": [a.id for a in algos],
    }
    result["diagnostics"] = _build_screening_report(norm_universe, ohlcv_map, algos, diag_map, live_stitched)
    def _requires_three_up(algo: Any) -> bool:
        val = algo.merge_params(algo_configs.get(algo.id, {}).get("params", {})).get("require_three_up", False)
        return str(val).strip().lower() in {"true", "1", "yes", "on"}

    if not algos:
        result.setdefault("notes", []).append(
            "활성화된 매수 알고리즘이 없어 매수 추천을 건너뛰었습니다. 추천 페이지 또는 설정 페이지에서 알고리즘을 1개 이상 활성화하세요."
        )
    elif market == Market.KR and fund_provider is None and any(_requires_three_up(a) for a in algos):
        status = str(getattr(data_provider, "fundamental_status", "") or "재무 데이터 소스 미연결")
        fund_note = (
            f"3증(증수·증익·증배) 데이터를 사용할 수 없어 후지모토 1:2:6 매수 신호를 보류했습니다 ({status}). "
            "네트워크 상태를 확인한 뒤 브라우저를 새로고침하세요."
        )
        result.setdefault("notes", []).append(fund_note)
        # Tag the fundamentals note so the UI can treat only this one as stale once the source is connected
        result["fundamental_unavailable_note"] = fund_note
    _emit(1.0, "스크리닝 완료")
    return result


def _build_screening_report(
    universe: Sequence[str],
    ohlcv_map: Dict[str, Any],
    algos: Sequence[Any],
    diag_map: Dict[tuple, Dict[str, Any]],
    live_stitched: set,
) -> List[Dict[str, Any]]:
    """Plain-dict per-symbol report (session_state friendly): data snapshot + every algorithm's verdict."""
    report: List[Dict[str, Any]] = []
    for sym in universe:
        df = ohlcv_map.get(sym)
        has_data = df is not None and not df.empty
        last_close = float(df["close"].iloc[-1]) if has_data else None
        last_date = str(df["date"].iloc[-1])[:10] if (has_data and "date" in df.columns) else ""
        algo_rows: List[Dict[str, Any]] = []
        for algo in algos:
            row = diag_map.get((sym, algo.id))
            if row is None:
                row = {
                    "algo_id": algo.id,
                    "algo_name": algo.name,
                    "verdict": "NO_DATA",
                    "phase": "",
                    "conditions": [],
                    "notes": ["일봉 데이터를 불러오지 못했습니다 (종목코드 확인 또는 데이터 소스 오류)"],
                    "holding": None,
                    "signal": None,
                }
            algo_rows.append(row)
        report.append(
            {
                "symbol": sym,
                "bars": int(len(df)) if has_data else 0,
                "last_date": last_date,
                "last_close": last_close,
                "live": sym in live_stitched,
                "algos": algo_rows,
            }
        )
    return report


def run_kr_screening(
    ctx: UserContext,
    sheet_manager: UserSheetManager,
    data_provider: HybridMarketDataProvider,
    universe_symbols: Sequence[str],
    include_live_quotes_for_candidates: bool = True,
    selected_algo_ids: Optional[Sequence[str]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Two-stage KR screening (월간추세 · 컵앤핸들 · 후지모토 1:2:6)."""
    return _run_market_screening(
        market=Market.KR,
        ctx=ctx,
        sheet_manager=sheet_manager,
        data_provider=data_provider,
        universe_symbols=universe_symbols,
        include_live_quotes_for_candidates=include_live_quotes_for_candidates,
        selected_algo_ids=selected_algo_ids,
        progress_callback=progress_callback,
    )


def run_us_screening(
    ctx: UserContext,
    sheet_manager: UserSheetManager,
    data_provider: HybridMarketDataProvider,
    universe_symbols: Sequence[str],
    include_live_quotes_for_candidates: bool = True,
    selected_algo_ids: Optional[Sequence[str]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Two-stage US screening (월간추세 · 컵앤핸들 · 후지모토 1:2:6, excluding infinite buying)."""
    return _run_market_screening(
        market=Market.US,
        ctx=ctx,
        sheet_manager=sheet_manager,
        data_provider=data_provider,
        universe_symbols=universe_symbols,
        include_live_quotes_for_candidates=include_live_quotes_for_candidates,
        exclude_algo_ids=("us_infinite_buying",),
        selected_algo_ids=selected_algo_ids,
        progress_callback=progress_callback,
    )


def run_us_infinite_buying(
    ctx: UserContext,
    sheet_manager: UserSheetManager,
    kis_client: Any,
    data_provider: HybridMarketDataProvider,
    symbols: Sequence[str],
    notifier: Optional[TelegramNotifier] = None,
) -> List[ExecutionOutcome]:
    """
    US Infinite Buying automated runner for GitHub Actions (R11, R15).
    Zero Git state commits — reads/writes exclusively to personal Google Sheet.
    """
    algo = default_registry.require("us_infinite_buying")
    assert isinstance(algo, USInfiniteBuyingAlgorithm)

    algo_configs = sheet_manager.load_algorithm_configs()
    cfg = algo_configs.get(algo.id, {"enabled": True, "params": {}})
    if not cfg.get("enabled", True):
        logger.info("US Infinite Buying is disabled in personal Sheet for '%s'", ctx.user_id)
        return []

    params = cfg.get("params", {})
    merged_params = algo.merge_params(params)
    open_us_lots = [
        l for l in sheet_manager.load_lots()
        if l.status == LotStatus.OPEN and l.qty > 0 and l.market == "US" and l.algo_id == algo.id
    ]
    lot_by_sym = {l.symbol.upper(): l for l in open_us_lots}
    order_svc = OrderService(ctx, sheet_manager, kis_client, notifier=notifier)
    outcomes: List[ExecutionOutcome] = []
    us_session_date = market_now("US").strftime("%Y-%m-%d")

    for raw_sym in symbols:
        sym = raw_sym.strip().upper()
        if not sym:
            continue
        try:
            df = data_provider.get_daily_ohlcv(sym, market="US", lookback_days=90, include_live_quote=True)
            lot = lot_by_sym.get(sym)
            if lot is not None and not df.empty:
                curr_price = algo._latest_price(df)
                eff_p = algo.resolve_symbol_params(sym, state=lot.algo_state, params=params)
                division = int(eff_p["division_count"])
                target_roi = float(eff_p["target_roi"])
                new_state, mode_note = algo.evaluate_v4_mode_transition(
                    lot.algo_state,
                    total_qty=lot.qty,
                    avg_price=lot.avg_price,
                    current_price=curr_price,
                    division=division,
                    target_roi=target_roi,
                )
                if new_state != lot.algo_state:
                    lot.algo_state = new_state
                    sheet_manager.upsert_lots([lot])
                    if mode_note:
                        logger.info("[%s] V4.0 모드 전환: %s", sym, mode_note)
                        sheet_manager.append_audit(
                            AuditRecord(utc_now_iso(), ctx.user_id, "V4_MODE_TRANSITION", f"{sym}: {mode_note}")
                        )
            signals = algo.generate_daily_signals(
                sym, df, lot=lot, params=params, extra={"session_date": us_session_date}
            )
            for sig in signals:
                outcome = order_svc.execute_signal(sig, user_confirmed=False)
                outcomes.append(outcome)
        except Exception as exc:
            logger.exception("US Infinite Buying error for %s: %s", sym, exc)
            if notifier:
                notifier.notify_error(f"미국 무한매수({sym})", str(exc))

    return outcomes


def run_daily_reconciliation(
    ctx: UserContext,
    sheet_manager: UserSheetManager,
    kis_client: Any,
    markets: Sequence[str] = ("KR", "US"),
    notifier: Optional[TelegramNotifier] = None,
) -> ReconciliationReport:
    """
    Flush queued writes, settle any pending/partial broker orders first,
    then compare KIS actual holdings against Sheet OPEN lots across requested markets (R2.3).
    """
    # 1. Flush any local pending writes first; abort reconciliation if queue still remains
    sheet_manager.flush_pending_writes()
    if sheet_manager.has_pending_writes():
        reason = "미반영 로컬 대기열(pending_writes)이 남아 있어 이중 계산 방지를 위해 잔고 대사를 건너뛰었습니다."
        logger.warning("%s (user=%s)", reason, ctx.user_id)
        if notifier is not None:
            notifier.send_text(f"⚠️ [잔고 대사 보류]\n{reason}")
        return ReconciliationReport(ts=utc_now_iso(), is_matched=False, skipped_reason=reason)

    # 2. Settle any SUBMITTED/PARTIAL orders (e.g. US LOC or KR limit fills) BEFORE balance comparison
    order_svc = OrderService(ctx, sheet_manager, kis_client, notifier=notifier)
    order_svc.sync_pending_orders(markets=markets)

    if order_svc.last_sync_had_errors:
        reason = "미체결 주문 체결 조회/정산 중 오류가 발생하여 이중 계산 방지를 위해 잔고 대사를 보류했습니다."
        logger.warning("%s (user=%s)", reason, ctx.user_id)
        if notifier is not None:
            notifier.send_text(f"⚠️ [잔고 대사 보류]\n{reason}")
        return ReconciliationReport(ts=utc_now_iso(), is_matched=False, skipped_reason=reason)

    # Re-check queue in case settling pending orders queued writes due to quota error
    if sheet_manager.has_pending_writes():
        reason = "체결 정산 중 시트 기록이 대기열에 남아 잔고 대사를 보류했습니다."
        logger.warning("%s (user=%s)", reason, ctx.user_id)
        return ReconciliationReport(ts=utc_now_iso(), is_matched=False, skipped_reason=reason)

    target_markets = {str(m).upper() for m in markets}

    # Exclude symbols that still have active unsettled orders so reconciliation never creates duplicate manual lots
    active_pending_keys = [
        (po.market.upper(), po.symbol.upper())
        for po in sheet_manager.load_pending_orders(use_cache=False)
        if po.status in {PendingOrderStatus.SUBMITTED, PendingOrderStatus.PARTIAL}
        and po.market.upper() in target_markets
    ]

    kis_holdings: List[Dict[str, Any]] = []
    for mkt in markets:
        try:
            kis_holdings.extend(kis_client.inquire_balance(market=mkt))
        except Exception as exc:
            # Never reconcile against a partial/empty balance (would fabricate shortfalls)
            reason = f"{mkt} KIS 잔고 조회 실패로 잔고 대사를 보류했습니다: {exc}"
            logger.warning("%s (user=%s)", reason, ctx.user_id)
            if notifier is not None:
                notifier.send_text(f"⚠️ [잔고 대사 보류]\n{reason}")
            return ReconciliationReport(ts=utc_now_iso(), is_matched=False, skipped_reason=reason)

    sheet_lots = sheet_manager.load_lots(use_cache=False)
    report = reconcile_holdings(
        kis_holdings,
        sheet_lots,
        actor=f"reconciler:{ctx.user_id}",
        exclude_keys=active_pending_keys,
        markets=markets,
    )

    lots_to_upsert = list(report.created_manual_lots) + list(report.closed_duplicate_lots)
    if report.created_fills:
        fills_written = sheet_manager.append_fills(report.created_fills)
        if lots_to_upsert:
            sheet_manager.upsert_lots(lots_to_upsert, queue_only=not fills_written)
    elif lots_to_upsert:
        sheet_manager.upsert_lots(lots_to_upsert)
    for audit in report.audits:
        sheet_manager.append_audit(audit)

    if not report.is_matched:
        summary = ", ".join(f"{d.symbol}({d.market}) KIS {d.kis_qty} vs Sheet {d.sheet_qty}" for d in report.discrepancies)
        engage_kill_switch(ctx, sheet_manager, f"잔고 대사 불일치 {len(report.discrepancies)}건: {summary}"[:300])
        if notifier is not None:
            lines = ["🔎 [잔고 대사 불일치 감지 → 킬스위치 발동: 신규/자동 주문 차단]"]
            for d in report.discrepancies:
                lines.append(f"• {d.symbol}({d.market}): KIS {d.kis_qty}주 vs Sheet {d.sheet_qty}주 -> {d.action_taken}")
            lines.append("원장 확인 후 설정 화면에서 킬스위치를 해제하세요.")
            notifier.send_text("\n".join(lines))

    return report


def engage_kill_switch(ctx: UserContext, sheet_manager: UserSheetManager, reason: str) -> None:
    """Persist trading halt in the personal Sheet; OrderService/RiskManager block orders until manual release."""
    settings = sheet_manager.load_user_settings()
    settings.trading_halted = True
    settings.trading_halted_reason = reason
    sheet_manager.save_user_settings(settings)
    sheet_manager.append_audit(AuditRecord(utc_now_iso(), f"reconciler:{ctx.user_id}", "KILL_SWITCH_ENGAGED", reason))
    logger.warning("Kill-switch engaged for user=%s: %s", ctx.user_id, reason)


def release_kill_switch(ctx: UserContext, sheet_manager: UserSheetManager, actor: str) -> None:
    """Manual release after the user has verified the ledger against the broker account."""
    settings = sheet_manager.load_user_settings()
    prev_reason = settings.trading_halted_reason
    settings.trading_halted = False
    settings.trading_halted_reason = ""
    sheet_manager.save_user_settings(settings)
    sheet_manager.append_audit(AuditRecord(utc_now_iso(), actor, "KILL_SWITCH_RELEASED", f"released (was: {prev_reason})"))
