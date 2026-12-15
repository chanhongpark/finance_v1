"""
GitHub Actions / local CLI entry point for US Infinite Buying automated execution (R1.5, R11, R15).

- Reads 1-user-1-set credentials from environment variables (GitHub Repository Secrets,
  or the repository-root `.env` file as a local fallback without overriding existing env vars).
- Reads/writes all state exclusively to the user's personal Google Sheet.
- Performs ZERO git commits.
"""
from __future__ import annotations

from datetime import datetime, time
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.context import load_local_env, load_user_context_from_env
from core.data.market_data_provider import HybridMarketDataProvider
from core.execution.runner import run_daily_reconciliation, run_us_infinite_buying
from core.kis.client import KISClient
from core.ledger.models import LotStatus
from core.market_calendar import is_us_market_holiday, market_now
from core.notifier.telegram import TelegramNotifier
from core.sheets.user_sheet_manager import UserSheetManager

DEFAULT_US_INFINITE_SYMBOLS = ("TQQQ", "SOXL")
US_REGULAR_CLOSE_ET = time(16, 0)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("us_infinite_actions")


def is_us_post_close(now_et: datetime | None = None) -> bool:
    """Return True once US regular session has closed (>= 16:00 ET); morning cron runs reconcile-only."""
    et = market_now("US", now_et)
    return et.time() >= US_REGULAR_CLOSE_ET


def resolve_target_us_symbols(sheet: UserSheetManager, env_symbols: str | None = None) -> list[str]:
    """
    Resolve US Infinite Buying target symbols in priority order:
    1. Personal Sheet Settings (`us_infinite_symbols`) or non-empty `US_INFINITE_SYMBOLS` env var
    2. Plus any currently OPEN US `us_infinite_buying` lots so active positions are never skipped
    3. Fallback to DEFAULT_US_INFINITE_SYMBOLS only when neither configured nor holding any open lot.
    """
    raw_settings = sheet.load_raw_settings()
    env_val = os.getenv("US_INFINITE_SYMBOLS", "") if env_symbols is None else env_symbols
    symbols_csv = (raw_settings.get("us_infinite_symbols") or "").strip() or (env_val or "").strip()
    cfg_syms = [s.strip().upper() for s in symbols_csv.split(",") if s.strip()]

    open_inf_syms = [
        l.symbol.strip().upper()
        for l in sheet.load_lots()
        if l.status == LotStatus.OPEN
        and l.qty > 0
        and l.market.upper() == "US"
        and l.algo_id == "us_infinite_buying"
        and l.symbol.strip()
    ]

    combined = list(dict.fromkeys(cfg_syms + open_inf_syms))
    return combined if combined else list(DEFAULT_US_INFINITE_SYMBOLS)


def main() -> int:
    load_local_env(ROOT / ".env")

    if not os.getenv("IS_MOCK", "").strip():
        logger.warning(
            "IS_MOCK is unset or empty; defaulting to mock/VTS mode (IS_MOCK=true). "
            "Set IS_MOCK=false explicitly for live trading."
        )

    if is_us_market_holiday() and os.getenv("FORCE_RUN", "").lower() != "true":
        logger.info("US market holiday/weekend detected. Skipping execution.")
        return 0

    ctx = load_user_context_from_env()
    if not ctx.sheet_id:
        logger.error("SHEET_ID secret is not set. Aborting.")
        return 1

    sheet = UserSheetManager(ctx)
    sheet.flush_pending_writes()

    kis = KISClient(ctx)
    notifier = TelegramNotifier(ctx)
    provider = HybridMarketDataProvider(kis_client=kis)

    # 1. Reconcile US holdings before placing today's orders.
    #    Any mismatch (kill-switch engaged) or skipped reconciliation blocks today's automatic orders.
    report = run_daily_reconciliation(ctx, sheet, kis, markets=("US",), notifier=notifier)
    if not report.is_matched:
        reason = report.skipped_reason or f"잔고 대사 불일치 {len(report.discrepancies)}건 (킬스위치 발동)"
        logger.error("Reconciliation not clean; skipping automatic orders: %s", reason)
        notifier.send_text(f"⛔ [미국 무한매수 자동주문 중단]\n{reason}")
        return 2
    if sheet.load_user_settings().trading_halted:
        logger.error("Kill-switch is engaged; skipping automatic orders.")
        notifier.send_text("⛔ [미국 무한매수 자동주문 중단]\n킬스위치가 해제되지 않았습니다. 원장 확인 후 설정 화면에서 해제하세요.")
        return 2

    # 1.5. Post-close morning settlement run (e.g. 07:05 KST = 17:05 EST / 18:05 EDT):
    #      Reconciliation & pending-order expiry above are complete; do NOT place new orders in after-hours.
    force_run = os.getenv("FORCE_RUN", "").lower() == "true"
    if is_us_post_close() and not force_run:
        logger.info(
            "US regular session already closed (%s ET). Reconciliation completed; skipping order placement.",
            market_now("US").strftime("%Y-%m-%d %H:%M"),
        )
        return 0

    # 2. Target US symbols from personal Sheet Settings, env var, or active OPEN infinite-buying lots
    symbols = resolve_target_us_symbols(sheet)

    logger.info("Running US Infinite Buying for user=%s, symbols=%s", ctx.user_id, symbols)
    outcomes = run_us_infinite_buying(ctx, sheet, kis, provider, symbols=symbols, notifier=notifier)
    logger.info("Completed %d order evaluations.", len(outcomes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
