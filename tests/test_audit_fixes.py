"""Regression tests for audit fixes B-1, B-2, H-1 ~ H-7."""
from __future__ import annotations

import io
import json
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest
import requests

from core.algorithms import Market, PriceType, Signal, SignalAction, default_registry
from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
from core.data.fundamentals import DartFundamentalProvider, FundamentalSnapshot, evaluate_three_up
from core.execution.fees import estimate_fee_and_tax, kr_sell_tax_rate
from core.execution.order_service import UNCONFIRMED_PREFIX, OrderService
from core.execution.runner import release_kill_switch, run_daily_reconciliation
from core.indicators import calculate_technical_indicators, wilder_rsi
from core.kis.client import KISClient, KISOrderNotSentError, MockKISClient
from core.ledger.models import Lot, PendingOrderStatus
from core.market_calendar import market_now
from core.notifier.telegram import TelegramNotifier
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager

THREE_UP_OK = FundamentalSnapshot(
    symbol="005930", fiscal_year=2025,
    revenue=300.0, prev_revenue=280.0,
    op_income=40.0, prev_op_income=30.0,
    net_income=30.0, prev_net_income=25.0,
    dps=1500.0, prev_dps=1400.0,
)


def _ctx(tmp_path: Path, user_id: str = "auditor", mode: ExecutionMode = ExecutionMode.FULL_AUTO) -> UserContext:
    return UserContext(
        user_id=user_id,
        credentials=UserCredentials(kis_app_key="K", kis_app_secret="S", is_mock=True),
        sheet_id=f"sheet_{user_id}",
        settings=UserSettings(execution_mode=mode),
        base_data_dir=tmp_path / "data",
    )


def _sheet(ctx: UserContext) -> UserSheetManager:
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
    sheet.save_user_settings(ctx.settings)
    return sheet


def _df(prices: List[float], start: date = date(2026, 3, 1)) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"date": (start + timedelta(days=i)).strftime("%Y-%m-%d"), "open": p, "high": p + 50, "low": p - 50, "close": p, "volume": 1000}
            for i, p in enumerate(prices)
        ]
    )


def _buy(symbol: str = "005930", qty: int = 10, price: float = 10_000.0, algo: str = "kr_monthly_trend") -> Signal:
    return Signal(SignalAction.BUY, algo, "1.0.0", symbol, Market.KR, PriceType.LIMIT, price, qty=qty)


# ----------------------------------------------------------------------------------------------
# B-1: 3증 fundamental filter
# ----------------------------------------------------------------------------------------------
def test_three_up_evaluation_requires_all_three_and_fails_closed() -> None:
    assert evaluate_three_up(THREE_UP_OK).passed
    assert not evaluate_three_up(None).passed

    cut_dividend = FundamentalSnapshot(**{**THREE_UP_OK.to_dict(), "dps": 1400.0})
    res = evaluate_three_up(cut_dividend)
    assert not res.passed and res.revenue_up and res.profit_up and not res.dividend_up

    loss_making = FundamentalSnapshot(**{**THREE_UP_OK.to_dict(), "op_income": -5.0, "prev_op_income": -10.0})
    assert not evaluate_three_up(loss_making).passed  # 적자 축소는 증익이 아님


def test_fujimoto_stage1_blocked_by_failed_three_up_and_lazy_fetch_only_on_technical_pass() -> None:
    algo = default_registry.require("kr_fujimoto_126")
    rebound = _df([10000 - i * 250 for i in range(28)] + [3000, 3400])
    flat = _df([10000.0] * 40)
    calls: List[str] = []

    def fetch_ok():
        calls.append("x")
        return THREE_UP_OK

    assert algo.evaluate_entry("005930", flat, extra={"fundamentals_fn": fetch_ok}) is None
    assert calls == []  # no technical signal -> no DART lookup

    assert algo.evaluate_entry("005930", rebound, extra={"fundamentals_fn": fetch_ok}) is not None
    assert calls == ["x"]

    bad = FundamentalSnapshot(**{**THREE_UP_OK.to_dict(), "revenue": 100.0})
    assert algo.evaluate_entry("005930", rebound, extra={"fundamentals": bad}) is None


def _dart_fake_http(accounts: Dict[str, Any], dividends: Dict[str, Any]):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "CORPCODE.xml",
            "<result><list><corp_code>00126380</corp_code><corp_name>삼성전자</corp_name>"
            "<stock_code>005930</stock_code></list></result>".encode("utf-8"),
        )
    zip_bytes = buf.getvalue()
    calls: List[tuple] = []

    class Resp:
        def __init__(self, payload=None, content=b""):
            self._payload = payload
            self.content = content

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def http_get(url: str, params: Dict[str, Any]):
        calls.append((url.rsplit("/", 1)[-1], dict(params)))
        if url.endswith("corpCode.xml"):
            return Resp(content=zip_bytes)
        year = params.get("bsns_year")
        if url.endswith("fnlttSinglAcnt.json"):
            return Resp(accounts.get(year, {"status": "013", "message": "no data"}))
        return Resp(dividends.get(year, {"status": "013", "message": "no data"}))

    return http_get, calls


def test_dart_provider_parses_annual_report_and_falls_back_to_previous_year(tmp_path: Path) -> None:
    accounts = {
        "2024": {
            "status": "000",
            "list": [
                {"fs_div": "CFS", "sj_div": "IS", "account_nm": "매출액", "thstrm_amount": "300,000", "frmtrm_amount": "280,000"},
                {"fs_div": "CFS", "sj_div": "IS", "account_nm": "영업이익", "thstrm_amount": "40,000", "frmtrm_amount": "30,000"},
                {"fs_div": "CFS", "sj_div": "IS", "account_nm": "당기순이익", "thstrm_amount": "30,000", "frmtrm_amount": "25,000"},
            ],
        }
    }
    dividends = {
        "2024": {
            "status": "000",
            "list": [
                {"se": "주당 현금배당금(원)", "stock_knd": "보통주", "thstrm": "1,446", "frmtrm": "1,444"},
                {"se": "주당 현금배당금(원)", "stock_knd": "우선주", "thstrm": "1,447", "frmtrm": "1,445"},
            ],
        }
    }
    http_get, calls = _dart_fake_http(accounts, dividends)
    provider = DartFundamentalProvider("KEY", cache_dir=tmp_path / "f", http_get=http_get, min_interval_seconds=0)

    # as_of 2026: FY2025 not filed (013) -> falls back to FY2024
    snap = provider.get_snapshot("005930", as_of=date(2026, 2, 1))
    assert snap is not None and snap.fiscal_year == 2024
    assert (snap.revenue, snap.op_income, snap.dps, snap.prev_dps) == (300000.0, 40000.0, 1446.0, 1444.0)
    assert evaluate_three_up(snap).passed
    # No report for a year >= as_of.year is ever requested (look-ahead safety)
    assert all(int(p.get("bsns_year", 0)) < 2026 for name, p in calls if "bsns_year" in p)

    # Cached on disk: a fresh provider performs no HTTP calls
    http_get2, calls2 = _dart_fake_http({}, {})
    provider2 = DartFundamentalProvider("KEY", cache_dir=tmp_path / "f", http_get=http_get2, min_interval_seconds=0)
    assert provider2.get_snapshot("005930", as_of=date(2026, 2, 1)) == snap
    assert calls2 == []


def test_dart_provider_retries_connect_timeout_redacts_key_and_exposes_reason(tmp_path: Path, caplog) -> None:
    import logging
    import requests

    attempts = {"n": 0}

    def failing_http(url: str, params: dict):
        attempts["n"] += 1
        raise requests.exceptions.ConnectTimeout(
            f"HTTPSConnectionPool(host='opendart.fss.or.kr', port=443): url={url}?crtfc_key={params.get('crtfc_key')} timed out"
        )

    provider = DartFundamentalProvider(
        "SECRET_DART_KEY_12345",
        cache_dir=tmp_path / "f_timeout",
        http_get=failing_http,
        min_interval_seconds=0,
        max_retries=1,
    )
    with caplog.at_level(logging.WARNING):
        snap = provider.get_snapshot("071320", as_of=date(2026, 6, 1))

    assert snap is None
    assert attempts["n"] == 2  # initial + 1 retry
    assert "연결 시간 초과" in provider.get_last_error("071320")
    assert "SECRET_DART_KEY_12345" not in caplog.text
    assert "crtfc_key=***" in caplog.text


def test_dart_provider_falls_back_to_fnltt_singl_acnt_all(tmp_path: Path) -> None:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("CORPCODE.xml", "<result><list><corp_code>00159698</corp_code><stock_code>071320</stock_code></list></result>")
    zip_bytes = buf.getvalue()

    class Resp:
        def __init__(self, data=None, content=b""):
            self._data = data
            self.content = content

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    def http_get(url: str, params: dict):
        if url.endswith("corpCode.xml"):
            return Resp(content=zip_bytes)
        if url.endswith("fnlttSinglAcnt.json"):
            return Resp({"status": "013", "message": "조회된 데이타가 없습니다."})
        if url.endswith("fnlttSinglAcntAll.json") and params.get("bsns_year") == "2025":
            return Resp({
                "status": "000",
                "list": [
                    {"sj_div": "IS", "account_nm": "Ⅰ. 매출액", "thstrm_amount": "3998200", "frmtrm_amount": "3570300"},
                    {"sj_div": "IS", "account_nm": "영업이익", "thstrm_amount": "529600", "frmtrm_amount": "327900"},
                ],
            })
        if url.endswith("alotMatter.json") and params.get("bsns_year") == "2025":
            return Resp({
                "status": "000",
                "list": [{"se": "주당 현금배당금(원)", "stock_knd": "보통주", "thstrm": "6,157", "frmtrm": "3,879"}],
            })
        return Resp({"status": "013", "message": "no data"})

    provider = DartFundamentalProvider("KEY", cache_dir=tmp_path / "f_all", http_get=http_get, min_interval_seconds=0)
    snap = provider.get_snapshot("071320", as_of=date(2026, 6, 1))
    assert snap is not None and snap.fiscal_year == 2025
    assert evaluate_three_up(snap).passed


def test_naver_provider_parses_annual_actuals_excludes_consensus_and_caches(tmp_path: Path) -> None:
    from core.data.fundamentals import NaverFundamentalProvider

    payload = {
        "itemCode": "071320",
        "financeInfo": {
            "trTitleList": [
                {"isConsensus": "N", "title": "2023.12.", "key": "202312"},
                {"isConsensus": "N", "title": "2024.12.", "key": "202412"},
                {"isConsensus": "N", "title": "2025.12.", "key": "202512"},
                {"isConsensus": "Y", "title": "2026.12.", "key": "202612"},
            ],
            "rowList": [
                {"title": "매출액", "columns": {"202412": {"value": "35,703"}, "202512": {"value": "39,982"}, "202612": {"value": "38,622"}}},
                {"title": "영업이익", "columns": {"202412": {"value": "3,279"}, "202512": {"value": "5,296"}, "202612": {"value": "4,259"}}},
                {"title": "당기순이익", "columns": {"202412": {"value": "2,099"}, "202512": {"value": "3,389"}, "202612": {"value": "2,627"}}},
                {"title": "주당배당금", "columns": {"202412": {"value": "3,879"}, "202512": {"value": "6,157"}, "202612": {"value": "5,637"}}},
            ],
        },
    }

    calls = []

    class Resp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    def http_get(url: str, params: dict):
        calls.append(url)
        return Resp(payload)

    provider = NaverFundamentalProvider(cache_dir=tmp_path / "naver", http_get=http_get, min_interval_seconds=0)
    snap = provider.get_snapshot("071320", as_of=date(2026, 12, 9))
    assert snap is not None
    assert snap.source == "NAVER"
    assert snap.fiscal_year == 2025
    assert snap.revenue == 39982 * 1e8 and snap.prev_revenue == 35703 * 1e8
    assert snap.op_income == 5296 * 1e8 and snap.prev_op_income == 3279 * 1e8
    assert snap.dps == 6157.0 and snap.prev_dps == 3879.0
    assert evaluate_three_up(snap).passed
    assert len(calls) == 1

    # Disk cache hit on a fresh provider: 0 HTTP calls
    provider2 = NaverFundamentalProvider(
        cache_dir=tmp_path / "naver",
        http_get=lambda u, p: (_ for _ in ()).throw(AssertionError("should use cache")),
        min_interval_seconds=0,
    )
    assert provider2.get_snapshot("071320", as_of=date(2026, 12, 9)) == snap

    # ETF / empty columns -> fail-closed None with diagnostic reason
    etf_provider = NaverFundamentalProvider(
        cache_dir=tmp_path / "naver_etf",
        http_get=lambda u, p: Resp({"financeInfo": {"trTitleList": [], "rowList": []}}),
        min_interval_seconds=0,
    )
    assert etf_provider.get_snapshot("069500", as_of=date(2026, 12, 9)) is None
    assert "확정 연간 실적 부족" in etf_provider.get_last_error("069500")


def test_naver_order_insight_parses_ratios_yoy_and_supply_streaks(tmp_path: Path) -> None:
    from core.data.fundamentals import NaverFundamentalProvider

    quarter_payload = {
        "financeInfo": {
            "trTitleList": [
                {"isConsensus": "N", "title": "2025.09.", "key": "202509"},
                {"isConsensus": "N", "title": "2026.06.", "key": "202606"},
                {"isConsensus": "N", "title": "2026.09.", "key": "202609"},
                {"isConsensus": "Y", "title": "2026.12.", "key": "202612"},
            ],
            "rowList": [
                {"title": "매출액", "columns": {"202509": {"value": "1,000"}, "202609": {"value": "1,250"}}},
                {"title": "영업이익", "columns": {"202509": {"value": "-50"}, "202609": {"value": "120"}}},
                {"title": "당기순이익", "columns": {"202509": {"value": "100"}, "202609": {"value": "-20"}}},
                {"title": "영업이익률", "columns": {"202609": {"value": "9.60"}}},
                {"title": "ROE", "columns": {"202609": {"value": "14.20"}}},
                {"title": "부채비율", "columns": {"202609": {"value": "85.50"}}},
                {"title": "PBR", "columns": {"202609": {"value": "0.80"}}},
            ],
        }
    }
    integ_payload = {
        "totalInfos": [
            {"key": "PBR", "value": "0.75배"},
            {"key": "배당수익률", "value": "4.50%"},
            {"key": "주당배당금", "value": "2,500원"},
            {"key": "외인소진율", "value": "12.34%"},
        ],
        "dealTrendInfos": [
            {"bizdate": "20261208", "closePrice": "50,000", "foreignerPureBuyQuant": "+1,000", "organPureBuyQuant": "-200", "individualPureBuyQuant": "-800", "foreignerHoldRatio": "12.34%"},
            {"bizdate": "20261207", "closePrice": "49,500", "foreignerPureBuyQuant": "+500", "organPureBuyQuant": "-300", "individualPureBuyQuant": "-200", "foreignerHoldRatio": "12.30%"},
            {"bizdate": "20261204", "closePrice": "49,000", "foreignerPureBuyQuant": "+300", "organPureBuyQuant": "+400", "individualPureBuyQuant": "-700", "foreignerHoldRatio": "12.28%"},
            {"bizdate": "20261203", "closePrice": "48,500", "foreignerPureBuyQuant": "-100", "organPureBuyQuant": "+100", "individualPureBuyQuant": "0", "foreignerHoldRatio": "12.25%"},
        ],
    }

    calls = []

    class Resp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    def http_get(url: str, params: dict):
        calls.append(url)
        if url.endswith("/finance/quarter"):
            return Resp(quarter_payload)
        return Resp(integ_payload)

    provider = NaverFundamentalProvider(cache_dir=tmp_path / "naver_ins", http_get=http_get, min_interval_seconds=0)
    ins = provider.get_order_insight("071320")
    assert ins is not None
    assert (ins.roe, ins.debt_ratio, ins.op_margin, ins.pbr, ins.dividend_yield, ins.dps) == (14.2, 85.5, 9.6, 0.75, 4.5, 2500.0)
    assert ins.quarter_period == "2026.3Q" and ins.prev_quarter_period == "2025.3Q"
    yoy_by_label = {m.label: m for m in ins.quarter_yoy}
    assert yoy_by_label["매출액"].status_text == "+25.0%"
    assert yoy_by_label["영업이익"].status_text == "흑자전환"
    assert yoy_by_label["당기순이익"].status_text == "적자전환"
    assert ins.foreigner_streak == 3  # 3일 연속 순매수
    assert ins.organ_streak == -2  # 2일 연속 순매도
    assert ins.foreigner_5d_net == 1700
    assert ins.organ_5d_net == 0
    assert len(ins.recent_trends) == 4
    assert len(calls) == 2

    # In-memory TTL cache hit: no extra HTTP requests on dialog reruns
    assert provider.get_order_insight("071320") == ins
    assert len(calls) == 2


def test_kr_screening_without_dart_key_reports_note_and_no_fujimoto_buy(tmp_path: Path) -> None:
    from core.data.cache_store import SharedMarketCache
    from core.data.market_data_provider import HybridMarketDataProvider
    from core.execution.runner import run_kr_screening

    ctx = _ctx(tmp_path)
    sheet = _sheet(ctx)
    rebound = _df([10000 - i * 250 for i in range(28)] + [3000, 3400], start=date(2026, 9, 1))
    provider = HybridMarketDataProvider(cache=SharedMarketCache(shared_dir=tmp_path / "c"), kis_client=None, fdr_reader=lambda s, a, b: rebound)
    result = run_kr_screening(ctx, sheet, provider, ["005930"], include_live_quotes_for_candidates=False)
    assert not any(s.algo_id == "kr_fujimoto_126" for s in result["buy"])
    assert result.get("notes")

    class StubFund:
        def get_snapshot(self, symbol):
            return THREE_UP_OK

    provider2 = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c2"), kis_client=None, fdr_reader=lambda s, a, b: rebound,
        fundamental_provider=StubFund(),
    )
    result2 = run_kr_screening(ctx, sheet, provider2, ["005930"], include_live_quotes_for_candidates=False)
    assert any(s.algo_id == "kr_fujimoto_126" for s in result2["buy"])
    assert "notes" not in result2


# ----------------------------------------------------------------------------------------------
# H-3: Stage 2 / Stage 3 added-evidence conditions
# ----------------------------------------------------------------------------------------------
def test_stage2_requires_ma_reclaim_and_drawdown_guard() -> None:
    algo = default_registry.require("kr_fujimoto_126")
    lot = Lot("l2", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=1, avg_price=12000.0, algo_state={"entry_stage": 1})
    extra = {"existing_lot": lot, "fundamentals": THREE_UP_OK}

    reclaimed = _df([20000 - i * 100 for i in range(80)] + [14500])
    sig = algo.evaluate_entry("005930", reclaimed, extra=extra)
    assert sig is not None and sig.metadata["next_entry_stage"] == 2
    assert any("20일선" in c.name for c in sig.conditions)

    # Same MACD golden cross but close (12100) is still below the 20-day SMA (~13100) -> blocked
    below_ma = _df([20000 - i * 100 for i in range(80)] + [12100])
    assert algo.evaluate_entry("005930", below_ma, extra=extra) is None
    assert algo.evaluate_entry("005930", below_ma, params={"stage2_ma_period": 0}, extra=extra) is not None

    # Blind averaging-down guard: price 25% below the lot average -> blocked even with MA check off
    deep_lot = Lot("l2d", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=1, avg_price=16200.0, algo_state={"entry_stage": 1})
    assert algo.evaluate_entry(
        "005930", below_ma, params={"stage2_ma_period": 0}, extra={"existing_lot": deep_lot, "fundamentals": THREE_UP_OK}
    ) is None


def test_stage2_delayed_ma_reclaim_and_fading_macd_guard() -> None:
    algo = default_registry.require("kr_fujimoto_126")
    lot = Lot("l2_delay", "071320", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=1, avg_price=12200.0, algo_state={"entry_stage": 1})
    extra = {"existing_lot": lot, "fundamentals": THREE_UP_OK}

    # MACD turns positive while price is still below MA20, then 5 bars later price reclaims MA20 with rising MACD hist
    delayed = _df([20000 - i * 100 for i in range(80)] + [12200, 12250, 12300, 12350, 12400, 13400])
    ind = calculate_technical_indicators(delayed)
    assert ind["macd_hist"].iloc[-2] > 0.0 and ind["macd_hist"].iloc[-1] > ind["macd_hist"].iloc[-2]
    sig = algo.evaluate_entry("071320", delayed, extra=extra)
    assert sig is not None and sig.metadata["next_entry_stage"] == 2

    # Late/fading momentum: MACD hist is still positive (> 0) and close >= MA20, but hist is declining -> blocked
    fading = _df([20000 - i * 100 for i in range(80)] + [12200, 12600, 13200, 13800, 14200, 14300, 14100, 13900])
    ind_f = calculate_technical_indicators(fading)
    assert ind_f["macd_hist"].iloc[-1] > 0.0 and ind_f["macd_hist"].iloc[-1] < ind_f["macd_hist"].iloc[-2]
    assert algo.evaluate_entry("071320", fading, extra=extra) is None


def test_stage3_requires_tenkan_above_kijun() -> None:
    algo = default_registry.require("kr_fujimoto_126")
    lot = Lot("l3", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=3, avg_price=11000.0, algo_state={"entry_stage": 2})
    extra = {"existing_lot": lot, "fundamentals": THREE_UP_OK}

    uptrend = _df([10000] * 60 + [10000 + i * 100 for i in range(1, 31)])
    sig = algo.evaluate_entry("005930", uptrend, extra=extra)
    assert sig is not None and sig.metadata["next_entry_stage"] == 3
    assert any(c.name == "전환선 > 기준선" for c in sig.conditions)

    # Above the cloud but Tenkan(12000) < Kijun(13000) after a spike-and-fade -> no Stage 3
    spike_fade = _df([10000] * 60 + [11000, 12500, 14000, 15500, 16000] + [12000] * 12)
    assert algo.evaluate_entry("005930", spike_fade, extra=extra) is None


# ----------------------------------------------------------------------------------------------
# H-2: Wilder RSI
# ----------------------------------------------------------------------------------------------
def test_rsi_matches_wilder_reference_values() -> None:
    closes = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28,
              46.28, 46.00, 46.03, 46.41, 46.22, 45.64, 46.21, 46.25, 45.71, 46.45, 45.78, 45.35, 44.03, 44.18,
              44.22, 44.57, 43.42, 42.66, 43.13]
    rsi = wilder_rsi(pd.Series(closes))
    expected = [70.464, 66.249, 66.480, 69.346, 66.295, 57.915, 62.881, 63.209, 56.012, 62.340,
                54.671, 50.386, 40.019, 41.493, 41.903, 45.500, 37.323, 33.090, 37.789]
    assert rsi.iloc[14:].round(3).tolist() == pytest.approx(expected, abs=0.002)
    assert rsi.iloc[:14].tolist() == [50.0] * 14  # warm-up bars are neutral, not 0

    df = calculate_technical_indicators(_df(closes))
    assert df["rsi14"].round(3).iloc[14] == pytest.approx(70.464, abs=0.002)


# ----------------------------------------------------------------------------------------------
# H-1: 2026 securities transaction tax by market segment
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "segment,expected",
    [("KOSPI", 2000.0), ("KOSDAQ", 2000.0), ("KOSDAQ GLOBAL", 2000.0), ("KONEX", 1000.0), ("ETF", 0.0), ("UNKNOWN", 2000.0)],
)
def test_kr_sell_tax_2026_by_segment(segment: str, expected: float) -> None:
    fee, tax = estimate_fee_and_tax(
        "KR", True, 100, 10_000.0, symbol="000001", trade_date=date(2026, 12, 3), segment_resolver=lambda s: segment
    )
    assert tax == expected
    assert fee == 150.0


def test_kr_sell_tax_year_table_truncation_and_buy_exempt() -> None:
    assert kr_sell_tax_rate("KOSPI", date(2025, 6, 1)) == pytest.approx(0.0015)
    assert kr_sell_tax_rate("KOSPI", date(2027, 1, 4)) == pytest.approx(0.0020)
    _, tax = estimate_fee_and_tax("KR", True, 3, 3_335.0, symbol="x", trade_date=date(2026, 12, 3), segment_resolver=lambda s: "KOSPI")
    assert tax == 20.0  # 10,005 * 0.002 = 20.01 -> truncated to whole KRW
    _, buy_tax = estimate_fee_and_tax("KR", False, 100, 10_000.0, symbol="x", segment_resolver=lambda s: "KOSPI")
    assert buy_tax == 0.0


def test_order_service_applies_segment_tax_on_loss_making_sell(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    sheet = _sheet(ctx)
    svc = OrderService(ctx, sheet, MockKISClient(ctx), notifier=TelegramNotifier(ctx, dry_run=True), segment_resolver=lambda s: "KONEX")
    assert svc.execute_signal(_buy(qty=10, price=10_000.0), user_confirmed=True).executed
    sell = Signal(SignalAction.SELL, "kr_monthly_trend", "1.0.0", "005930", Market.KR, PriceType.LIMIT, 9_000.0, qty=10)
    assert svc.execute_signal(sell, user_confirmed=True).executed
    sell_fill = [f for f in sheet.load_fills(use_cache=False) if f.side.value == "SELL"][0]
    assert sell_fill.tax == 90.0  # KONEX 0.10% of 90,000, charged even on a losing sale


# ----------------------------------------------------------------------------------------------
# B-2: unknown-outcome submissions are never blindly re-sent
# ----------------------------------------------------------------------------------------------
class TimeoutAfterAcceptKIS(MockKISClient):
    """Broker accepts (and fills) the order but the HTTP response times out."""

    def __init__(self, ctx: UserContext) -> None:
        super().__init__(ctx)
        self.send_attempts = 0
        self.accept_at_broker = True

    def place_order(self, symbol, side, qty, price, market="KR", price_type="지정가", exchange="NASD"):
        self.send_attempts += 1
        if self.accept_at_broker:
            self.confirmed_fills["0000777"] = {
                "order_no": "0000777",
                "ord_dt": market_now("KR").date().strftime("%Y-%m-%d"),
                "symbol": symbol,
                "side": side.upper(),
                "ord_qty": int(qty),
                "filled_qty": int(qty),
                "unfilled_qty": 0,
                "avg_price": float(price),
            }
        raise requests.Timeout("read timed out")


def test_timeout_records_unconfirmed_blocks_resend_and_sync_adopts_real_order(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    sheet = _sheet(ctx)
    kis = TimeoutAfterAcceptKIS(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    out1 = svc.execute_signal(_buy(), user_confirmed=True)
    assert out1.decision == "UNCONFIRMED"
    assert out1.order_no.startswith(UNCONFIRMED_PREFIX)

    # User clicks again: must NOT reach the broker
    out2 = svc.execute_signal(_buy(), user_confirmed=True)
    assert out2.decision == "REJECTED_UNCONFIRMED"
    assert kis.send_attempts == 1

    # Next settlement matches the broker order (same day/symbol/side/qty, untracked order_no)
    outcomes = svc.sync_pending_orders(markets=("KR",))
    assert not svc.last_sync_had_errors
    assert [o.filled_qty for o in outcomes] == [10]
    pos = {po.order_no: po for po in sheet.load_pending_orders(use_cache=False)}
    assert pos["0000777"].status == PendingOrderStatus.FILLED
    assert pos[out1.order_no].status == PendingOrderStatus.EXPIRED
    fills = sheet.load_fills(use_cache=False)
    assert len(fills) == 1 and fills[0].order_no == "0000777" and fills[0].qty == 10

    # Block is lifted once resolved
    assert svc._find_unconfirmed_order(_buy()) is None


def test_unconfirmed_order_never_found_expires_after_session(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    sheet = _sheet(ctx)
    kis = TimeoutAfterAcceptKIS(ctx)
    kis.accept_at_broker = False
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))
    out = svc.execute_signal(_buy(), user_confirmed=True)
    assert out.decision == "UNCONFIRMED"

    # Same session: still unresolved -> stays active and keeps blocking
    svc.sync_pending_orders(markets=("KR",))
    assert svc._find_unconfirmed_order(_buy()) is not None

    # Simulate next trading day
    po = next(p for p in sheet.load_pending_orders(use_cache=False) if p.order_no == out.order_no)
    po.order_date = (market_now("KR").date() - timedelta(days=1)).strftime("%Y-%m-%d")
    sheet.upsert_pending_orders([po])
    stale = [p for p in sheet.load_pending_orders(use_cache=False) if p.order_no == out.order_no and p.order_date != po.order_date]
    for p in stale:  # drop the original-date row (order_key includes the date)
        p.status = PendingOrderStatus.EXPIRED
        sheet.upsert_pending_orders([p])
    svc.sync_pending_orders(markets=("KR",))
    final = next(p for p in sheet.load_pending_orders(use_cache=False) if p.order_key == po.order_key)
    assert final.status == PendingOrderStatus.EXPIRED
    assert final.metadata.get("unconfirmed_result") == "NOT_FOUND"
    assert sheet.load_fills(use_cache=False) == []


def test_ambiguous_unconfirmed_match_blocks_reconciliation(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    sheet = _sheet(ctx)
    kis = TimeoutAfterAcceptKIS(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))
    svc.execute_signal(_buy(), user_confirmed=True)
    dup = dict(kis.confirmed_fills["0000777"], order_no="0000778")
    kis.confirmed_fills["0000778"] = dup
    svc.sync_pending_orders(markets=("KR",))
    assert svc.last_sync_had_errors
    assert sheet.load_fills(use_cache=False) == []


def test_pre_send_failure_is_plain_order_failed(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    sheet = _sheet(ctx)

    class TokenFailKIS(MockKISClient):
        def place_order(self, *a, **kw):
            raise KISOrderNotSentError("token error")

    svc = OrderService(ctx, sheet, TokenFailKIS(ctx), notifier=TelegramNotifier(ctx, dry_run=True))
    out = svc.execute_signal(_buy(), user_confirmed=True)
    assert out.decision == "ORDER_FAILED"
    assert sheet.load_pending_orders(use_cache=False) == []


def test_kis_client_marks_token_failure_as_not_sent(tmp_path: Path, monkeypatch) -> None:
    ctx = _ctx(tmp_path)
    client = KISClient(ctx, calls_per_second=100.0)

    def boom():
        raise RuntimeError("EGW00133 token rate limited")

    monkeypatch.setattr(client, "get_access_token", boom)
    monkeypatch.setattr("core.kis.client.requests.post", lambda *a, **k: pytest.fail("must not send"))
    with pytest.raises(KISOrderNotSentError):
        client.place_order("005930", "BUY", 1, 70_000.0, market="KR")


# ----------------------------------------------------------------------------------------------
# H-4: risk inputs are derived automatically (daily limit, weight, circuit breaker, cash buffer)
# ----------------------------------------------------------------------------------------------
def test_daily_buy_limit_accumulates_from_ledger(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    ctx.settings.max_daily_buy_amount_krw = 250_000.0
    ctx.settings.max_symbol_weight_pct = 1.0
    sheet = _sheet(ctx)
    svc = OrderService(ctx, sheet, MockKISClient(ctx), notifier=TelegramNotifier(ctx, dry_run=True))
    assert svc.execute_signal(_buy("005930", qty=10, price=10_000.0), user_confirmed=True).executed
    assert svc.execute_signal(_buy("000660", qty=10, price=10_000.0), user_confirmed=True).executed
    out = svc.execute_signal(_buy("035420", qty=10, price=10_000.0), user_confirmed=True)
    assert out.decision == "REJECTED_RISK" and "일일 최대 매수금액" in out.message


def test_circuit_breaker_weight_and_cash_buffer_use_account_summary(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    ctx.settings.max_symbol_weight_pct = 1.0
    sheet = _sheet(ctx)
    kis = MockKISClient(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))

    # Circuit breaker: total fell 10% vs previous day
    kis.cash["KR"] = 900_000.0
    kis.prev_total_value["KR"] = 1_000_000.0
    out = svc.execute_signal(_buy(qty=1, price=10_000.0), user_confirmed=True)
    assert out.decision == "REJECTED_RISK" and "서킷브레이커" in out.message

    # Cash buffer: 1,000,000 total, buying 950,000 leaves 5% < 10% buffer
    kis.prev_total_value["KR"] = None
    kis.cash["KR"] = 1_000_000.0
    out = svc.execute_signal(_buy(qty=95, price=10_000.0), user_confirmed=True)
    assert out.decision == "REJECTED_RISK" and "현금 유보" in out.message

    # Insufficient buying power
    out = svc.execute_signal(_buy(qty=200, price=10_000.0), user_confirmed=True)
    assert out.decision == "REJECTED_RISK"

    # Symbol weight now enforced from the real account total (previously skipped with total=0)
    ctx2 = _ctx(tmp_path, user_id="w")
    ctx2.settings.max_symbol_weight_pct = 0.25
    sheet2 = _sheet(ctx2)
    kis2 = MockKISClient(ctx2)
    kis2.cash["KR"] = 1_000_000.0
    svc2 = OrderService(ctx2, sheet2, kis2, notifier=TelegramNotifier(ctx2, dry_run=True))
    out = svc2.execute_signal(_buy(qty=30, price=10_000.0), user_confirmed=True)
    assert out.decision == "REJECTED_RISK" and "비중" in out.message
    assert svc2.execute_signal(_buy(qty=20, price=10_000.0), user_confirmed=True).executed


def test_account_summary_failure_fails_closed(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    sheet = _sheet(ctx)

    class SummaryDownKIS(MockKISClient):
        def inquire_account_summary(self, *a, **kw):
            raise RuntimeError("EGW00201 rate limit")

    kis = SummaryDownKIS(ctx)
    svc = OrderService(ctx, sheet, kis, notifier=TelegramNotifier(ctx, dry_run=True))
    out = svc.execute_signal(_buy(), user_confirmed=True)
    assert out.decision == "REJECTED_RISK"
    assert kis.placed_orders == []


# ----------------------------------------------------------------------------------------------
# H-5: KIS continuation paging
# ----------------------------------------------------------------------------------------------
def test_inquire_ccnl_follows_tr_cont_pages(tmp_path: Path, monkeypatch) -> None:
    ctx = _ctx(tmp_path)
    client = KISClient(ctx, calls_per_second=1000.0)
    monkeypatch.setattr(client, "get_access_token", lambda: "tok")
    seen: List[Dict[str, Any]] = []
    pages = [
        ({"tr_cont": "F"}, {"rt_cd": "0", "output1": [{"odno": "1", "tot_ccld_qty": "1"}], "ctx_area_fk100": "FK1", "ctx_area_nk100": "NK1"}),
        ({"tr_cont": "M"}, {"rt_cd": "0", "output1": [{"odno": "2", "tot_ccld_qty": "2"}], "ctx_area_fk100": "FK2", "ctx_area_nk100": "NK2"}),
        ({"tr_cont": "D"}, {"rt_cd": "0", "output1": [{"odno": "3", "tot_ccld_qty": "3"}], "ctx_area_fk100": "", "ctx_area_nk100": ""}),
    ]

    class Resp:
        def __init__(self, headers, body):
            self.headers = headers
            self._body = body

        def raise_for_status(self):
            return None

        def json(self):
            return self._body

    def fake_get(url, headers=None, params=None, timeout=None):
        seen.append({"tr_cont": headers.get("tr_cont"), "fk": params.get("CTX_AREA_FK100"), "nk": params.get("CTX_AREA_NK100")})
        return Resp(*pages[len(seen) - 1])

    monkeypatch.setattr("core.kis.client.requests.get", fake_get)
    rows = client.inquire_ccnl(market="KR")
    assert [r["order_no"] for r in rows] == ["1", "2", "3"]
    assert seen == [
        {"tr_cont": "", "fk": "", "nk": ""},
        {"tr_cont": "N", "fk": "FK1", "nk": "NK1"},
        {"tr_cont": "N", "fk": "FK2", "nk": "NK2"},
    ]


def test_paging_raises_on_kis_error_and_page_overflow(tmp_path: Path, monkeypatch) -> None:
    ctx = _ctx(tmp_path)
    client = KISClient(ctx, calls_per_second=1000.0)
    monkeypatch.setattr(client, "get_access_token", lambda: "tok")

    class Resp:
        headers = {"tr_cont": "M"}

        def raise_for_status(self):
            return None

        def json(self):
            return {"rt_cd": "0", "output1": [{"pdno": "005930", "hldg_qty": "1"}], "ctx_area_fk100": "F", "ctx_area_nk100": "N"}

    monkeypatch.setattr("core.kis.client.requests.get", lambda *a, **k: Resp())
    with pytest.raises(RuntimeError, match="pagination exceeded"):
        client.inquire_balance(market="KR")

    class ErrResp(Resp):
        def json(self):
            return {"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "초당 거래건수 초과"}

    monkeypatch.setattr("core.kis.client.requests.get", lambda *a, **k: ErrResp())
    with pytest.raises(RuntimeError, match="EGW00201"):
        client.inquire_balance(market="KR")


# ----------------------------------------------------------------------------------------------
# H-6: reconciliation kill-switch
# ----------------------------------------------------------------------------------------------
def test_reconciliation_mismatch_engages_kill_switch_until_manual_release(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    sheet = _sheet(ctx)
    kis = MockKISClient(ctx)
    kis.holdings = [{"symbol": "005930", "market": "KR", "qty": 5, "avg_price": 70_000.0, "current_price": 70_000.0}]
    notifier = TelegramNotifier(ctx, dry_run=True)

    report = run_daily_reconciliation(ctx, sheet, kis, markets=("KR",), notifier=notifier)
    assert not report.is_matched
    assert sheet.load_user_settings().trading_halted

    svc = OrderService(ctx, sheet, kis, notifier=notifier)
    out = svc.execute_signal(_buy("000660"), user_confirmed=True)
    assert out.decision == "REJECTED_HALTED"
    auto_sell = Signal(SignalAction.SELL, "manual", "0.0.0", "005930", Market.KR, PriceType.LIMIT, 70_000.0, qty=1)
    assert svc.execute_signal(auto_sell, user_confirmed=False).decision == "REJECTED_HALTED"
    assert kis.placed_orders == []

    release_kill_switch(ctx, sheet, actor="user:test")
    assert not sheet.load_user_settings().trading_halted
    assert svc.execute_signal(_buy("000660"), user_confirmed=True).executed


def test_balance_inquiry_failure_skips_reconciliation_without_fabricating_shortfall(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    sheet = _sheet(ctx)

    class BalanceDownKIS(MockKISClient):
        def inquire_balance(self, market="KR", exchange="NASD"):
            raise RuntimeError("timeout")

    kis = BalanceDownKIS(ctx)
    sheet.upsert_lots([Lot("l1", "005930", "KR", "manual", "0.0.0", "2026-01-02", qty=5, avg_price=70_000.0)])
    report = run_daily_reconciliation(ctx, sheet, kis, markets=("KR",))
    assert report.skipped_reason
    assert report.discrepancies == []
    assert not sheet.load_user_settings().trading_halted


# ----------------------------------------------------------------------------------------------
# H-7: compliance disclaimers
# ----------------------------------------------------------------------------------------------
# Dashboard live-quote robustness (KIS read timeouts)
# ----------------------------------------------------------------------------------------------
def test_live_quote_failure_backs_off_then_retries(tmp_path: Path, monkeypatch) -> None:
    from core.data.cache_store import SharedMarketCache
    from core.data.market_data_provider import HybridMarketDataProvider

    class FlakyKIS:
        def __init__(self):
            self.calls = 0
            self.fail = True

        def get_current_price(self, symbol, market="KR"):
            self.calls += 1
            if self.fail:
                raise requests.ReadTimeout("Read timed out. (read timeout=5.0)")
            return {"symbol": symbol, "price": 1000.0}

    clock = {"t": 1000.0}
    monkeypatch.setattr("core.data.market_data_provider.time.monotonic", lambda: clock["t"])
    kis = FlakyKIS()
    provider = HybridMarketDataProvider(cache=SharedMarketCache(shared_dir=tmp_path), kis_client=kis, quote_failure_backoff_seconds=120.0)

    assert provider.get_live_quote("237690") is None
    clock["t"] += 60  # next 1-minute dashboard refresh: still backing off, no KIS call
    assert provider.get_live_quote("237690") is None
    assert kis.calls == 1

    kis.fail = False
    clock["t"] += 61  # backoff elapsed -> retried and recovered
    assert provider.get_live_quote("237690")["price"] == 1000.0
    assert kis.calls == 2


def test_kis_quote_uses_short_timeout(tmp_path: Path, monkeypatch) -> None:
    ctx = _ctx(tmp_path)
    client = KISClient(ctx, calls_per_second=1000.0)
    monkeypatch.setattr(client, "get_access_token", lambda: "tok")
    seen: List[float] = []

    class Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"output": {"stck_prpr": "1000"}}

    def fake_get(url, headers=None, params=None, timeout=None):
        seen.append(timeout)
        return Resp()

    monkeypatch.setattr("core.kis.client.requests.get", fake_get)
    client.get_current_price("237690", market="KR")
    assert seen == [client.quote_timeout] and client.quote_timeout < client.timeout


def test_dashboard_last_update_caption_is_rendered_inside_fragment() -> None:
    src = Path(__file__).resolve().parent.parent.joinpath("ui", "pages", "1_dashboard.py").read_text(encoding="utf-8")
    # Writing from the fragment into an st.empty() created outside it raises StreamlitInvalidLayoutContextError
    assert "last_updated_slot" not in src


# ----------------------------------------------------------------------------------------------
# DART_API_KEY lookup from Streamlit Secrets
# ----------------------------------------------------------------------------------------------
def test_dart_key_lookup_handles_toml_table_pitfall_and_never_borrows_other_users_key() -> None:
    import tomllib

    from ui.auth import find_dart_api_key

    # Key appended at the bottom of secrets lands inside the last [table] in TOML
    misplaced = tomllib.loads('SHEET_ID = "s"\n[gcp_service_account]\ntype = "service_account"\nDART_API_KEY = "abc"\n')
    assert "DART_API_KEY" not in misplaced
    assert find_dart_api_key(misplaced, {}) == ("abc", "gcp_service_account")

    top = tomllib.loads('DART_API_KEY = "top"\n[gcp_service_account]\ntype = "x"\n')
    assert find_dart_api_key(top, {}) == ("top", "top-level")
    assert find_dart_api_key(top, {"DART_API_KEY": "mine"}) == ("mine", "user")

    multi = tomllib.loads('[users.a]\npassword = "p"\n[users.b]\nDART_API_KEY = "b_key"\n')
    assert find_dart_api_key(multi, dict(multi["users"]["a"])) == ("", "")
    assert find_dart_api_key({}, {}) == ("", "")
