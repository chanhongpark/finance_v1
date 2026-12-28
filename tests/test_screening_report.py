"""Per-symbol screening report: verdicts & conditions are available even when nothing is recommended."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
from core.data.cache_store import SharedMarketCache
from core.data.fundamentals import FundamentalSnapshot
from core.data.market_data_provider import HybridMarketDataProvider
from core.execution.runner import run_kr_screening, run_us_screening
from core.ledger.models import PendingOrder, PendingOrderStatus
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager
from ui.components.screening_report import short_reason

THREE_UP_OK = FundamentalSnapshot(
    symbol="005930", fiscal_year=2025, revenue=3.0, prev_revenue=2.0, op_income=2.0, prev_op_income=1.0,
    net_income=1.0, prev_net_income=0.5, dps=2.0, prev_dps=1.0,
)


def _df(prices, start=date(2026, 9, 1)) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"date": (start + timedelta(days=i)).strftime("%Y-%m-%d"), "open": p, "high": p + 50, "low": p - 50, "close": p, "volume": 1000}
            for i, p in enumerate(prices)
        ]
    )


def _setup(tmp_path: Path, user_id: str = "rep"):
    ctx = UserContext(
        user_id=user_id,
        credentials=UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01"),
        sheet_id=f"sheet_{user_id}",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data",
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.ensure_schema()
    return ctx, sheet


class _StubFund:
    def get_snapshot(self, symbol):
        return THREE_UP_OK


def test_kr_report_lists_every_symbol_and_algorithm_with_reasons(tmp_path: Path) -> None:
    ctx, sheet = _setup(tmp_path)
    flat = _df([10000.0] * 40)
    rebound = _df([10000 - i * 250 for i in range(28)] + [3000, 3400])
    data = {"005930": rebound, "000660": flat}

    def fdr(sym, s, e):
        if sym == "999999":
            raise RuntimeError("unknown symbol")
        return data[sym]

    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c"), kis_client=None, fdr_reader=fdr, fundamental_provider=_StubFund()
    )
    result = run_kr_screening(ctx, sheet, provider, ["005930", "000660", "999999"], include_live_quotes_for_candidates=False)
    report = {item["symbol"]: item for item in result["diagnostics"]}
    assert set(report) == {"005930", "000660", "999999"}

    algo_ids = {r["algo_id"] for r in report["000660"]["algos"]}
    assert algo_ids == {"kr_monthly_trend", "kr_cup_and_handle", "kr_fujimoto_126", "kr_smc"}

    # Recommended symbol: Fujimoto SIGNAL with RSI + 3증 conditions recorded
    fuj_ok = next(r for r in report["005930"]["algos"] if r["algo_id"] == "kr_fujimoto_126")
    assert fuj_ok["verdict"] == "SIGNAL"
    assert {c["name"][:3] for c in fuj_ok["conditions"]} >= {"RSI", "3증("}
    assert short_reason(fuj_ok).startswith("✅ 신호")

    # Non-recommended symbol: failed RSI condition is visible with its actual value
    fuj_no = next(r for r in report["000660"]["algos"] if r["algo_id"] == "kr_fujimoto_126")
    assert fuj_no["verdict"] == "NO_SIGNAL"
    failed = [c for c in fuj_no["conditions"] if not c["passed"]]
    assert failed and failed[0]["name"].startswith("RSI")
    assert any("3증(재무) 조회 생략" in n for n in fuj_no["notes"])
    assert short_reason(fuj_no).startswith("❌ RSI")

    cup = next(r for r in report["000660"]["algos"] if r["algo_id"] == "kr_cup_and_handle")
    assert cup["verdict"] == "NO_SIGNAL" and cup["notes"]
    assert short_reason(cup).startswith("❌ ")

    # Symbol whose data could not be loaded
    assert report["999999"]["bars"] == 0
    assert all(r["verdict"] == "NO_DATA" for r in report["999999"]["algos"])
    assert report["000660"]["last_close"] == 10000.0 and report["000660"]["bars"] == 40


def test_report_marks_signal_suppressed_by_pending_order(tmp_path: Path) -> None:
    ctx, sheet = _setup(tmp_path, "rep_po")
    df = _df([100.0 - i * 2.5 for i in range(28)] + [30.0, 34.5])
    sheet.upsert_pending_orders([
        PendingOrder("0001", "MSFT", "US", "us_fujimoto_126", "1.0.0", "BUY", req_qty=1, limit_price=34.5,
                     status=PendingOrderStatus.SUBMITTED, order_date="2026-10-01", metadata={"next_entry_stage": 1})
    ])
    provider = HybridMarketDataProvider(cache=SharedMarketCache(shared_dir=tmp_path / "c"), kis_client=None, fdr_reader=lambda *a: df)
    result = run_us_screening(ctx, sheet, provider, ["msft"], include_live_quotes_for_candidates=False)
    assert not result["buy"]
    fuj = next(r for r in result["diagnostics"][0]["algos"] if r["algo_id"] == "us_fujimoto_126")
    assert fuj["verdict"] == "PENDING"
    assert short_reason(fuj) == "⏳ 미체결 주문 대기"


def test_screening_report_component_renders(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    def _app():
        from ui.components.screening_report import render_screening_report

        report = [
            {
                "symbol": "AAPL", "bars": 120, "last_date": "2026-12-02", "last_close": 190.5, "live": True,
                "algos": [
                    {"algo_id": "us_fujimoto_126", "algo_name": "후지모토 1:2:6 분할매매", "verdict": "NO_SIGNAL", "phase": "live",
                     "conditions": [{"name": "RSI(14) 과매도 반등", "value": "55.0→54.0", "threshold": 32.0, "op": "<=", "passed": False, "desc": "d"}],
                     "notes": ["1단계 진입 조건 평가"], "holding": None, "signal": None},
                    {"algo_id": "us_monthly_trend", "algo_name": "월봉 10이평 추세추종 (GTAA)", "verdict": "SIGNAL", "phase": "daily",
                     "conditions": [], "notes": ["예산 $1,000"], "holding": None,
                     "signal": {"price": 190.5, "qty": 5, "score": 70.0, "reason": "월봉 골든크로스"}},
                ],
            }
        ]
        render_screening_report(report, "US", lambda s, m: s, key_prefix="t")

    at = AppTest.from_function(_app, default_timeout=60).run()
    assert not at.exception
    assert any("종목별 스크리닝 결과 (1종목 · 신호 1종목)" in h.value for h in at.subheader)
    table = at.dataframe[0].value
    assert list(table.columns)[:4] == ["상세", "종목", "기준일", "현재가"]
    assert table.iloc[0]["상세"] == "🔍 상세 ▸"
    assert table.iloc[0]["후지모토 1:2:6 분할매매"] == "❌ 0/1 · RSI(14) 과매도 반등"
    assert table.iloc[0]["월봉 10이평 추세추종 (GTAA)"] == "✅ 신호 (5주)"
    # No per-symbol expanders and no detail until a symbol is picked
    assert len(at.expander) == 0
    assert len(at.dataframe) == 1

    at.selectbox(key="t_report_pick").set_value("AAPL").run()
    assert not at.exception
    assert not at.warning
    # Popup renders conditions as a static Markdown table (no extra data-grid per algorithm)
    assert len(at.dataframe) == 1
    cond_md = next(m.value for m in at.markdown if "| 판정 | 조건 | 실제값 | 기준 | 기준까지 | 설명 |" in m.value)
    assert "-40.7%" in cond_md  # 54.0 must fall to 32.0
    # The picker resets so the same symbol can be opened again
    assert at.selectbox(key="t_report_pick").value is None

    # Any later rerun outside the popup closes it (detail is not rendered inline below the table)
    at.segmented_control(key="t_report_filter").set_value("신호 있음").run()
    assert not at.exception
    assert not any("| 판정 |" in m.value for m in at.markdown)


def test_conditions_markdown_table_escapes_cells() -> None:
    from ui.components.screening_report import conditions_markdown_table

    md = conditions_markdown_table(
        [{"name": "가격|조건", "value": "$1.00", "threshold": 2, "op": ">=", "passed": False, "desc": "a\nb"}]
    )
    row = md.splitlines()[2]
    assert "가격\\|조건" in row and "\\$1.00" in row and "a b" in row
    assert "+100.0%" in row


def test_screening_report_sorting_and_gap_helpers() -> None:
    from ui.components.screening_report import _symbol_sort_key, condition_gap, table_cell

    def _algo(verdict, passed_flags):
        return {
            "verdict": verdict,
            "conditions": [{"name": f"c{i}", "value": 1, "threshold": 2, "op": ">", "passed": p} for i, p in enumerate(passed_flags)],
            "notes": [],
        }

    no_data = {"symbol": "ND", "bars": 0, "algos": [{"verdict": "NO_DATA", "conditions": [], "notes": []}]}
    far = {"symbol": "FAR", "bars": 50, "algos": [_algo("NO_SIGNAL", [False, False, True])]}
    near = {"symbol": "NEAR", "bars": 50, "algos": [_algo("NO_SIGNAL", [True, True, False])]}
    sig = {"symbol": "SIG", "bars": 50, "algos": [_algo("SIGNAL", [True])]}
    ordered = [i["symbol"] for i in sorted([no_data, far, near, sig], key=_symbol_sort_key)]
    assert ordered == ["SIG", "NEAR", "FAR", "ND"]

    assert table_cell(near["algos"][0]) == "❌ 2/3 · c2"
    assert table_cell(far["algos"][0]) == "❌ 1/3 · c0 외 1건"
    assert condition_gap({"value": "70,000", "threshold": 77000, "op": ">=", "passed": False}) == "+10.0%"
    assert condition_gap({"value": 5, "threshold": 3, "op": ">", "passed": True}) == ""
    assert condition_gap({"value": "상승", "threshold": "하락", "op": "==", "passed": False}) == ""


def test_screening_detail_charts_load_only_on_demand() -> None:
    from streamlit.testing.v1 import AppTest
    from ui.components.screening_report import build_screening_daily_chart, build_screening_monthly_chart

    dates = pd.date_range("2025-01-02", periods=260, freq="B")
    sample_df = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "open": [100.0 + i * 0.2 for i in range(len(dates))],
        "high": [102.0 + i * 0.2 for i in range(len(dates))],
        "low": [98.0 + i * 0.2 for i in range(len(dates))],
        "close": [101.0 + i * 0.2 for i in range(len(dates))],
        "volume": [100_000 + i * 100 for i in range(len(dates))],
    })

    # Verify chart builders directly
    daily_fig = build_screening_daily_chart(sample_df, "US")
    assert daily_fig is not None
    trace_names = {t.name for t in daily_fig.data}
    assert {"일봉", "MA20", "MA60", "구름상단", "구름하단", "전환선", "기준선", "RSI(14)", "MACD", "Signal", "MACD Hist"} <= trace_names

    monthly_fig = build_screening_monthly_chart(sample_df, sma_period=10)
    assert monthly_fig is not None
    assert {"월봉", "월봉 SMA(10)"} <= {t.name for t in monthly_fig.data}

    # Verify on-demand loading via AppTest: 0 OHLCV loads until a symbol's detail popup is opened
    def _app():
        import pandas as _pd
        import streamlit as st
        from ui.components.screening_report import render_screening_report

        _dates = _pd.date_range("2025-01-02", periods=260, freq="B")
        _df_local = _pd.DataFrame({
            "date": [d.strftime("%Y-%m-%d") for d in _dates],
            "open": [100.0 + i * 0.2 for i in range(len(_dates))],
            "high": [102.0 + i * 0.2 for i in range(len(_dates))],
            "low": [98.0 + i * 0.2 for i in range(len(_dates))],
            "close": [101.0 + i * 0.2 for i in range(len(_dates))],
            "volume": [100_000 + i * 100 for i in range(len(_dates))],
        })
        loaded = st.session_state.setdefault("_loaded_syms", [])

        class _TrackingCache:
            def load_ohlcv(self, market, symbol):
                loaded.append((market, symbol))
                return _df_local

        class _TrackingProvider:
            cache = _TrackingCache()

        report = [
            {
                "symbol": "AAPL", "bars": 260, "last_date": "2026-01-01", "last_close": 152.8, "live": False,
                "algos": [
                    {"algo_id": "us_monthly_trend", "algo_name": "월봉 10이평 추세추종 (GTAA)", "verdict": "NO_SIGNAL",
                     "phase": "daily", "conditions": [{"name": "월봉종가 vs SMA(10)", "value": 152.8, "threshold": 140.0, "op": ">", "passed": True, "desc": "d"}],
                     "notes": [], "holding": None, "signal": None},
                ],
            },
            {
                "symbol": "MSFT", "bars": 260, "last_date": "2026-01-01", "last_close": 400.0, "live": False,
                "algos": [
                    {"algo_id": "us_monthly_trend", "algo_name": "월봉 10이평 추세추종 (GTAA)", "verdict": "NO_SIGNAL",
                     "phase": "daily", "conditions": [], "notes": [], "holding": None, "signal": None},
                ],
            },
        ]
        render_screening_report(report, "US", lambda s, m: s, key_prefix="lazy", data_provider=_TrackingProvider())

    at = AppTest.from_function(_app, default_timeout=60).run()
    assert not at.exception
    # Initial table render must NOT load OHLCV or build charts for any symbol
    assert at.session_state["_loaded_syms"] == []

    # Opening detail for AAPL loads OHLCV ONLY for AAPL and renders indicator summary + charts
    at.selectbox(key="lazy_report_pick").set_value("AAPL").run()
    assert not at.exception
    assert at.session_state["_loaded_syms"] == [("US", "AAPL")]
    assert any("RSI(14)" in c.value and "MACD Hist" in c.value and "월봉SMA10" in c.value for c in at.caption)


def test_screening_progress_callback_and_throttling(tmp_path: Path) -> None:
    import importlib

    rec_mod = importlib.import_module("ui.pages.2_recommendations")

    ctx, sheet = _setup(tmp_path, "prog")
    flat = _df([10000.0] * 40)
    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c_prog"),
        kis_client=None,
        fdr_reader=lambda *a: flat,
        fundamental_provider=_StubFund(),
    )

    events: list[tuple[float, str]] = []
    run_kr_screening(
        ctx, sheet, provider, ["005930", "000660", "035420"],
        include_live_quotes_for_candidates=False,
        progress_callback=lambda r, m: events.append((r, m)),
    )
    assert events
    assert events[0][0] == 0.0 and "1/3 단계" in events[0][1]
    assert any("2/3 단계" in m for _, m in events)
    assert any("3/3 단계" in m for _, m in events)
    assert events[-1] == (1.0, "스크리닝 완료")
    ratios = [r for r, _ in events]
    assert ratios == sorted(ratios)

    # Verify throttling suppresses rapid intermediate updates within the same stage
    fake_now = [10.0]
    rendered: list[tuple[float, str]] = []

    class _FakeBar:
        def progress(self, val: float, text: str = ""):
            rendered.append((val, text))

    throttled = rec_mod._make_throttled_progress(_FakeBar(), min_interval_sec=0.2, clock=lambda: fake_now[0])
    throttled(0.0, "1/3 단계 · 시작")
    fake_now[0] = 10.05
    throttled(0.10, "1/3 단계 · 무시됨")
    fake_now[0] = 10.10
    throttled(0.20, "1/3 단계 · 무시됨")
    fake_now[0] = 10.25
    throttled(0.30, "1/3 단계 · 0.2초 경과")
    fake_now[0] = 10.26
    throttled(0.55, "2/3 단계 · 단계 전환 즉시 반영")
    fake_now[0] = 10.27
    throttled(1.0, "스크리닝 완료")

    assert [t for _, t in rendered] == [
        "1/3 단계 · 시작",
        "1/3 단계 · 0.2초 경과",
        "2/3 단계 · 단계 전환 즉시 반영",
        "스크리닝 완료",
    ]


def test_screening_detail_chart_overlays_cup_and_handle_key_values(tmp_path: Path) -> None:
    from ui.components.screening_report import _extract_cup_pattern, build_screening_daily_chart

    ctx, sheet = _setup(tmp_path, "rep_cup")
    pre = [70000.0 + 30000.0 * (i / 19.0) for i in range(20)]
    cup = [
        98000.0, 95000.0, 92000.0, 89000.0, 86000.0, 84000.0, 82000.0, 81000.0,
        80000.0, 80000.0, 80500.0, 80000.0, 81000.0, 82000.0, 83000.0, 85000.0,
        87000.0, 89000.0, 91000.0, 93000.0, 95000.0, 96500.0, 97500.0, 98500.0,
        99000.0, 99500.0, 99800.0, 100000.0,
    ]
    handle = [98000.0, 96000.0, 94000.0, 95000.0, 97000.0, 99000.0]  # near_pivot (NO_SIGNAL)
    closes = pre + cup + handle
    # U-shaped cup volume: decline (1200) -> bottom dry-up (700) -> recovery expansion (1400)
    cup_vols = [1200] * 7 + [700] * 7 + [1400] * 14
    vols = [1000] * len(pre) + cup_vols + [800] * len(handle)
    # Business days only, like real daily data: the chart hides weekends via rangebreaks,
    # so a weekend-dated pattern point would be invisible while the test still passed.
    bdays = pd.bdate_range(start=date(2026, 9, 1), periods=len(closes))
    cup_df = pd.DataFrame(
        [
            {"date": d.strftime("%Y-%m-%d"), "open": c, "high": c, "low": c, "close": c, "volume": v}
            for d, c, v in zip(bdays, closes, vols)
        ]
    )

    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c"), kis_client=None, fdr_reader=lambda *a: cup_df
    )
    res = run_kr_screening(
        ctx, sheet, provider, ["005930"],
        include_live_quotes_for_candidates=False,
        selected_algo_ids=["kr_cup_and_handle"],
    )
    item = res["diagnostics"][0]
    assert item["algos"][0]["verdict"] == "NO_SIGNAL"
    pat = _extract_cup_pattern(item)
    assert pat is not None
    assert pat["pivot_price"] == 100000.0
    assert pat["p1_price"] == 100000.0
    assert pat["cup_low_price"] == 80000.0
    assert pat["handle_low_price"] == 94000.0

    fig = build_screening_daily_chart(cup_df, "KR", cup_pattern=pat)
    assert fig is not None
    cup_traces = [tr for tr in fig.data if getattr(tr, "name", "") == "컵앤핸들 패턴"]
    assert len(cup_traces) == 1
    labels = list(cup_traces[0].text)
    assert any("좌측고점" in lbl and "100,000" in lbl for lbl in labels)
    assert any("컵바닥" in lbl and "80,000" in lbl for lbl in labels)
    assert any("우측고점" in lbl and "100,000" in lbl for lbl in labels)
    assert any("핸들저점" in lbl and "94,000" in lbl for lbl in labels)

    ann_texts = [str(a.text) for a in (fig.layout.annotations or [])]
    assert any("피봇선" in t and "100,000" in t for t in ann_texts)
    assert any("목표가" in t for t in ann_texts)
    assert any("손절가" in t for t in ann_texts)

    # Every overlay point is a visible trading day inside the loaded candles
    cup_x = pd.to_datetime(list(cup_traces[0].x))
    assert all(x.weekday() < 5 for x in cup_x)
    assert cup_x.min() >= bdays[0] and cup_x.max() <= bdays[-1]

    # near_pivot: the handle zone still ends at the last bar, but no breakout date is claimed
    assert pat["status"] == "near_pivot"
    assert pat["handle_end_date"] == bdays[-1].strftime("%Y-%m-%d")
    assert pat["breakout_date"] is None

    # Target (120,000) sits a full cup depth above the bars (70,000~100,000): listed off-scale, axis not stretched
    assert pat["target_price"] == 120000.0
    assert any("목표가" in t and "차트 범위 밖" in t for t in ann_texts)
    y_lo, y_hi = fig.layout.yaxis.range
    assert y_hi < 110000.0 and y_lo > 60000.0
    hline_ys = [s.y0 for s in (fig.layout.shapes or []) if s.type == "line" and s.yref in ("y", "y domain") and s.y0 == s.y1]
    assert 120000.0 not in hline_ys

    # Chart cache shorter than the screening history: shapes/points are clipped to the loaded bars
    short_df = cup_df.tail(20).reset_index(drop=True)
    short_fig = build_screening_daily_chart(short_df, "KR", cup_pattern=pat)
    assert short_fig is not None
    first_short = pd.to_datetime(short_df["date"].iloc[0])
    for shape in short_fig.layout.shapes or []:
        if shape.type == "rect":
            assert pd.to_datetime(shape.x0) >= first_short
    for tr in short_fig.data:
        if getattr(tr, "name", "") == "컵앤핸들 패턴":
            assert pd.to_datetime(list(tr.x)).min() >= first_short


def test_load_symbol_ohlcv_on_demand_stitches_live_quote_when_session_open(tmp_path: Path) -> None:
    from datetime import datetime
    import threading
    import time

    from core.market_calendar import KST
    from ui.components.screening_report import _load_symbol_ohlcv_on_demand

    hist = _df([10000.0 + i * 100 for i in range(10)], start=date(2026, 12, 1))
    cache = SharedMarketCache(shared_dir=tmp_path / "c")
    cache.save_ohlcv("KR", "005930", hist)

    calls: list[str] = []

    class _FakeKIS:
        quote_timeout = 5.0
        timeout = 10.0

        def __init__(self, quote_result=None, *, delay: float = 0.0, raise_exc: Optional[Exception] = None):
            self.quote_result = quote_result
            self.delay = delay
            self.raise_exc = raise_exc

        def get_current_price(self, symbol: str, market: str = "KR"):
            calls.append(symbol)
            if self.delay > 0:
                time.sleep(self.delay)
            if self.raise_exc is not None:
                raise self.raise_exc
            return self.quote_result

    # 1. Real HybridMarketDataProvider during regular session (2026-12-16 10:00 KST) -> stitches full OHLCV ("intraday")
    kis_ok = _FakeKIS({"price": 11500.0, "open": 11000.0, "high": 11600.0, "low": 10900.0, "volume": 54321})
    provider = HybridMarketDataProvider(cache=cache, kis_client=kis_ok)
    loaded, mode = _load_symbol_ohlcv_on_demand(
        provider,
        "005930",
        "KR",
        {"symbol": "005930", "live": False, "last_date": "2026-12-10", "last_close": 10900.0},
        now=datetime(2026, 12, 16, 10, 0, tzinfo=KST),
    )
    assert mode == "intraday"
    assert calls == ["005930"]
    assert str(loaded["date"].iloc[-1])[:10] == "2026-12-16"
    assert float(loaded["open"].iloc[-1]) == 11000.0
    assert float(loaded["high"].iloc[-1]) == 11600.0
    assert float(loaded["low"].iloc[-1]) == 10900.0
    assert float(loaded["close"].iloc[-1]) == 11500.0
    assert float(loaded["volume"].iloc[-1]) == 54321.0

    # 2a. Post-close gap fill (16:00 KST) with volume > 0 -> stitches ("post_close")
    provider_post_ok = HybridMarketDataProvider(cache=cache, kis_client=_FakeKIS({"price": 11400.0, "volume": 12000}))
    loaded_post, mode_post = _load_symbol_ohlcv_on_demand(
        provider_post_ok,
        "005930",
        "KR",
        {"symbol": "005930", "live": False, "last_date": "2026-12-10", "last_close": 10900.0},
        now=datetime(2026, 12, 16, 16, 0, tzinfo=KST),
    )
    assert mode_post == "post_close"
    assert str(loaded_post["date"].iloc[-1])[:10] == "2026-12-16"

    # 2b. Post-close gap fill with volume == 0 (halted) -> skipped AND fallback must NOT re-attach a fake bar even if item.live=True
    provider_post_zero = HybridMarketDataProvider(cache=cache, kis_client=_FakeKIS({"price": 11400.0, "volume": 0}))
    loaded_zero, mode_zero = _load_symbol_ohlcv_on_demand(
        provider_post_zero,
        "005930",
        "KR",
        {"symbol": "005930", "live": True, "last_date": "2026-12-16", "last_close": 11400.0},
        now=datetime(2026, 12, 16, 16, 0, tzinfo=KST),
    )
    assert mode_zero == ""
    assert str(loaded_zero["date"].iloc[-1])[:10] == "2026-12-10"

    # 3. Weekend (Saturday 2026-12-19): 0 KIS API calls
    calls.clear()
    provider_wknd = HybridMarketDataProvider(cache=cache, kis_client=kis_ok)
    loaded_wknd, mode_wknd = _load_symbol_ohlcv_on_demand(
        provider_wknd,
        "005930",
        "KR",
        {"symbol": "005930", "live": False, "last_date": "2026-12-10", "last_close": 10900.0},
        now=datetime(2026, 12, 19, 10, 0, tzinfo=KST),
    )
    assert calls == []
    assert mode_wknd == ""
    assert str(loaded_wknd["date"].iloc[-1])[:10] == "2026-12-10"

    # 4. Quote returns None & item.live is True (newer date):
    #    within the opening 5 minutes (no volume required) -> falls back to item["last_close"]
    provider_none = HybridMarketDataProvider(cache=cache, kis_client=_FakeKIS(None))
    loaded_fb, mode_fb = _load_symbol_ohlcv_on_demand(
        provider_none,
        "005930",
        "KR",
        {"symbol": "005930", "live": True, "last_date": "2026-12-16", "last_close": 11200.0},
        now=datetime(2026, 12, 16, 9, 2, tzinfo=KST),
    )
    assert mode_fb == ""
    assert str(loaded_fb["date"].iloc[-1])[:10] == "2026-12-16"
    assert float(loaded_fb["close"].iloc[-1]) == 11200.0

    # 4b. Same at 10:00 (>= 5 min, volume required): the volume-less snapshot must not become a flat
    #     synthetic candle (halted stock + KIS failure/backoff), so the fallback is skipped
    loaded_fb10, mode_fb10 = _load_symbol_ohlcv_on_demand(
        provider_none,
        "005930",
        "KR",
        {"symbol": "005930", "live": True, "last_date": "2026-12-16", "last_close": 11200.0},
        now=datetime(2026, 12, 16, 10, 0, tzinfo=KST),
    )
    assert mode_fb10 == ""
    assert str(loaded_fb10["date"].iloc[-1])[:10] == "2026-12-10"

    # 5. Non-numeric last_close ("N/A") in fallback path must NOT raise ValueError
    loaded_bad, mode_bad = _load_symbol_ohlcv_on_demand(
        provider_none,
        "005930",
        "KR",
        {"symbol": "005930", "live": True, "last_date": "2026-12-16", "last_close": "N/A"},
        now=datetime(2026, 12, 16, 10, 0, tzinfo=KST),
    )
    assert mode_bad == ""
    assert str(loaded_bad["date"].iloc[-1])[:10] == "2026-12-10"

    # 6. Slow/blocked in-flight single-flight quote -> popup respects timeout without freezing 15s
    provider_slow = HybridMarketDataProvider(cache=cache, kis_client=kis_ok)
    blocker = threading.Event()
    provider_slow._inflight_quotes[("KR", "005930")] = blocker
    t0 = time.monotonic()
    loaded_to, mode_to = _load_symbol_ohlcv_on_demand(
        provider_slow,
        "005930",
        "KR",
        {"symbol": "005930", "live": False, "last_date": "2026-12-10", "last_close": 10900.0},
        now=datetime(2026, 12, 16, 10, 0, tzinfo=KST),
        quote_timeout_sec=0.15,
    )
    elapsed = time.monotonic() - t0
    blocker.set()
    assert mode_to == ""
    assert elapsed < 1.5
    assert str(loaded_to["date"].iloc[-1])[:10] == "2026-12-10"

    # 7a. Regular session right after open (09:00:05, < 5 min, volume == 0) -> allowed ("intraday")
    provider_open_zero = HybridMarketDataProvider(cache=cache, kis_client=_FakeKIS({"price": 10950.0, "volume": 0}))
    loaded_open, mode_open = _load_symbol_ohlcv_on_demand(
        provider_open_zero,
        "005930",
        "KR",
        {"symbol": "005930", "live": False, "last_date": "2026-12-10", "last_close": 10900.0},
        now=datetime(2026, 12, 16, 9, 0, 5, tzinfo=KST),
    )
    assert mode_open == "intraday"
    assert str(loaded_open["date"].iloc[-1])[:10] == "2026-12-16"

    # 7b. Halted/untraded stock at 10:00 KST (>= 5 min after open, volume == 0) -> rejected even if item.live=True
    provider_halted = HybridMarketDataProvider(cache=cache, kis_client=_FakeKIS({"price": 10900.0, "volume": 0}))
    loaded_halted, mode_halted = _load_symbol_ohlcv_on_demand(
        provider_halted,
        "005930",
        "KR",
        {"symbol": "005930", "live": True, "last_date": "2026-12-16", "last_close": 10900.0},
        now=datetime(2026, 12, 16, 10, 0, tzinfo=KST),
    )
    assert mode_halted == ""
    assert str(loaded_halted["date"].iloc[-1])[:10] == "2026-12-10"

    # 7c. Post-close when get_live_quote returns None (backoff/error) & item.live=True -> fallback skipped (no unverified closing bar)
    loaded_post_none, mode_post_none = _load_symbol_ohlcv_on_demand(
        provider_none,
        "005930",
        "KR",
        {"symbol": "005930", "live": True, "last_date": "2026-12-16", "last_close": 11200.0},
        now=datetime(2026, 12, 16, 16, 0, tzinfo=KST),
    )
    assert mode_post_none == ""
    assert str(loaded_post_none["date"].iloc[-1])[:10] == "2026-12-10"

    # 8. Stale OR same-date item.last_date -> fallback must NOT overwrite cached official close
    for stale_dt in ("2026-12-08", "2026-12-10"):
        loaded_older, mode_older = _load_symbol_ohlcv_on_demand(
            provider_none,
            "005930",
            "KR",
            {"symbol": "005930", "live": True, "last_date": stale_dt, "last_close": 10700.0},
            now=datetime(2026, 12, 16, 10, 0, tzinfo=KST),
        )
        assert mode_older == ""
        assert str(loaded_older["date"].iloc[-1])[:10] == "2026-12-10"
        assert float(loaded_older["close"].iloc[-1]) == 10900.0
        assert len(loaded_older) == len(hist)

    # 9. Price-only dashboard stitch (no "volume" key) at 10:00 KST stitches only with the explicit opt-in,
    #    while explicit volume=0 is rejected
    price_only = provider.stitch_live_quote_if_applicable(
        hist, {"price": 11300.0}, market="KR", now=datetime(2026, 12, 16, 10, 0, tzinfo=KST),
        allow_missing_volume=True,
    )
    assert str(price_only["date"].iloc[-1])[:10] == "2026-12-16"
    assert float(price_only["close"].iloc[-1]) == 11300.0
    # Default (runner / popup / get_daily_ohlcv rule): a missing volume key counts as 0 -> no synthetic bar
    price_only_strict = provider.stitch_live_quote_if_applicable(
        hist, {"price": 11300.0}, market="KR", now=datetime(2026, 12, 16, 10, 0, tzinfo=KST)
    )
    assert str(price_only_strict["date"].iloc[-1])[:10] == "2026-12-10"

    explicit_zero = provider.stitch_live_quote_if_applicable(
        hist, {"price": 11300.0, "volume": 0}, market="KR", now=datetime(2026, 12, 16, 10, 0, tzinfo=KST)
    )
    assert str(explicit_zero["date"].iloc[-1])[:10] == "2026-12-10"


