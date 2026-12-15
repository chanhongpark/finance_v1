"""Tests for Sheets batch init/read, KIS Session reuse & exchange cache, and parallel quote fetching."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

from core.context import UserContext, UserCredentials
from core.data.cache_store import SharedMarketCache
from core.data.market_data_provider import HybridMarketDataProvider
from core.execution.runner import run_kr_screening
from core.kis.client import KISClient
from core.sheets.schema import SHEET_SCHEMAS
from core.sheets.user_sheet_manager import GSpreadBackend, InMemorySheetBackend, UserSheetManager


class _FakeWorksheet:
    def __init__(self, title: str, values: List[List[Any]]) -> None:
        self.title = title
        self.values = values
        self.updates: List[Any] = []
        self.row_values_calls = 0

    def row_values(self, row: int) -> List[Any]:
        self.row_values_calls += 1
        return list(self.values[row - 1]) if len(self.values) >= row else []

    def update(self, range_name: str, values: List[List[Any]], **_kwargs: Any) -> None:
        self.updates.append((range_name, values))
        if range_name == "A1" and values:
            if self.values:
                self.values[0] = list(values[0])
            else:
                self.values = [list(values[0])]


class _FakeSpreadsheet:
    def __init__(self, tabs: Dict[str, List[List[Any]]]) -> None:
        self._tabs = {name: _FakeWorksheet(name, rows) for name, rows in tabs.items()}
        self.worksheets_calls = 0
        self.batch_get_calls: List[List[str]] = []
        self.add_worksheet_calls: List[str] = []

    def worksheets(self) -> List[_FakeWorksheet]:
        self.worksheets_calls += 1
        return list(self._tabs.values())

    def worksheet(self, title: str) -> _FakeWorksheet:
        return self._tabs[title]

    def add_worksheet(self, title: str, rows: int = 1000, cols: int = 10) -> _FakeWorksheet:
        self.add_worksheet_calls.append(title)
        ws = _FakeWorksheet(title, [])
        self._tabs[title] = ws
        return ws

    def values_batch_get(self, ranges: List[str], **_kwargs: Any) -> Dict[str, Any]:
        self.batch_get_calls.append(list(ranges))
        value_ranges = []
        for rng in ranges:
            tab = rng.split("!")[0].strip("'")
            ws = self._tabs[tab]
            if "!1:1" in rng:
                vals = [ws.values[0]] if ws.values else []
            else:
                vals = ws.values
            value_ranges.append({"range": rng, "values": vals})
        return {"valueRanges": value_ranges}


def _make_fake_gspread_backend(tabs: Dict[str, List[List[Any]]]) -> tuple[GSpreadBackend, _FakeSpreadsheet]:
    backend = GSpreadBackend.__new__(GSpreadBackend)
    fake_ss = _FakeSpreadsheet(tabs)
    backend._spreadsheet = fake_ss
    backend._ws_cache = {}
    backend._headers_cache = {}
    return backend, fake_ss


def test_gspread_ensure_worksheets_batch_uses_two_api_calls() -> None:
    tabs = {name: [list(headers)] for name, headers in SHEET_SCHEMAS.items()}
    backend, fake_ss = _make_fake_gspread_backend(tabs)

    backend.ensure_worksheets_batch(SHEET_SCHEMAS)

    assert fake_ss.worksheets_calls == 1
    assert len(fake_ss.batch_get_calls) == 1
    assert len(fake_ss.batch_get_calls[0]) == len(SHEET_SCHEMAS)
    assert fake_ss.add_worksheet_calls == []
    assert set(backend._ws_cache.keys()) == set(SHEET_SCHEMAS.keys())


def test_gspread_read_records_batch_preserves_leading_zeros_and_skips_blank_rows() -> None:
    tabs = {
        "Lots": [
            ["lot_id", "symbol", "qty"],
            ["lot_1", "005930", "10"],
            ["", "", ""],
            ["lot_2", "000660"],  # short row
        ],
        "Settings": [
            ["key", "value", "updated_at"],
            ["schema_version", "1.1.0", "2026-01-01T00:00:00Z"],
        ],
    }
    backend, fake_ss = _make_fake_gspread_backend(tabs)

    result = backend.read_records_batch(["Lots", "Settings", "Lots"])

    assert len(fake_ss.batch_get_calls) == 1
    assert fake_ss.batch_get_calls[0] == ["'Lots'", "'Settings'"]
    assert result["Lots"] == [
        {"lot_id": "lot_1", "symbol": "005930", "qty": "10"},
        {"lot_id": "lot_2", "symbol": "000660", "qty": ""},
    ]
    assert result["Settings"] == [{"key": "schema_version", "value": "1.1.0", "updated_at": "2026-01-01T00:00:00Z"}]


def test_user_sheet_manager_prefetch_warms_cache_in_one_batch_call(tmp_path: Path) -> None:
    tabs = {name: [list(headers)] for name, headers in SHEET_SCHEMAS.items()}
    tabs["Settings"].append(["schema_version", "1.1.0", "2026-01-01T00:00:00Z"])
    backend, fake_ss = _make_fake_gspread_backend(tabs)
    ctx = UserContext("u1", UserCredentials(), "sheet_1", base_data_dir=tmp_path / "data")

    mgr = UserSheetManager(ctx, backend=backend)
    # 1 batch_get for headers + 1 batch_get for PendingOrders & Settings in ensure_schema
    assert len(fake_ss.batch_get_calls) == 2

    # Prefetching dashboard tabs should only fetch the 3 uncached tabs (Lots, Fills, Algorithms) in 1 batch call
    mgr.prefetch_tabs(("Settings", "PendingOrders", "Lots", "Fills", "Algorithms"))
    assert len(fake_ss.batch_get_calls) == 3
    assert fake_ss.batch_get_calls[-1] == ["'Lots'", "'Fills'", "'Algorithms'"]

    # Subsequent reads hit cache (0 additional batch_get calls)
    mgr.load_lots()
    mgr.load_fills()
    mgr.load_algorithm_configs()
    mgr.load_pending_orders()
    mgr.load_user_settings()
    assert len(fake_ss.batch_get_calls) == 3


def test_kis_client_rate_limits_and_persistent_us_exchange_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_ctx = UserContext("u_mock", UserCredentials(kis_app_key="K", kis_app_secret="S", is_mock=True), "s1", base_data_dir=tmp_path / "data")
    live_ctx = UserContext("u_live", UserCredentials(kis_app_key="K", kis_app_secret="S", is_mock=False), "s2", base_data_dir=tmp_path / "data")

    mock_client = KISClient(mock_ctx)
    live_client = KISClient(live_ctx)
    assert mock_client.rate_limiter.min_interval == pytest.approx(0.5)    # 2.0 req/s
    assert live_client.rate_limiter.min_interval == pytest.approx(0.125)  # 8.0 req/s

    # Two KISClient instances sharing the same (app_key, is_mock) share one rate limiter
    live_client_dup = KISClient(live_ctx)
    assert live_client_dup.rate_limiter is live_client.rate_limiter
    assert mock_client.rate_limiter is not live_client.rate_limiter

    # First client discovers SPY is on AMS after trying NAS -> NYS -> AMS
    live_client._access_token = "tok"
    from datetime import datetime, timedelta, timezone
    live_client._token_expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    live_client.rate_limiter.min_interval = 0.0

    calls_first: List[str] = []

    class _Resp:
        def __init__(self, payload: Dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            pass

        def json(self) -> Dict[str, Any]:
            return self._payload

    def fake_get(_url: str, params: Dict[str, Any], **_kwargs: Any) -> _Resp:
        excd = params["EXCD"]
        calls_first.append(excd)
        if excd == "AMS":
            return _Resp({"output": {"last": "500.25", "base": "498.00"}})
        return _Resp({"output": {"last": ""}})

    monkeypatch.setattr(live_client._session, "get", fake_get)
    q1 = live_client.get_current_price("SPY", market="US")
    assert q1 is not None and q1["exchange"] == "AMS"
    assert calls_first == ["NAS", "NYS", "AMS"]

    # Second fresh KISClient instance loads persisted exchange cache -> only 1 call (AMS)
    live_client_2 = KISClient(live_ctx, calls_per_second=100.0)
    live_client_2._access_token = "tok"
    live_client_2._token_expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    calls_second: List[str] = []

    def fake_get_2(_url: str, params: Dict[str, Any], **_kwargs: Any) -> _Resp:
        calls_second.append(params["EXCD"])
        return _Resp({"output": {"last": "501.00", "base": "498.00"}})

    monkeypatch.setattr(live_client_2._session, "get", fake_get_2)
    q2 = live_client_2.get_current_price("SPY", market="US")
    assert q2 is not None and q2["exchange"] == "AMS"
    assert calls_second == ["AMS"]


def test_kis_client_token_lock_prevents_concurrent_issuance(tmp_path: Path) -> None:
    ctx = UserContext("u_tok", UserCredentials(kis_app_key="K", kis_app_secret="S", is_mock=True), "s1", base_data_dir=tmp_path / "data")
    post_count = 0
    post_lock = threading.Lock()

    class _TokResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> Dict[str, Any]:
            return {"access_token": "shared_tok", "expires_in": 3600}

    class _FakeSession:
        def post(self, *_args: Any, **_kwargs: Any) -> _TokResp:
            nonlocal post_count
            time.sleep(0.05)
            with post_lock:
                post_count += 1
            return _TokResp()

    client = KISClient(ctx, calls_per_second=100.0, session=_FakeSession())  # type: ignore[arg-type]

    results: List[str] = []
    threads = [threading.Thread(target=lambda: results.append(client.get_access_token())) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == ["shared_tok"] * 5
    assert post_count == 1


def test_runner_stage2_parallel_quotes_emit_progress_on_main_thread(tmp_path: Path) -> None:
    ctx = UserContext("u_par", UserCredentials(), "s_par", base_data_dir=tmp_path / "data")
    sheet = UserSheetManager(ctx, backend=InMemorySheetBackend("s_par"))

    dates = pd.date_range("2025-01-01", periods=30, freq="B")
    base_df = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": [100.0] * 30,
            "high": [105.0] * 30,
            "low": [95.0] * 30,
            "close": [100.0] * 30,
            "volume": [1000] * 30,
        }
    )

    class _FakeKIS:
        def get_current_price(self, symbol: str, market: str = "KR") -> Dict[str, Any]:
            time.sleep(0.01)
            return {"symbol": symbol, "price": 110.0, "open": 100.0, "high": 112.0, "low": 99.0, "volume": 2000}

    provider = HybridMarketDataProvider(kis_client=_FakeKIS(), cache=SharedMarketCache(tmp_path / "shared_cache"))
    provider.get_batch_daily_ohlcv = lambda syms, market="KR", progress_callback=None: {s: base_df.copy() for s in syms}  # type: ignore[method-assign]

    main_tid = threading.get_ident()
    callback_tids: List[int] = []

    res = run_kr_screening(
        ctx=ctx,
        sheet_manager=sheet,
        data_provider=provider,
        universe_symbols=["005930", "000660", "035420"],
        include_live_quotes_for_candidates=True,
        selected_algo_ids=["kr_monthly_trend"],
        progress_callback=lambda _r, _m: callback_tids.append(threading.get_ident()),
    )

    assert "diagnostics" in res
    assert callback_tids and all(tid == main_tid for tid in callback_tids)


def test_duplicate_header_raises_and_ledger_ttl_is_shorter(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Duplicate header"):
        GSpreadBackend._values_matrix_to_records([["lot_id", "note", "note"], ["1", "a", "b"]], tab_name="Lots")

    ctx = UserContext("u_ttl", UserCredentials(), "s_ttl", base_data_dir=tmp_path / "data")
    mgr = UserSheetManager(ctx, backend=InMemorySheetBackend("s_ttl"), cache_ttl_seconds=180.0, ledger_cache_ttl_seconds=45.0)
    assert mgr._ttl_for_tab("Lots") == 45.0
    assert mgr._ttl_for_tab("Fills") == 45.0
    assert mgr._ttl_for_tab("PendingOrders") == 45.0
    assert mgr._ttl_for_tab("Settings") == 180.0
    assert mgr._ttl_for_tab("Algorithms") == 180.0


def test_reserved_shared_user_id_is_blocked() -> None:
    from core.context import sanitize_user_id

    for windows in (True, False):
        for bad in ("shared", "SHARED", " Shared ", "shared."):
            with pytest.raises(ValueError, match="reserved"):
                sanitize_user_id(bad, windows=windows)
        with pytest.raises(ValueError):
            sanitize_user_id("shared..", windows=windows)


def test_user_id_windows_normalization_keeps_users_distinct_and_logged_in() -> None:
    from core.context import sanitize_user_id

    # Windows: NTFS strips trailing dots, so map them to '_' instead of aliasing another user's folder
    assert sanitize_user_id("trader.", windows=True) == "trader_"
    assert sanitize_user_id("trader", windows=True) == "trader"
    assert sanitize_user_id("trader.", windows=True) != sanitize_user_id("trader", windows=True)

    # Windows: device-name stems are prefixed (mapped, never rejected)
    assert sanitize_user_id("nul", windows=True) == "_nul"
    assert sanitize_user_id("CON", windows=True) == "_CON"
    assert sanitize_user_id("aux.txt", windows=True) == "_aux.txt"
    assert sanitize_user_id("con.kim@gmail.com", windows=True) == "_con.kim_gmail.com"
    assert sanitize_user_id("LPT9", windows=True) == "_LPT9"
    assert sanitize_user_id("console", windows=True) == "console"

    # POSIX: existing directory names are unchanged (no lockout, no migration needed)
    assert sanitize_user_id("trader.", windows=False) == "trader."
    assert sanitize_user_id("aux.lee@company.com", windows=False) == "aux.lee_company.com"
    assert sanitize_user_id("nul", windows=False) == "nul"


def test_read_records_batch_isolates_malformed_and_omitted_tabs() -> None:
    tabs = {
        "Lots": [["lot_id", "symbol"], ["lot_1", "005930"]],
        "Algorithms": [["algo_id", "note", "note"], ["a1", "x", "y"]],
    }
    backend, fake_ss = _make_fake_gspread_backend(tabs)
    res = backend.read_records_batch(["Lots", "Algorithms"])
    assert "Lots" in res and res["Lots"] == [{"lot_id": "lot_1", "symbol": "005930"}]
    assert "Algorithms" not in res

    # If valueRanges is shorter than requested tabs, omitted tabs must NOT be cached as []
    fake_ss.values_batch_get = lambda ranges, **_kw: {"valueRanges": [{"values": tabs["Lots"]}]}  # type: ignore[method-assign]
    res_short = backend.read_records_batch(["Lots", "Settings"])
    assert "Lots" in res_short
    assert "Settings" not in res_short


def test_live_quote_single_flight_deduplicates_and_rejects_expired_cache_on_failure(tmp_path: Path) -> None:
    call_count = 0
    call_lock = threading.Lock()

    class _SlowKIS:
        def get_current_price(self, symbol: str, market: str = "KR") -> Dict[str, Any]:
            nonlocal call_count
            time.sleep(0.05)
            with call_lock:
                call_count += 1
            return {"symbol": symbol, "price": 75000.0}

    provider = HybridMarketDataProvider(kis_client=_SlowKIS(), cache=SharedMarketCache(tmp_path / "shared_cache"))
    results: List[Any] = []
    threads = [threading.Thread(target=lambda: results.append(provider.get_live_quote("005930", "KR"))) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert call_count == 1
    assert len(results) == 5 and all(r and r["price"] == 75000.0 for r in results)

    # When a stale cache entry exists and the leader fetch fails, waiting threads must get None (not stale data)
    class _FailKIS:
        def get_current_price(self, symbol: str, market: str = "KR") -> None:
            time.sleep(0.05)
            return None

    provider_fail = HybridMarketDataProvider(kis_client=_FailKIS(), cache=SharedMarketCache(tmp_path / "shared_cache"), quote_ttl_seconds=30.0)
    provider_fail._quote_cache[("KR", "005930")] = (time.monotonic() - 600.0, {"symbol": "005930", "price": 10000.0})
    fail_results: List[Any] = []
    t_fail = [threading.Thread(target=lambda: fail_results.append(provider_fail.get_live_quote("005930", "KR"))) for _ in range(3)]
    for t in t_fail:
        t.start()
    for t in t_fail:
        t.join()
    assert fail_results == [None, None, None]


def test_kr_closed_market_bucket_separates_mid_gap_from_post_close() -> None:
    import importlib
    from datetime import datetime
    from zoneinfo import ZoneInfo

    dash = importlib.import_module("ui.pages.1_dashboard")
    kst = ZoneInfo("Asia/Seoul")

    b_pre = dash._closed_market_bucket("KR", now_dt=datetime(2026, 12, 15, 8, 30, tzinfo=kst))
    b_gap = dash._closed_market_bucket("KR", now_dt=datetime(2026, 12, 15, 15, 35, tzinfo=kst))
    b_post = dash._closed_market_bucket("KR", now_dt=datetime(2026, 12, 15, 20, 30, tzinfo=kst))

    assert b_pre == "2026-12-15_pre"
    assert b_gap == "2026-12-15_mid_gap"
    assert b_post == "2026-12-15_post"
    assert len({b_pre, b_gap, b_post}) == 3


def test_ensure_worksheets_batch_never_overwrites_header_omitted_from_short_response() -> None:
    custom_lots_header = list(SHEET_SCHEMAS["Lots"]) + ["my_custom_col"]
    tabs = {name: [list(headers)] for name, headers in SHEET_SCHEMAS.items()}
    tabs["Lots"] = [custom_lots_header, ["lot_1"]]
    backend, fake_ss = _make_fake_gspread_backend(tabs)
    # Batch header response omits every tab after the first one
    real_batch_get = fake_ss.values_batch_get
    fake_ss.values_batch_get = lambda ranges, **kw: {"valueRanges": real_batch_get(ranges, **kw)["valueRanges"][:1]}  # type: ignore[method-assign]

    backend.ensure_worksheets_batch(SHEET_SCHEMAS)

    lots_ws = fake_ss._tabs["Lots"]
    assert lots_ws.row_values_calls == 1  # fell back to an individual header read
    assert lots_ws.updates == []  # real header (with the custom column) was not overwritten
    assert lots_ws.values[0] == custom_lots_header
    assert backend._headers_cache["Lots"] == custom_lots_header


def test_quota_error_serves_cached_display_reads_without_new_api_calls(tmp_path: Path) -> None:
    from core.sheets.user_sheet_manager import SheetQuotaError

    ctx = UserContext("u_quota", UserCredentials(), "s_quota", base_data_dir=tmp_path / "data")
    backend = InMemorySheetBackend("s_quota")
    mgr = UserSheetManager(ctx, backend=backend, cache_ttl_seconds=0.0, ledger_cache_ttl_seconds=0.0)
    tabs = ("Settings", "PendingOrders", "Lots", "Fills", "Algorithms")
    mgr.prefetch_tabs(tabs)
    assert mgr.has_cached_tabs(tabs)

    calls = {"batch": 0, "single": 0}

    def _quota_batch(_tabs):
        calls["batch"] += 1
        raise SheetQuotaError("429")

    def _quota_single(_tab):
        calls["single"] += 1
        raise SheetQuotaError("429")

    backend.read_records_batch = _quota_batch  # type: ignore[method-assign]
    backend.read_records = _quota_single  # type: ignore[method-assign]

    with pytest.raises(SheetQuotaError):
        mgr.prefetch_tabs(tabs)
    assert mgr.in_quota_backoff
    assert calls["batch"] == 1

    # Expired cache entries are served during the cooldown with zero extra API calls
    assert mgr.load_lots() == []
    assert isinstance(mgr.load_user_settings().global_hard_stop_loss_pct, float)
    with pytest.raises(SheetQuotaError):
        mgr.prefetch_tabs(tabs)
    assert calls == {"batch": 1, "single": 0}

    # Read-modify-write paths (use_cache=False) still hit the API and raise instead of using stale data
    with pytest.raises(SheetQuotaError):
        mgr.load_raw_settings(use_cache=False)
    assert calls["single"] == 1


def test_inflight_quote_waiter_outlasts_rate_limited_owner(tmp_path: Path) -> None:
    started = threading.Event()

    class _SlowKis:
        quote_timeout = 0.05
        timeout = 0.05

        class rate_limiter:  # noqa: N801 - mimics AccountRateLimiter attribute
            min_interval = 0.1

        def get_current_price(self, symbol: str, market: str = "KR"):
            started.set()
            time.sleep(1.5)  # longer than the HTTP timeouts alone would allow
            return {"price": 70000.0}

    provider = HybridMarketDataProvider(cache=SharedMarketCache(tmp_path / "shared"), kis_client=_SlowKis())
    assert provider._inflight_wait_budget_seconds() >= 15.0

    results: Dict[str, Any] = {}
    owner = threading.Thread(target=lambda: results.__setitem__("owner", provider.get_live_quote("005930", "KR")))
    owner.start()
    started.wait(2.0)
    results["waiter"] = provider.get_live_quote("005930", "KR")
    owner.join()

    assert results["owner"]["price"] == 70000.0
    assert results["waiter"] is not None and results["waiter"]["price"] == 70000.0
