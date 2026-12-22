"""Tests for multi-select screening algorithm selection and per-user persistence."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
from core.data.cache_store import SharedMarketCache
from core.data.fundamentals import FundamentalSnapshot
from core.data.market_data_provider import HybridMarketDataProvider
from core.execution.runner import run_kr_screening, run_us_screening
from core.ledger.models import Lot, LotStatus
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager

THREE_UP_OK = FundamentalSnapshot(
    symbol="005930",
    fiscal_year=2025,
    revenue=3.0,
    prev_revenue=2.0,
    op_income=2.0,
    prev_op_income=1.0,
    net_income=1.0,
    prev_net_income=0.5,
    dps=2.0,
    prev_dps=1.0,
)


def _df(prices, start=date(2026, 9, 1)) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": (start + timedelta(days=i)).strftime("%Y-%m-%d"),
                "open": p,
                "high": p + 50,
                "low": p - 50,
                "close": p,
                "volume": 1000,
            }
            for i, p in enumerate(prices)
        ]
    )


def _setup(tmp_path: Path, user_id: str) -> tuple[UserContext, UserSheetManager]:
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
    def get_snapshot(self, symbol: str):
        return THREE_UP_OK


def test_save_algorithm_enabled_states_preserves_params_and_isolates_users(tmp_path: Path) -> None:
    _, sheet_a = _setup(tmp_path, "user_a")
    _, sheet_b = _setup(tmp_path, "user_b")

    # User A has custom params on kr_fujimoto_126
    sheet_a.save_algorithm_config("kr_fujimoto_126", enabled=True, params={"rsi_threshold": 28})
    sheet_a.save_algorithm_enabled_states(
        {
            "kr_fujimoto_126": False,
            "kr_cup_and_handle": True,
            "kr_monthly_trend": False,
        }
    )

    # User B chooses a completely different combination
    sheet_b.save_algorithm_enabled_states(
        {
            "kr_fujimoto_126": True,
            "kr_cup_and_handle": False,
            "kr_monthly_trend": True,
        }
    )

    cfg_a = sheet_a.load_algorithm_configs(use_cache=False)
    cfg_b = sheet_b.load_algorithm_configs(use_cache=False)

    assert cfg_a["kr_fujimoto_126"]["enabled"] is False
    assert cfg_a["kr_fujimoto_126"]["params"] == {"rsi_threshold": 28}
    assert cfg_a["kr_cup_and_handle"]["enabled"] is True
    assert cfg_a["kr_monthly_trend"]["enabled"] is False

    assert cfg_b["kr_fujimoto_126"]["enabled"] is True
    assert cfg_b["kr_cup_and_handle"]["enabled"] is False
    assert cfg_b["kr_monthly_trend"]["enabled"] is True


def test_kr_screening_runs_only_selected_algorithms_and_skips_fundamentals_note_when_fujimoto_unselected(tmp_path: Path) -> None:
    ctx, sheet = _setup(tmp_path, "kr_sel")
    rebound = _df([10000 - i * 250 for i in range(28)] + [3000, 3400])

    # Without a fundamental_provider: when Fujimoto is NOT selected, no fundamentals warning is emitted
    provider_no_fund = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c1"),
        kis_client=None,
        fdr_reader=lambda *a: rebound,
        fundamental_provider=None,
    )
    res_subset = run_kr_screening(
        ctx,
        sheet,
        provider_no_fund,
        ["005930"],
        include_live_quotes_for_candidates=False,
        selected_algo_ids=["kr_monthly_trend", "kr_cup_and_handle"],
    )
    assert set(res_subset["selected_algo_ids"]) == {"kr_monthly_trend", "kr_cup_and_handle"}
    assert not res_subset.get("notes")
    diag_algos = {r["algo_id"] for r in res_subset["diagnostics"][0]["algos"]}
    assert diag_algos == {"kr_monthly_trend", "kr_cup_and_handle"}
    assert all(sig.algo_id != "kr_fujimoto_126" for sig in res_subset["buy"])

    # Selecting only kr_fujimoto_126 with a fundamentals stub returns only Fujimoto buy signal & diagnostics
    provider_with_fund = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c2"),
        kis_client=None,
        fdr_reader=lambda *a: rebound,
        fundamental_provider=_StubFund(),
    )
    res_fuj = run_kr_screening(
        ctx,
        sheet,
        provider_with_fund,
        ["005930"],
        include_live_quotes_for_candidates=False,
        selected_algo_ids=["kr_fujimoto_126"],
    )
    assert res_fuj["selected_algo_ids"] == ["kr_fujimoto_126"]
    assert len(res_fuj["buy"]) == 1
    assert res_fuj["buy"][0].algo_id == "kr_fujimoto_126"
    assert [r["algo_id"] for r in res_fuj["diagnostics"][0]["algos"]] == ["kr_fujimoto_126"]


def test_us_screening_runs_only_selected_algorithms(tmp_path: Path) -> None:
    ctx, sheet = _setup(tmp_path, "us_sel")
    rebound = _df([100.0 - i * 2.5 for i in range(28)] + [30.0, 34.5])
    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c_us"),
        kis_client=None,
        fdr_reader=lambda *a: rebound,
    )

    res_fuj = run_us_screening(
        ctx,
        sheet,
        provider,
        ["MSFT"],
        include_live_quotes_for_candidates=False,
        selected_algo_ids=["us_fujimoto_126"],
    )
    assert res_fuj["selected_algo_ids"] == ["us_fujimoto_126"]
    assert len(res_fuj["buy"]) == 1 and res_fuj["buy"][0].algo_id == "us_fujimoto_126"
    assert [r["algo_id"] for r in res_fuj["diagnostics"][0]["algos"]] == ["us_fujimoto_126"]

    res_mt = run_us_screening(
        ctx,
        sheet,
        provider,
        ["MSFT"],
        include_live_quotes_for_candidates=False,
        selected_algo_ids=["us_monthly_trend"],
    )
    assert res_mt["selected_algo_ids"] == ["us_monthly_trend"]
    assert res_mt["buy"] == []
    assert [r["algo_id"] for r in res_mt["diagnostics"][0]["algos"]] == ["us_monthly_trend"]


def test_unselected_buy_algorithm_still_evaluates_open_lot_exits(tmp_path: Path) -> None:
    ctx, sheet = _setup(tmp_path, "exit_safe")
    # Open lot under kr_fujimoto_126 bought at 10,000, current price 5,000 (-50% -> triggers hard stop-loss)
    sheet.upsert_lots(
        [
            Lot(
                lot_id="LOT-FUJ-1",
                symbol="005930",
                market="KR",
                algo_id="kr_fujimoto_126",
                algo_version="1.0.0",
                buy_date="2026-09-01",
                qty=10,
                avg_price=10000.0,
                status=LotStatus.OPEN,
            )
        ]
    )
    dropped = _df([5000.0] * 40)
    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c_exit"),
        kis_client=None,
        fdr_reader=lambda *a: dropped,
    )

    # Buy screening selects ONLY kr_monthly_trend (kr_fujimoto_126 is unchecked)
    res = run_kr_screening(
        ctx,
        sheet,
        provider,
        ["005930"],
        include_live_quotes_for_candidates=False,
        selected_algo_ids=["kr_monthly_trend"],
    )
    assert res["selected_algo_ids"] == ["kr_monthly_trend"]
    assert len(res["sell"]) == 1
    assert res["sell"][0].symbol == "005930"
    assert res["sell"][0].lot_id == "LOT-FUJ-1"


def test_recommendations_page_checkbox_persists_per_user_and_blocks_empty_selection(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    from core.notifier.telegram import TelegramNotifier
    from ui.auth import AppServices

    ctx_a, sheet_a = _setup(tmp_path, "ui_user_a")
    ctx_b, sheet_b = _setup(tmp_path, "ui_user_b")

    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c_ui"),
        kis_client=None,
        fdr_reader=lambda *a: _df([10000.0] * 40),
        fdr_listing_fn=lambda *a: pd.DataFrame(),
    )
    services_a = AppServices(ctx=ctx_a, sheet=sheet_a, kis=None, data_provider=provider, notifier=TelegramNotifier("", ""))
    services_b = AppServices(ctx=ctx_b, sheet=sheet_b, kis=None, data_provider=provider, notifier=TelegramNotifier("", ""))

    def _run_kr_tab(services: AppServices) -> AppTest:
        def _app():
            import streamlit as st
            from ui.pages import __name__ as _pkg  # noqa: F401
            import importlib

            rec_mod = importlib.import_module("ui.pages.2_recommendations")
            rec_mod._render_kr_screening_tab(st.session_state["_test_services"])

        at = AppTest.from_function(_app)
        at.session_state["_test_services"] = services
        return at.run()

    # 1. User A starts with all 4 KR algorithms checked by default
    at_a = _run_kr_tab(services_a)
    assert not at_a.exception
    assert len(at_a.checkbox) == 4
    assert all(cb.value is True for cb in at_a.checkbox)

    # 2. User A unchecks the first algorithm -> immediately persisted to User A's personal Sheet
    at_a.checkbox[0].set_value(False).run()
    assert not at_a.exception
    cfg_a = sheet_a.load_algorithm_configs(use_cache=False)
    assert sum(1 for v in cfg_a.values() if v["enabled"]) == 3
    assert sum(1 for v in cfg_a.values() if not v["enabled"]) == 1

    # 3. Fresh session for User A restores the 3-selected state
    at_a_reloaded = _run_kr_tab(services_a)
    assert not at_a_reloaded.exception
    assert [cb.value for cb in at_a_reloaded.checkbox] == [False, True, True, True]

    # 4. User B's session is completely isolated (still all 4 checked)
    at_b = _run_kr_tab(services_b)
    assert not at_b.exception
    assert [cb.value for cb in at_b.checkbox] == [True, True, True, True]

    # 5. Unchecking all 4 for User A shows warning and disables Run button
    at_a_reloaded.checkbox[1].set_value(False).run()
    at_a_reloaded.checkbox[2].set_value(False).run()
    at_a_reloaded.checkbox[3].set_value(False).run()
    assert not at_a_reloaded.exception
    assert any("1개 이상 선택" in w.value for w in at_a_reloaded.warning)
    run_btn = next(b for b in at_a_reloaded.button if "스크리닝 실행" in b.label)
    assert run_btn.disabled is True

    # 6. Watchlist can STILL be saved even when all 3 algorithms are unchecked (review #1)
    at_a_reloaded.text_input[0].set_value("005930,000660").run()
    save_btn = next(b for b in at_a_reloaded.button if "저장" in b.label)
    save_btn.click().run()
    assert not at_a_reloaded.exception
    assert sheet_a.load_raw_settings(use_cache=False).get("kr_watchlist") == "005930,000660"
    assert any("종목(2개)" in s.value for s in at_a_reloaded.success)
    assert any("알고리즘 설정은 저장하지 않았습니다" in w.value for w in at_a_reloaded.warning)


def test_checkbox_autosave_sheet_error_does_not_crash_tab(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    from core.notifier.telegram import TelegramNotifier
    from core.sheets.user_sheet_manager import SheetQuotaError
    from ui.auth import AppServices

    ctx, sheet = _setup(tmp_path, "ui_quota_err")
    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c_err"),
        kis_client=None,
        fdr_reader=lambda *a: _df([10000.0] * 40),
        fdr_listing_fn=lambda *a: pd.DataFrame(),
    )
    services = AppServices(ctx=ctx, sheet=sheet, kis=None, data_provider=provider, notifier=TelegramNotifier("", ""))

    calls = {"n": 0}

    def _boom(_enabled_map):
        calls["n"] += 1
        raise SheetQuotaError("429 quota exceeded")

    monkeypatch.setattr(sheet, "save_algorithm_enabled_states", _boom)

    def _app():
        import importlib
        import streamlit as st

        rec_mod = importlib.import_module("ui.pages.2_recommendations")
        rec_mod._render_kr_screening_tab(st.session_state["_test_services"])

    at = AppTest.from_function(_app)
    at.session_state["_test_services"] = services
    at.run()
    assert not at.exception

    # Toggling a checkbox triggers auto-save -> quota error is caught and shown via st.error, tab still renders
    at.checkbox[0].set_value(False).run()
    assert not at.exception
    assert any("저장하지 못했습니다" in e.value for e in at.error)
    assert len(at.text_input) == 1
    assert len(at.button) == 2
    assert calls["n"] == 1

    # Later reruns with the same (failed) selection do NOT retry the Sheet write (review #1)
    at.text_input[0].set_value("005930").run()
    assert not at.exception
    assert calls["n"] == 1
    assert not at.error

    # Run click must not save the algorithm selection a second time (review #2, #7)
    run_btn = next(b for b in at.button if "실행" in b.label)
    run_btn.click().run()
    assert not at.exception
    assert calls["n"] == 1

    # Explicit save button retries once
    save_btn = next(b for b in at.button if "저장" in b.label)
    save_btn.click().run()
    assert not at.exception
    assert calls["n"] == 2
    assert sum("저장하지 못했습니다" in e.value for e in at.error) == 1


def test_toggle_then_run_saves_once_and_watchlist_error_does_not_crash(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    from core.notifier.telegram import TelegramNotifier
    from core.sheets.user_sheet_manager import SheetQuotaError
    from ui.auth import AppServices

    ctx, sheet = _setup(tmp_path, "ui_once")
    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c_once"),
        kis_client=None,
        fdr_reader=lambda *a: _df([10000.0] * 40),
        fdr_listing_fn=lambda *a: pd.DataFrame(),
    )
    services = AppServices(ctx=ctx, sheet=sheet, kis=None, data_provider=provider, notifier=TelegramNotifier("", ""))

    calls = {"n": 0}
    real_save = sheet.save_algorithm_enabled_states

    def _count(enabled_map):
        calls["n"] += 1
        return real_save(enabled_map)

    def _boom_setting(*_a, **_k):
        raise SheetQuotaError("429 quota exceeded")

    monkeypatch.setattr(sheet, "save_algorithm_enabled_states", _count)
    monkeypatch.setattr(sheet, "save_setting", _boom_setting)

    def _app():
        import importlib
        import streamlit as st

        rec_mod = importlib.import_module("ui.pages.2_recommendations")
        rec_mod._render_kr_screening_tab(st.session_state["_test_services"])

    at = AppTest.from_function(_app, default_timeout=60)
    at.session_state["_test_services"] = services
    at.run()
    assert calls["n"] == 0  # unchanged selection -> no Sheet write on render

    # Toggle + changed watchlist + Run in the same rerun: algorithm save happens exactly once,
    # and a watchlist save quota error is shown instead of crashing the tab (review #3)
    at.checkbox[0].set_value(False)
    at.text_input[0].set_value("005930")
    run_btn = next(b for b in at.button if "실행" in b.label)
    run_btn.click().run()
    assert not at.exception
    assert calls["n"] == 1
    assert any("종목 목록을 개인 Sheet에 저장하지 못했습니다" in e.value for e in at.error)


def test_runner_empty_selected_algo_ids_raises_and_all_disabled_adds_note(tmp_path: Path) -> None:
    import pytest

    ctx, sheet = _setup(tmp_path, "empty_sel")
    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path / "c_empty"),
        kis_client=None,
        fdr_reader=lambda *a: _df([10000.0] * 40),
    )

    with pytest.raises(ValueError, match="selected_algo_ids"):
        run_kr_screening(
            ctx,
            sheet,
            provider,
            ["005930"],
            include_live_quotes_for_candidates=False,
            selected_algo_ids=[],
        )

    with pytest.raises(ValueError, match="selected_algo_ids"):
        run_us_screening(
            ctx,
            sheet,
            provider,
            ["MSFT"],
            include_live_quotes_for_candidates=False,
            selected_algo_ids=["us_infinite_buying"],  # excluded from US screening
        )

    # When selected_algo_ids is None and all KR algos are disabled in Sheet, screening adds an explicit note
    sheet.save_algorithm_enabled_states(
        {
            "kr_cup_and_handle": False,
            "kr_fujimoto_126": False,
            "kr_monthly_trend": False,
            "kr_smc": False,
        }
    )
    res = run_kr_screening(ctx, sheet, provider, ["005930"], include_live_quotes_for_candidates=False)
    assert res["selected_algo_ids"] == []
    assert any("활성화된 매수 알고리즘이 없어" in n for n in res.get("notes", []))
