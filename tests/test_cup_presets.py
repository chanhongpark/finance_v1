"""Tests for Cup & Handle presets (strict / balanced / aggressive / manual) and Settings UI."""
from __future__ import annotations

from pathlib import Path

import pytest

from core.algorithms.kr_cup_and_handle import (
    CUP_PRESETS,
    KRCupAndHandleAlgorithm,
    USCupAndHandleAlgorithm,
)
from core.context import ExecutionMode, UserContext, UserCredentials, UserSettings
from core.kis.client import MockKISClient
from core.notifier.telegram import TelegramNotifier
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager


def test_cup_merge_params_presets_and_manual_override() -> None:
    kr = KRCupAndHandleAlgorithm()
    us = USCupAndHandleAlgorithm()

    # Default (no overrides) -> strict values
    d = kr.merge_params(None)
    assert d["preset"] == "strict"
    assert d["allow_near_pivot"] is False
    assert d["buy_score_threshold"] == 65
    assert d["max_rim_diff"] == pytest.approx(0.08)
    assert d["peak_order"] == 3
    assert d["pre_high_tol"] == pytest.approx(1.02)
    assert d["wide_pre_high_tol"] == pytest.approx(1.05)

    # Balanced preset overrides preset keys while preserving non-preset keys (e.g., budget)
    b = kr.merge_params({"preset": "balanced", "budget_per_stock_krw": 1_200_000.0, "buy_score_threshold": 99})
    assert b["preset"] == "balanced"
    assert b["allow_near_pivot"] is True
    assert b["buy_score_threshold"] == 55  # preset controls preset keys
    assert b["min_bottom_ratio"] == pytest.approx(0.25)
    assert b["budget_per_stock_krw"] == pytest.approx(1_200_000.0)

    # Aggressive preset on US
    a = us.merge_params({"preset": "aggressive", "budget_per_stock_usd": 1500.0})
    assert a["preset"] == "aggressive"
    assert a["vol_breakout_mult"] == pytest.approx(1.0)
    assert a["max_chase_pct"] == pytest.approx(0.10)
    assert a["max_rim_diff"] == pytest.approx(0.15)
    assert a["budget_per_stock_usd"] == pytest.approx(1500.0)

    # Manual preset keeps user's exact overrides
    m = kr.merge_params({"preset": "manual", "buy_score_threshold": 52, "max_rim_diff": 0.11, "allow_near_pivot": True})
    assert m["preset"] == "manual"
    assert m["buy_score_threshold"] == 52
    assert m["max_rim_diff"] == pytest.approx(0.11)
    assert m["allow_near_pivot"] is True

    # Legacy direct overrides without "preset" key keep working untouched
    legacy = kr.merge_params({"allow_near_pivot": True, "buy_score_threshold": 58})
    assert legacy["allow_near_pivot"] is True
    assert legacy["buy_score_threshold"] == 58


def test_settings_cup_preset_switch_to_manual_inherits_last_effective(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest
    from ui.auth import AppServices

    ctx = UserContext(
        user_id="cup_set",
        credentials=UserCredentials(is_mock=True),
        sheet_id="sheet_cup_set",
        settings=UserSettings(execution_mode=ExecutionMode.SEMI_AUTO),
        base_data_dir=tmp_path / "data",
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend(ctx.sheet_id))
    sheet.ensure_schema()

    class _DummyProvider:
        fundamental_status = "OK"
        fundamental_provider = object()

    services = AppServices(
        ctx=ctx,
        sheet=sheet,
        kis=MockKISClient(ctx),
        data_provider=_DummyProvider(),
        notifier=TelegramNotifier(ctx, dry_run=True),
    )

    def _run():
        import importlib
        import streamlit as st

        mod = importlib.import_module("ui.pages.4_settings")
        mod.render_settings(st.session_state["_svc"])

    at = AppTest.from_function(_run, default_timeout=30)
    at.session_state["_svc"] = services
    at.run()
    assert not at.exception

    kr_radio = next(r for r in at.radio if r.key == "cup_preset_kr_cup_and_handle")
    assert kr_radio.value == "strict"

    # Switch to balanced -> preset fields reflect balanced & are disabled
    kr_radio.set_value("balanced").run()
    assert not at.exception
    score_bal = next(n for n in at.number_input if n.key == "cup_p_kr_cup_and_handle_balanced_buy_score_threshold")
    assert int(score_bal.value) == CUP_PRESETS["balanced"]["buy_score_threshold"]
    assert score_bal.disabled is True

    # Switch to manual -> inherits balanced values & becomes editable
    kr_radio = next(r for r in at.radio if r.key == "cup_preset_kr_cup_and_handle")
    kr_radio.set_value("manual").run()
    assert not at.exception
    score_man = next(n for n in at.number_input if n.key == "cup_p_kr_cup_and_handle_manual_buy_score_threshold")
    assert int(score_man.value) == CUP_PRESETS["balanced"]["buy_score_threshold"]
    assert score_man.disabled is False
