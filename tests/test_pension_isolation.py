"""Tests for pension savings (연금저축) access gating, sheet isolation, and KIS credential separation."""
from __future__ import annotations

from pathlib import Path

import pytest

from core.context import (
    UserContext,
    UserCredentials,
    UserIsolationError,
    load_user_context_from_mapping,
)
from core.sheets.pension_sheet_manager import PensionSheetManager
from core.sheets.user_sheet_manager import InMemorySheetBackend
from ui.auth import find_duplicate_sheet_ids


def _make_ctx(
    tmp_path: Path,
    user_id: str = "user_a",
    sheet_id: str = "main_sheet_a",
    enable_pension: bool = True,
    pension_sheet_id: str = "pension_sheet_a",
) -> UserContext:
    return UserContext(
        user_id=user_id,
        credentials=UserCredentials(
            kis_app_key="MAIN_KEY",
            kis_app_secret="MAIN_SEC",
            kis_account_no="11111111-01",
            is_mock=True,
            pension_kis_app_key="PEN_KEY",
            pension_kis_app_secret="PEN_SEC",
            pension_kis_account_no="22222222-22",
            pension_is_mock=False,
        ),
        sheet_id=sheet_id,
        enable_pension=enable_pension,
        pension_sheet_id=pension_sheet_id,
        base_data_dir=tmp_path / "data",
    )


def test_pension_menu_gate_requires_both_flag_and_separate_sheet(tmp_path: Path) -> None:
    assert _make_ctx(tmp_path, enable_pension=False, pension_sheet_id="p_1").has_pension_access is False
    assert _make_ctx(tmp_path, enable_pension=True, pension_sheet_id="").has_pension_access is False
    assert _make_ctx(tmp_path, sheet_id="same", enable_pension=True, pension_sheet_id="same").has_pension_access is False
    assert _make_ctx(tmp_path, sheet_id="main", enable_pension=True, pension_sheet_id="pen").has_pension_access is True


def test_pension_sheet_isolation_blocks_cross_user_and_main_sheet(tmp_path: Path) -> None:
    ctx_a = _make_ctx(tmp_path, user_id="user_a", sheet_id="main_a", pension_sheet_id="pen_a")
    ctx_b = _make_ctx(tmp_path, user_id="user_b", sheet_id="main_b", pension_sheet_id="pen_b")

    mgr_a = PensionSheetManager(ctx_a, backend=InMemorySheetBackend("pen_a"))
    assert mgr_a.sheet_id == "pen_a"
    assert len(mgr_a.load_asset_map()) > 0

    with pytest.raises(UserIsolationError):
        PensionSheetManager(ctx_a, backend=InMemorySheetBackend("pen_b"), target_sheet_id=ctx_b.pension_sheet_id)

    with pytest.raises(UserIsolationError):
        ctx_a.assert_pension_sheet_access("main_a")

    ctx_disabled = _make_ctx(tmp_path, enable_pension=False, pension_sheet_id="pen_a")
    with pytest.raises(UserIsolationError):
        PensionSheetManager(ctx_disabled, backend=InMemorySheetBackend("pen_a"))


def test_pension_kis_context_uses_separate_credentials(tmp_path: Path) -> None:
    ctx = load_user_context_from_mapping(
        {
            "USER_ID": "u1",
            "SHEET_ID": "main_1",
            "ENABLE_PENSION": "true",
            "PENSION_SHEET_ID": "pen_1",
            "KIS_APP_KEY": "MAIN_KEY",
            "KIS_APP_SECRET": "MAIN_SEC",
            "KIS_ACCOUNT_NO": "11111111-01",
            "IS_MOCK": "true",
            "PENSION_KIS_APP_KEY": "PEN_KEY",
            "PENSION_KIS_APP_SECRET": "PEN_SEC",
            "PENSION_KIS_ACCOUNT_NO": "22222222-22",
            "PENSION_IS_MOCK": "false",
        },
        base_data_dir=tmp_path,
    )
    assert ctx.has_pension_access is True
    assert ctx.credentials.has_pension_kis_credentials is True

    p_ctx = ctx.build_pension_kis_context()
    assert p_ctx.credentials.kis_app_key == "PEN_KEY"
    assert p_ctx.credentials.account_prefix == "22222222"
    assert p_ctx.credentials.account_suffix == "22"
    assert p_ctx.is_mock is False


def test_pension_kis_context_inherits_main_key_and_secret(tmp_path: Path) -> None:
    ctx = load_user_context_from_mapping(
        {
            "USER_ID": "u1",
            "SHEET_ID": "main_1",
            "ENABLE_PENSION": "true",
            "PENSION_SHEET_ID": "pen_1",
            "KIS_APP_KEY": "SHARED_KEY",
            "KIS_APP_SECRET": "SHARED_SEC",
            "KIS_ACCOUNT_NO": "11111111-01",
            "IS_MOCK": "false",
            "PENSION_KIS_ACCOUNT_NO": "22222222-22",
        },
        base_data_dir=tmp_path,
    )
    assert ctx.credentials.has_pension_kis_credentials is True
    assert ctx.credentials.pension_uses_shared_kis_key is True

    p_ctx = ctx.build_pension_kis_context()
    assert p_ctx.credentials.kis_app_key == "SHARED_KEY"
    assert p_ctx.credentials.kis_app_secret == "SHARED_SEC"
    assert p_ctx.credentials.account_prefix == "22222222"
    assert p_ctx.credentials.account_suffix == "22"
    assert p_ctx.is_mock is False


def test_find_duplicate_sheet_ids_catches_pension_collisions() -> None:
    users = {
        "user_a": {"SHEET_ID": "s1", "PENSION_SHEET_ID": "p1"},
        "user_b": {"SHEET_ID": "s2", "PENSION_SHEET_ID": "p1"},
    }
    dups = find_duplicate_sheet_ids(users)
    assert "p1" in dups
    assert set(dups["p1"]) == {"user_a(pension)", "user_b(pension)"}

    same_user_dup = {"user_a": {"SHEET_ID": "same", "PENSION_SHEET_ID": "same"}}
    assert "same" in find_duplicate_sheet_ids(same_user_dup)


def test_pension_sheet_trade_dedup(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    mgr = PensionSheetManager(ctx, backend=InMemorySheetBackend(ctx.pension_sheet_id))
    mgr.append_trades([
        {"trade_id": "t1", "symbol": "360750", "side": "BUY", "qty": 2, "price": 20000},
        {"trade_id": "t1", "symbol": "360750", "side": "BUY", "qty": 2, "price": 20000},
    ])
    mgr.append_trades([
        {"trade_id": "t1", "symbol": "360750", "side": "BUY", "qty": 2, "price": 20000},
    ])
    trades = mgr.load_trades(use_cache=False)
    assert len(trades) == 1
    assert trades[0]["trade_id"] == "t1"
