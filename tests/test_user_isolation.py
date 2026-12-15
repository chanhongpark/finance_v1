"""Tests for per-user sheet & local filesystem path isolation (R1.2, R1.3, R1.6, R10)."""
from pathlib import Path

import pytest

from core.context import UserContext, UserCredentials, UserIsolationError
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager


def _make_ctx(tmp_path: Path, user_id: str, sheet_id: str) -> UserContext:
    return UserContext(
        user_id=user_id,
        credentials=UserCredentials(kis_app_key=f"KEY_{user_id}", kis_app_secret="SEC", is_mock=True),
        sheet_id=sheet_id,
        base_data_dir=tmp_path / "data",
    )


def test_cross_user_sheet_access_raises(tmp_path: Path) -> None:
    ctx_a = _make_ctx(tmp_path, "user_a@example.com", "sheet_A")
    ctx_b = _make_ctx(tmp_path, "user_b@example.com", "sheet_B")

    # User A opening User A's sheet succeeds
    mgr_a = UserSheetManager(ctx_a, backend=InMemorySheetBackend("sheet_A"))
    assert mgr_a.sheet_id == "sheet_A"

    # User A attempting to open User B's sheet MUST fail
    with pytest.raises(UserIsolationError):
        UserSheetManager(ctx_a, backend=InMemorySheetBackend("sheet_B"), target_sheet_id=ctx_b.sheet_id)


def test_local_data_dir_path_traversal_blocked(tmp_path: Path) -> None:
    ctx_a = _make_ctx(tmp_path, "user_a", "sheet_A")
    ctx_b = _make_ctx(tmp_path, "user_b", "sheet_B")

    path_a = ctx_a.resolve_user_path("kis_token.json")
    path_b = ctx_b.resolve_user_path("kis_token.json")
    assert path_a != path_b
    assert "user_a" in str(path_a)
    assert "user_b" in str(path_b)

    # Attempting to traverse into user_b's directory MUST fail
    with pytest.raises(UserIsolationError):
        ctx_a.resolve_user_path("../user_b/kis_token.json")


def test_empty_is_mock_defaults_to_true(tmp_path: Path) -> None:
    from core.context import load_user_context_from_mapping

    for raw in ("", "   ", None):
        ctx = load_user_context_from_mapping({"USER_ID": "u1", "IS_MOCK": raw}, base_data_dir=tmp_path)
        assert ctx.is_mock is True

    ctx_live = load_user_context_from_mapping({"USER_ID": "u1", "IS_MOCK": "false"}, base_data_dir=tmp_path)
    assert ctx_live.is_mock is False


def test_env_example_runs_in_offline_demo_mode(tmp_path: Path) -> None:
    from dotenv import dotenv_values

    from core.context import load_user_context_from_mapping

    env_path = Path(__file__).resolve().parent.parent / ".env.example"
    values = dotenv_values(env_path)
    ctx = load_user_context_from_mapping(values, base_data_dir=tmp_path)
    assert ctx.sheet_id == ""
    assert ctx.credentials.gcp_service_account is None
    assert ctx.credentials.kis_app_key == ""
    assert ctx.credentials.kis_app_secret == ""
    assert ctx.is_mock is True


def test_multi_user_mode_does_not_inherit_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    import ui.auth as auth_mod

    monkeypatch.setenv("GCP_SERVICE_ACCOUNT_JSON", '{"type":"service_account","client_email":"dev@example.com"}')
    monkeypatch.setenv("KIS_APP_KEY", "DEV_LEAK_KEY")
    monkeypatch.setattr(
        auth_mod.st,
        "secrets",
        {
            "users": {
                "alice": {"password": "pw", "SHEET_ID": "sheet_alice"},
                "bob": {"password": "pw", "SHEET_ID": "sheet_bob"},
            }
        },
    )

    secrets = auth_mod._read_secrets_dict()
    assert "users" in secrets
    assert "GCP_SERVICE_ACCOUNT_JSON" not in secrets
    assert "KIS_APP_KEY" not in secrets
