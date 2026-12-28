"""
Streamlit authentication & UserContext session bootstrap (R1.1, R1.2).
Supports both:
- Multi-user ID/Password login via `[users.<id>]` sections in st.secrets (no Google Cloud Console OAuth needed)
- Single-user 1-set secrets with optional `APP_PASSWORD` / `ALLOWED_EMAIL` login gate
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _mask_id(val: str) -> str:
    s = str(val or "").strip()
    if not s:
        return "(empty)"
    if len(s) <= 8:
        return f"*** (len={len(s)})"
    return f"{s[:4]}...{s[-4:]} (len={len(s)})"

import streamlit as st

from core.context import UserContext, load_user_context_from_mapping
from core.data.fundamentals import NaverFundamentalProvider
from core.data.market_data_provider import HybridMarketDataProvider
from core.kis.client import KISClient, MockKISClient
from core.notifier.telegram import TelegramNotifier
from core.sheets.pension_sheet_manager import PensionSheetManager
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager


@dataclass
class AppServices:
    ctx: UserContext
    sheet: UserSheetManager
    kis: Any
    data_provider: HybridMarketDataProvider
    notifier: TelegramNotifier
    is_offline_demo: bool = False
    is_multi_user: bool = False
    pension_sheet: Optional[PensionSheetManager] = None
    pension_kis: Optional[Any] = None


def _to_plain_obj(obj: Any) -> Any:
    if isinstance(obj, Mapping) or hasattr(obj, "items"):
        return {k: _to_plain_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain_obj(v) for v in obj]
    return obj


def _read_secrets_dict() -> Dict[str, Any]:
    st_dict: Dict[str, Any] = {}
    try:
        for k, v in st.secrets.items():
            st_dict[k] = _to_plain_obj(v)
    except Exception:
        pass
    # In multi-user mode ([users.*] in st.secrets), never leak host/local .env variables into user accounts
    if _extract_users_map(st_dict):
        return st_dict
    merged: Dict[str, Any] = dict(os.environ)
    merged.update(st_dict)
    return merged


def _verify_password(input_pw: str, expected_pw: str) -> bool:
    """Verify plaintext or `sha256:<hex>` password in constant time."""
    if not expected_pw:
        return True
    if expected_pw.startswith("sha256:"):
        expected_hash = expected_pw[7:].strip().lower()
        actual_hash = hashlib.sha256(input_pw.encode("utf-8")).hexdigest().lower()
        return hmac.compare_digest(actual_hash, expected_hash)
    return hmac.compare_digest(input_pw, expected_pw)


def _extract_users_map(raw_secrets: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    raw_users = raw_secrets.get("users")
    if not isinstance(raw_users, Mapping):
        return {}
    return {
        str(k).strip(): dict(v)
        for k, v in raw_users.items()
        if str(k).strip() and isinstance(v, Mapping)
    }


def find_duplicate_sheet_ids(users: Dict[str, Dict[str, Any]]) -> Dict[str, list[str]]:
    """Return mapping of sheet_id -> list of labels when SHEET_ID / PENSION_SHEET_ID collide."""
    by_sheet: Dict[str, list[str]] = {}
    for user_key, cfg in users.items():
        sid = str(cfg.get("SHEET_ID", "")).strip()
        if sid:
            by_sheet.setdefault(sid, []).append(user_key)
        psid = str(cfg.get("PENSION_SHEET_ID", "")).strip()
        if psid:
            by_sheet.setdefault(psid, []).append(f"{user_key}(pension)")
    return {sid: uids for sid, uids in by_sheet.items() if len(uids) > 1}


def _find_matching_user_key(users: Dict[str, Dict[str, Any]], login_id: str) -> Optional[str]:
    cleaned = login_id.strip()
    if not cleaned:
        return None
    if cleaned in users:
        return cleaned
    lowered = cleaned.lower()
    for key, cfg in users.items():
        if key.lower() == lowered:
            return key
        allowed_email = str(cfg.get("ALLOWED_EMAIL", cfg.get("email", ""))).strip().lower()
        if allowed_email and allowed_email == lowered:
            return key
    return None


def _authenticate_multi_user(raw_secrets: Dict[str, Any], users: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    auth_key = st.session_state.get("authenticated_user")
    if not auth_key or auth_key not in users:
        st.title("🔐 로그인")
        st.caption("등록된 사용자 아이디(또는 이메일)와 비밀번호로 접속해 주세요.")
        with st.form("multi_user_login_form", clear_on_submit=False):
            login_id = st.text_input("아이디 또는 이메일")
            password = st.text_input("비밀번호", type="password")
            submitted = st.form_submit_button("로그인", type="primary", width="stretch")

        if submitted:
            matched_key = _find_matching_user_key(users, login_id)
            if matched_key is not None:
                user_cfg = users[matched_key]
                expected_pw = str(user_cfg.get("password", user_cfg.get("APP_PASSWORD", ""))).strip()
                if _verify_password(password, expected_pw):
                    st.session_state["authenticated_user"] = matched_key
                    _clear_user_session_state()
                    st.rerun()
            st.error("아이디 또는 비밀번호가 올바르지 않습니다.")
        st.stop()

    selected = dict(users[auth_key])
    selected.setdefault("USER_ID", auth_key)
    # Inherit shared service account if not overridden per user
    if "gcp_service_account" not in selected and "gcp_service_account" in raw_secrets:
        selected["gcp_service_account"] = raw_secrets["gcp_service_account"]
    if "GCP_SERVICE_ACCOUNT_JSON" not in selected and "GCP_SERVICE_ACCOUNT_JSON" in raw_secrets:
        selected["GCP_SERVICE_ACCOUNT_JSON"] = raw_secrets["GCP_SERVICE_ACCOUNT_JSON"]
    return selected


def _authenticate_single_user(raw_secrets: Dict[str, Any]) -> None:
    app_password = str(raw_secrets.get("APP_PASSWORD", "")).strip()
    allowed_email = str(raw_secrets.get("ALLOWED_EMAIL", "")).strip()
    user_id = str(raw_secrets.get("USER_ID", "default_user")).strip() or "default_user"

    if not app_password and not allowed_email:
        return

    if st.session_state.get("authenticated_user") == user_id:
        return

    st.title("🔐 로그인")
    st.caption("허용된 사용자만 접근할 수 있습니다.")
    with st.form("single_user_login_form", clear_on_submit=False):
        login_id = ""
        if allowed_email:
            login_id = st.text_input("이메일 또는 아이디")
        password = ""
        if app_password:
            password = st.text_input("비밀번호", type="password")
        else:
            st.caption("💡 보안을 위해 Secrets에 `APP_PASSWORD`를 함께 설정하는 것을 권장합니다.")
        submitted = st.form_submit_button("로그인", type="primary", width="stretch")

    if submitted:
        id_ok = True
        if allowed_email:
            entered = login_id.strip().lower()
            id_ok = entered in {allowed_email.lower(), user_id.lower()}
        pw_ok = _verify_password(password, app_password)

        if id_ok and pw_ok:
            st.session_state["authenticated_user"] = user_id
            _clear_user_session_state()
            st.rerun()
        st.error("로그인 정보가 올바르지 않습니다.")
    st.stop()


_USER_SCOPED_SESSION_KEYS = (
    "app_services",
    "kr_screening_result",
    "us_screening_result",
    "us_preview_signals",
    "_dashboard_live_price_cache",
    "_dashboard_pending_dialog",
    "_ordered_signal_keys",
)


def _clear_user_session_state() -> None:
    """Clear per-user cached UI state when switching accounts or logging out."""
    for key in _USER_SCOPED_SESSION_KEYS:
        st.session_state.pop(key, None)
    for key in [
        k
        for k in list(st.session_state.keys())
        if str(k).startswith("rec_algo_") or str(k).startswith("pension_")
    ]:
        st.session_state.pop(key, None)


def render_logout_button() -> None:
    """Render a sidebar logout button when session authentication is active."""
    if st.session_state.get("authenticated_user"):
        st.sidebar.divider()
        if st.sidebar.button("로그아웃", icon=":material/logout:", width="stretch"):
            st.session_state.pop("authenticated_user", None)
            _clear_user_session_state()
            st.rerun()


def _build_fundamental_provider() -> tuple[Optional[Any], str]:
    """Naver Finance annual fundamentals provider for the Fujimoto 3증 filter (no API key required)."""
    try:
        return NaverFundamentalProvider(), "네이버 금융 연결됨 (연간 실적·배당)"
    except Exception as exc:
        return None, f"네이버 금융 초기화 실패: {type(exc).__name__}: {exc}"


def get_app_services() -> AppServices:
    """Initialize and cache per-session AppServices strictly bound to UserContext."""
    raw_secrets = _read_secrets_dict()
    users = _extract_users_map(raw_secrets)

    if users:
        dups = find_duplicate_sheet_ids(users)
        if dups:
            details = ", ".join(f"`{sid}` ({', '.join(uids)})" for sid, uids in dups.items())
            st.error(
                f"🚨 멀티유저 설정 오류: 서로 다른 사용자에게 동일한 `SHEET_ID`가 중복 설정되어 있습니다: {details}. "
                "사용자별 독립 Google Sheet ID를 설정한 뒤 다시 시도해 주세요."
            )
            st.stop()
        effective_secrets = _authenticate_multi_user(raw_secrets, users)
    else:
        _authenticate_single_user(raw_secrets)
        effective_secrets = raw_secrets

    cached = st.session_state.get("app_services")
    if (
        cached is not None
        and type(cached.data_provider) is HybridMarketDataProvider
        and hasattr(cached.data_provider, "get_symbol_name")
        and hasattr(cached.data_provider, "format_symbol_display")
        and hasattr(cached, "pension_sheet")
        and hasattr(cached, "pension_kis")
        # Rebuild stale sessions still holding an older/missing fundamentals provider
        and isinstance(getattr(cached.data_provider, "fundamental_provider", None), NaverFundamentalProvider)
    ):
        logger.info(
            "[pension] reusing cached AppServices user=%s enable_pension=%s has_pension_sheet_id=%s has_access=%s pension_sheet_init=%s",
            cached.ctx.user_id,
            cached.ctx.enable_pension,
            bool(cached.ctx.pension_sheet_id),
            cached.ctx.has_pension_access,
            cached.pension_sheet is not None,
        )
        return cached

    pension_keys_found = sorted(k for k in effective_secrets.keys() if "pension" in str(k).lower())
    ctx = load_user_context_from_mapping(effective_secrets)
    logger.info(
        "[pension] init check user=%s multi_user=%s pension_keys=%s enable_pension=%s pension_sheet_id=%s main_sheet_id=%s has_access=%s has_pension_kis=%s shared_key=%s",
        ctx.user_id,
        bool(users),
        pension_keys_found,
        ctx.enable_pension,
        _mask_id(ctx.pension_sheet_id),
        _mask_id(ctx.sheet_id),
        ctx.has_pension_access,
        ctx.credentials.has_pension_kis_credentials,
        ctx.credentials.pension_uses_shared_kis_key,
    )

    offline_demo = False
    if ctx.sheet_id and not ctx.credentials.gcp_service_account:
        st.error(
            "🚨 설정 오류: `SHEET_ID`는 설정되어 있으나 GCP 서비스 계정 키(`gcp_service_account` 또는 "
            "`GCP_SERVICE_ACCOUNT_JSON`)가 없습니다. 메모리 백엔드로 주문 이력이 유실되는 것을 방지하기 위해 실행을 중단합니다."
        )
        st.stop()
    elif ctx.sheet_id and ctx.credentials.gcp_service_account:
        sheet = UserSheetManager(ctx)
        sheet.flush_pending_writes()
    else:
        # Local/demo fallback when SHEET_ID is intentionally omitted
        ctx.sheet_id = f"local_sheet_{ctx.safe_user_id}"
        sheet = UserSheetManager(ctx, backend=InMemorySheetBackend(ctx.sheet_id))
        offline_demo = True

    if ctx.credentials.kis_app_key and ctx.credentials.kis_app_secret:
        kis: Any = KISClient(ctx)
    else:
        kis = MockKISClient(ctx)
        offline_demo = True

    # Optional dedicated pension savings (연금저축) sheet & KIS account
    pension_sheet: Optional[PensionSheetManager] = None
    pension_kis: Optional[Any] = None
    if ctx.enable_pension and ctx.pension_sheet_id:
        if ctx.pension_sheet_id == ctx.sheet_id:
            logger.error("[pension] PENSION_SHEET_ID matches main SHEET_ID for user=%s", ctx.user_id)
            st.error(
                "🚨 연금저축 설정 오류: `PENSION_SHEET_ID`는 기존 `SHEET_ID`와 다른 별도 스프레드시트여야 합니다."
            )
            st.stop()
        if not ctx.credentials.gcp_service_account:
            logger.error("[pension] GCP service account missing for pension sheet user=%s", ctx.user_id)
            st.error(
                "🚨 연금저축 설정 오류: `PENSION_SHEET_ID`는 설정되어 있으나 GCP 서비스 계정 키가 없습니다."
            )
            st.stop()
        logger.info("[pension] initializing PensionSheetManager user=%s sheet=%s", ctx.user_id, _mask_id(ctx.pension_sheet_id))
        pension_sheet = PensionSheetManager(ctx)
        pension_sheet.flush_pending_writes()

        pension_ctx = ctx.build_pension_kis_context()
        if ctx.credentials.has_pension_kis_credentials:
            token_file = (
                "kis_token.json"
                if ctx.credentials.pension_uses_shared_kis_key
                else "pension_kis_token.json"
            )
            logger.info(
                "[pension] initializing KISClient user=%s is_mock=%s acct_tail=%s token_file=%s",
                ctx.user_id,
                pension_ctx.is_mock,
                pension_ctx.credentials.account_prefix[-4:] if pension_ctx.credentials.account_prefix else "(empty)",
                token_file,
            )
            pension_kis = KISClient(pension_ctx, token_filename=token_file)
        else:
            logger.info("[pension] no pension KIS account configured for user=%s; using MockKISClient", ctx.user_id)
            pension_kis = MockKISClient(pension_ctx)
    else:
        logger.warning(
            "[pension] skipped init for user=%s (enable_pension=%s, has_pension_sheet_id=%s)",
            ctx.user_id,
            ctx.enable_pension,
            bool(ctx.pension_sheet_id),
        )

    fundamental_provider, fundamental_status = _build_fundamental_provider()
    data_provider = HybridMarketDataProvider(kis_client=kis, fundamental_provider=fundamental_provider)
    data_provider.fundamental_status = fundamental_status
    notifier = TelegramNotifier(ctx, dry_run=not ctx.credentials.telegram_bot_token)

    services = AppServices(
        ctx=ctx,
        sheet=sheet,
        kis=kis,
        data_provider=data_provider,
        notifier=notifier,
        is_offline_demo=offline_demo,
        is_multi_user=bool(users),
        pension_sheet=pension_sheet,
        pension_kis=pension_kis,
    )
    st.session_state["app_services"] = services
    return services
