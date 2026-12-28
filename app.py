"""
finance_v1 — Streamlit multipage entry point (st.navigation + st.Page).
Pages: 대시보드, 추천, 거래 기록, 예수금, 설정
"""
from __future__ import annotations

import importlib
import logging

import streamlit as st

from core.context import load_local_env
from ui.auth import get_app_services, render_logout_button
from ui.components.header import render_app_header

if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
else:
    logging.getLogger("ui.auth").setLevel(logging.INFO)
    logging.getLogger(__name__).setLevel(logging.INFO)

logger = logging.getLogger(__name__)

load_local_env()

st.set_page_config(
    page_icon=":material/trending_up:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_page(module_name: str, fn_name: str) -> None:
    mod = importlib.import_module(module_name)
    getattr(mod, fn_name)(services)


def _dashboard_page() -> None:
    _render_page("ui.pages.1_dashboard", "render_dashboard")


def _recommendations_page() -> None:
    _render_page("ui.pages.2_recommendations", "render_recommendations")


def _watchlist_page() -> None:
    _render_page("ui.pages.6_watchlist", "render_watchlist")


def _history_page() -> None:
    _render_page("ui.pages.3_history", "render_history")


def _cash_page() -> None:
    _render_page("ui.pages.5_cash", "render_cash")


def _settings_page() -> None:
    _render_page("ui.pages.4_settings", "render_settings")


def _pension_page() -> None:
    _render_page("ui.pages.7_pension", "render_pension")


services = get_app_services()
render_app_header(services.ctx, is_offline_demo=services.is_offline_demo)

pages = [
    st.Page(
        _dashboard_page,
        title="대시보드",
        icon=":material/dashboard:",
        url_path="dashboard",
        help="보유 종목 현황, KIS 잔고 동기화 및 알고리즘별 성과를 확인합니다.",
        default=True,
    ),
    st.Page(
        _recommendations_page,
        title="추천",
        icon=":material/recommend:",
        url_path="recommendations",
        help="알고리즘 스크리닝 결과와 매수·매도 추천 시그널을 확인합니다.",
    ),
    st.Page(
        _watchlist_page,
        title="관심종목",
        icon=":material/bookmark:",
        url_path="watchlist",
        help="추천에서 등록한 국내·미국 관심종목의 최근 10거래일 추천 변화를 확인합니다.",
    ),
    st.Page(
        _history_page,
        title="거래 기록",
        icon=":material/receipt_long:",
        url_path="history",
        help="과거 체결 이력과 실현손익 내역을 조회합니다.",
    ),
    st.Page(
        _cash_page,
        title="예수금",
        icon=":material/account_balance_wallet:",
        url_path="cash",
        help="국내·미국 주식 매수가능 예수금과 정산 금액을 확인합니다.",
    ),
]

show_pension = bool(services.ctx.has_pension_access and services.pension_sheet is not None)
logger.warning(
    "[pension] nav gate user=%s multi_user=%s show_pension=%s has_pension_access=%s "
    "enable_pension=%s has_pension_sheet_id=%s diff_from_main=%s has_pension_kis=%s pension_sheet_ready=%s",
    services.ctx.user_id,
    services.is_multi_user,
    show_pension,
    services.ctx.has_pension_access,
    services.ctx.enable_pension,
    bool(services.ctx.pension_sheet_id),
    bool(services.ctx.pension_sheet_id) and (services.ctx.pension_sheet_id != services.ctx.sheet_id),
    services.ctx.credentials.has_pension_kis_credentials,
    services.pension_sheet is not None,
)
if not show_pension:
    try:
        top_keys = sorted(k for k in st.secrets.keys() if "pension" in str(k).lower())
        user_keys = []
        if "users" in st.secrets and services.ctx.user_id in st.secrets["users"]:
            user_keys = sorted(
                k for k in st.secrets["users"][services.ctx.user_id].keys() if "pension" in str(k).lower()
            )
        logger.warning(
            "[pension] secrets key scan user=%s top_pension_keys=%s user_pension_keys=%s",
            services.ctx.user_id,
            top_keys,
            user_keys,
        )
    except Exception as exc:
        logger.warning("[pension] secrets key scan failed: %s", exc)
if show_pension:
    pages.append(
        st.Page(
            _pension_page,
            title="연금저축",
            icon=":material/savings:",
            url_path="pension",
            help="별도 연금저축 계좌·시트로 HAA(50%) + LAA(50%) 자산배분을 운영합니다.",
        )
    )

pages.append(
    st.Page(
        _settings_page,
        title="설정",
        icon=":material/settings:",
        url_path="settings",
        help="알고리즘 파라미터, 리스크 한도 및 킬스위치를 관리합니다.",
    )
)

page = st.navigation(pages, position="sidebar")

render_logout_button()
page.run()
