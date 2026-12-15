"""
finance_v1 — Streamlit multipage entry point (st.navigation + st.Page).
Pages: 대시보드, 추천, 거래 기록, 예수금, 설정
"""
from __future__ import annotations

import importlib
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

from ui.auth import get_app_services, render_logout_button
from ui.components.header import render_app_header

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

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


def _history_page() -> None:
    _render_page("ui.pages.3_history", "render_history")


def _cash_page() -> None:
    _render_page("ui.pages.5_cash", "render_cash")


def _settings_page() -> None:
    _render_page("ui.pages.4_settings", "render_settings")


services = get_app_services()
render_app_header(services.ctx, is_offline_demo=services.is_offline_demo)

page = st.navigation(
    [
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
        st.Page(
            _settings_page,
            title="설정",
            icon=":material/settings:",
            url_path="settings",
            help="알고리즘 파라미터, 리스크 한도 및 킬스위치를 관리합니다.",
        ),
    ],
    position="sidebar",
)

render_logout_button()
page.run()
