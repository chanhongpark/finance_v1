"""
Top header with permanent REAL / VTS mode color badge & mobile-responsive CSS (R3.4, R3.5).
"""
from __future__ import annotations

import streamlit as st

from core.context import UserContext


COMPLIANCE_DISCLAIMER = (
    "⚖️ 본 프로그램은 이용자 본인 계좌용 투자 보조 도구이며, 자본시장법상 투자자문업·투자일임업·유사투자자문업으로 "
    "등록된 서비스가 아닙니다. 표시되는 신호·추천은 투자 권유가 아니고 개별 상담이나 자금 운용을 제공하지 않습니다. "
    "주식 투자는 원금 손실이 발생할 수 있으며 투자 판단과 결과의 책임은 이용자 본인에게 있습니다. "
    "표시 수익률은 미실현 손익을 포함한 추정치이며 미래 수익을 보장하지 않습니다."
)

MULTI_USER_COMPLIANCE_WARNING = (
    "⚠️ 다중 사용자 모드: 타인 계좌를 연동해 종목 추천·자동매매를 제공하면 미등록 투자자문·투자일임(자본시장법 제445조) 소지가 있습니다. "
    "각 사용자는 본인 계좌에 대해 본인이 직접 주문을 승인해야 하며, 완전자동 모드는 비활성화됩니다."
)


def render_compliance_notice(is_multi_user: bool = False) -> None:
    st.caption(COMPLIANCE_DISCLAIMER)
    if is_multi_user:
        st.warning(MULTI_USER_COMPLIANCE_WARNING)


def render_app_header(ctx: UserContext, is_offline_demo: bool = False) -> None:
    st.markdown(
        """
        <style>
        .mode-banner {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 10px 14px;
            border-radius: 10px;
            margin-bottom: 14px;
            font-size: 0.92rem;
        }
        .mode-real {
            background-color: #fde8e8;
            border: 1px solid #f87171;
            color: #991b1b;
        }
        .mode-mock {
            background-color: #dcfce7;
            border: 1px solid #4ade80;
            color: #166534;
        }
        .lot-card {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }
        @media (max-width: 768px) {
            .block-container { padding-left: 0.75rem !important; padding-right: 0.75rem !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    css_class = "mode-mock" if ctx.is_mock else "mode-real"
    badge_icon = "🟢 모의투자 (VTS)" if ctx.is_mock else "🔴 실전투자 (REAL)"
    demo_tag = " · ⚙️ 로컬/데모 백엔드" if is_offline_demo else ""

    st.markdown(
        f"""
        <div class="mode-banner {css_class}">
            <strong>{badge_icon}</strong>
            <span>사용자: <code>{ctx.user_id}</code>{demo_tag}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
