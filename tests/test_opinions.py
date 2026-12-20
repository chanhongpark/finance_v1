from __future__ import annotations

from pathlib import Path

from core.context import UserContext, UserCredentials
from core.sheets.schema import SHEET_SCHEMAS
from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager
from ui.components.responsive_cards import (
    _opinion_badge_tone,
    build_latest_opinions_by_symbol,
    lookup_opinion_for_lot,
)


def _make_ctx(tmp_path: Path) -> UserContext:
    return UserContext(
        user_id="test_user",
        sheet_id="sheet_opinions_test",
        credentials=UserCredentials(),
        base_data_dir=tmp_path,
    )


def test_opinions_schema_and_load(tmp_path: Path) -> None:
    assert "Opinions" in SHEET_SCHEMAS
    expected = ["updated_at", "symbol", "market", "opinion", "summary", "detail"]
    assert SHEET_SCHEMAS["Opinions"] == expected

    backend = InMemorySheetBackend("sheet_opinions_test")
    mgr = UserSheetManager(_make_ctx(tmp_path), backend=backend)
    assert "Opinions" in backend.headers

    backend.append_rows(
        "Opinions",
        [
            ["2026-12-19 09:00", "005930", "KR", "관망", "단기 숨고르기", "거래량 확인 필요"],
            ["2026-12-20 09:00", "5930", "KR", "매수", "실적 개선 기대", "분할 매수 유효"],
            ["2026-12-20 09:00", "aapl", "", "보유", "중장기 유지", ""],
        ],
    )
    mgr.invalidate_cache("Opinions")
    rows = mgr.load_opinions()
    assert len(rows) == 3

    op_map = build_latest_opinions_by_symbol(rows)
    kr_op = lookup_opinion_for_lot(op_map, "KR", "005930")
    assert kr_op is not None
    assert kr_op["opinion"] == "매수"
    assert kr_op["summary"] == "실적 개선 기대"
    assert kr_op["detail"] == "분할 매수 유효"

    us_op = lookup_opinion_for_lot(op_map, "US", "AAPL")
    assert us_op is not None
    assert us_op["opinion"] == "보유"
    assert lookup_opinion_for_lot(op_map, "US", "MSFT") is None


def test_opinion_badge_tone_mapping() -> None:
    assert _opinion_badge_tone("매수") == "buy"
    assert _opinion_badge_tone("비중확대") == "buy"
    assert _opinion_badge_tone("BUY") == "buy"
    assert _opinion_badge_tone("매도") == "danger"
    assert _opinion_badge_tone("비중축소") == "danger"
    assert _opinion_badge_tone("SELL") == "danger"
    assert _opinion_badge_tone("보유") == "warn"
    assert _opinion_badge_tone("관망") == "warn"
    assert _opinion_badge_tone("HOLD") == "warn"
    assert _opinion_badge_tone("") == "neutral"
    assert _opinion_badge_tone("특이사항") == "info"
