"""Tests for previous-day price change extraction, KIS quote parsing, and dashboard card formatting."""
from __future__ import annotations

import importlib
from unittest.mock import MagicMock, patch

import pytest

from core.context import UserContext, UserCredentials
from core.kis.client import KISClient
from ui.components.responsive_cards import (
    _DOWN_COLOR,
    _FLAT_COLOR,
    _UP_COLOR,
    format_current_price_display,
)

dashboard_mod = importlib.import_module("ui.pages.1_dashboard")


def _make_kis_client(tmp_path) -> KISClient:
    ctx = UserContext(
        user_id="tester_quote",
        credentials=UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=True),
        sheet_id="test_sheet",
        base_data_dir=tmp_path,
    )
    client = KISClient(ctx)
    client._access_token = "tok"
    from datetime import datetime, timedelta, timezone

    client._token_expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    return client


def _mock_response(output: dict) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"rt_cd": "0", "output": output}
    return resp


def test_kis_kr_quote_up_down_flat(tmp_path):
    client = _make_kis_client(tmp_path)

    # 상승
    with patch("core.kis.client.requests.get", return_value=_mock_response({
        "stck_prpr": "72000",
        "stck_oprc": "71000",
        "stck_hgpr": "72500",
        "stck_lwpr": "70800",
        "acml_vol": "1000000",
        "stck_sdpr": "70500",
        "prdy_vrss": "1500",
        "prdy_vrss_sign": "2",
        "prdy_ctrt": "2.13",
    })):
        q = client.get_current_price("005930", market="KR")
    assert q is not None
    assert q["price"] == 72000.0
    assert q["prev_close"] == 70500.0
    assert q["day_change"] == 1500.0
    assert q["day_change_pct"] == pytest.approx(2.13)

    # 하락 (even if prdy_vrss / prdy_ctrt are unsigned positive strings with sign="5")
    with patch("core.kis.client.requests.get", return_value=_mock_response({
        "stck_prpr": "68500",
        "stck_sdpr": "70000",
        "prdy_vrss": "1500",
        "prdy_vrss_sign": "5",
        "prdy_ctrt": "2.14",
    })):
        q_down = client.get_current_price("005930", market="KR")
    assert q_down is not None
    assert q_down["day_change"] == -1500.0
    assert q_down["day_change_pct"] == pytest.approx(-2.14)

    # 보합
    with patch("core.kis.client.requests.get", return_value=_mock_response({
        "stck_prpr": "70000",
        "stck_sdpr": "70000",
        "prdy_vrss": "0",
        "prdy_vrss_sign": "3",
        "prdy_ctrt": "0.00",
    })):
        q_flat = client.get_current_price("005930", market="KR")
    assert q_flat is not None
    assert q_flat["day_change"] == 0.0
    assert q_flat["day_change_pct"] == 0.0


def test_kis_us_quote_up_down_flat(tmp_path):
    client = _make_kis_client(tmp_path)

    with patch("core.kis.client.requests.get", return_value=_mock_response({
        "last": "62.50",
        "base": "60.00",
        "open": "60.50",
        "high": "63.00",
        "low": "60.10",
        "tvol": "500000",
    })):
        q_up = client.get_current_price("TQQQ", market="US")
    assert q_up is not None
    assert q_up["price"] == 62.50
    assert q_up["prev_close"] == 60.00
    assert q_up["day_change"] == pytest.approx(2.50)
    assert q_up["day_change_pct"] == pytest.approx(2.50 / 60.00 * 100.0)

    with patch("core.kis.client.requests.get", return_value=_mock_response({
        "last": "28.40",
        "base": "30.00",
    })):
        q_down = client.get_current_price("SOXL", market="US")
    assert q_down is not None
    assert q_down["day_change"] == pytest.approx(-1.60)
    assert q_down["day_change_pct"] == pytest.approx(-1.60 / 30.00 * 100.0)

    # Fallback to diff/rate/sign when base is absent
    with patch("core.kis.client.requests.get", return_value=_mock_response({
        "last": "100.00",
        "base": "0",
        "diff": "2.00",
        "rate": "1.96",
        "sign": "5",
    })):
        q_fallback = client.get_current_price("AAPL", market="US")
    assert q_fallback is not None
    assert q_fallback["day_change"] == pytest.approx(-2.00)
    assert q_fallback["day_change_pct"] == pytest.approx(-1.96)


def test_format_current_price_display():
    # KR 상승 / 하락 / 보합
    assert format_current_price_display(72000, is_kr=True, day_change=1500, day_change_pct=2.13) == (
        "72,000",
        "▲1,500 (+2.13%)",
        _UP_COLOR,
    )
    assert format_current_price_display(68500, is_kr=True, day_change=-1500, day_change_pct=-2.14) == (
        "68,500",
        "▼1,500 (-2.14%)",
        _DOWN_COLOR,
    )
    assert format_current_price_display(70000, is_kr=True, day_change=0.0, day_change_pct=0.0) == (
        "70,000",
        "0 (0.00%)",
        _FLAT_COLOR,
    )

    # US 상승 / 하락 / 보합
    assert format_current_price_display(62.50, is_kr=False, day_change=2.50, day_change_pct=4.1667) == (
        "62.50",
        "▲2.50 (+4.17%)",
        _UP_COLOR,
    )
    assert format_current_price_display(28.40, is_kr=False, day_change=-1.60, day_change_pct=-5.3333) == (
        "28.40",
        "▼1.60 (-5.33%)",
        _DOWN_COLOR,
    )
    assert format_current_price_display(50.00, is_kr=False, day_change=0.0, day_change_pct=0.0) == (
        "50.00",
        "0.00 (0.00%)",
        _FLAT_COLOR,
    )

    # No change info or no live price
    assert format_current_price_display(70000, is_kr=True) == ("70,000", "", None)
    assert format_current_price_display(None, is_kr=True) == ("-", "", None)
    assert format_current_price_display(0.0, is_kr=False) == ("-", "", None)


def test_dashboard_extract_quote_info():
    extract = dashboard_mod._extract_quote_info
    assert extract(None) == (0.0, None, None)
    assert extract({"price": 0}) == (0.0, None, None)

    price, chg, pct = extract({"price": 72000, "day_change": 1500, "day_change_pct": 2.13})
    assert (price, chg, pct) == (72000.0, 1500.0, 2.13)

    # Derived from prev_close when day_change/day_change_pct are omitted
    price2, chg2, pct2 = extract({"price": 110.0, "prev_close": 100.0})
    assert price2 == 110.0
    assert chg2 == pytest.approx(10.0)
    assert pct2 == pytest.approx(10.0)


def test_streamlit_markdown_dollar_escape_and_negative_usd():
    from ui.components.responsive_cards import _escape_streamlit_md, _fmt_usd

    assert _fmt_usd(61.65) == "$61.65"
    assert _fmt_usd(-171.08) == "-$171.08"

    raw = "📈 일반모드 복귀: **>$61.65** (평단 -10%, T≤39) · 잔금 **-$171.08**"
    escaped = _escape_streamlit_md(raw)
    assert escaped == r"📈 일반모드 복귀: **>\$61.65** (평단 -10%, T≤39) · 잔금 **-\$171.08**"
    # Idempotent: already-escaped dollar signs are not double-escaped
    assert _escape_streamlit_md(escaped) == escaped
