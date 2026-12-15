"""Unit tests for KR/US buyable cash inquiry APIs and cash overview page."""
from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.context import UserContext, UserCredentials
from core.kis.client import KISClient, MockKISClient


def _make_kis_client(tmp_path: Path, is_mock: bool = True) -> KISClient:
    ctx = UserContext(
        user_id="tester_cash",
        credentials=UserCredentials(
            kis_app_key="k",
            kis_app_secret="s",
            kis_account_no="12345678-01",
            is_mock=is_mock,
        ),
        sheet_id="test_sheet",
        base_data_dir=tmp_path,
    )
    client = KISClient(ctx)
    client._access_token = "tok"
    client._token_expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    return client


def _mock_resp(body: dict) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = body
    return resp


def test_kis_inquire_kr_buyable_cash(tmp_path: Path) -> None:
    client = _make_kis_client(tmp_path, is_mock=False)
    captured = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured["url"] = url
        captured["tr_id"] = headers.get("tr_id")
        captured["params"] = params
        return _mock_resp(
            {
                "rt_cd": "0",
                "output": {
                    "ord_psbl_cash": "5200000",
                    "nrcvb_buy_amt": "5200000",
                    "nrcvb_buy_qty": "74",
                    "max_buy_amt": "13000000",
                    "max_buy_qty": "185",
                    "ruse_psbl_amt": "300000",
                    "cma_evlu_amt": "0",
                },
            }
        )

    with patch.object(client._session, "get", side_effect=fake_get):
        res = client.inquire_kr_buyable_cash(symbol="005930", price=70000)

    assert captured["tr_id"] == "TTTC8908R"
    assert captured["params"]["PDNO"] == "005930"
    assert captured["params"]["ORD_UNPR"] == "70000"
    assert captured["params"]["ORD_DVSN"] == "00"
    assert res["ord_psbl_cash"] == pytest.approx(5_200_000.0)
    assert res["nrcvb_buy_qty"] == 74
    assert res["max_buy_qty"] == 185


def test_kis_inquire_us_buyable_cash_detail_integrated_margin(tmp_path: Path) -> None:
    client = _make_kis_client(tmp_path, is_mock=False)

    with patch.object(
        client._session,
        "get",
        return_value=_mock_resp(
            {
                "rt_cd": "0",
                "output": {
                    "ord_psbl_frcr_amt": "420.50",
                    "frcr_ord_psbl_amt1": "1850.25",
                    "ovrs_ord_psbl_amt": "1850.25",
                    "ord_psbl_qty": "7",
                    "max_ord_psbl_qty": "30",
                    "exrt": "1385.50",
                },
            }
        ),
    ):
        res = client.inquire_us_buyable_cash_detail(exchange="NASD", symbol="TQQQ", price=60.0)

    assert res["buyable_usd"] == pytest.approx(1850.25)
    assert res["ord_psbl_frcr_amt"] == pytest.approx(420.50)
    assert res["frcr_ord_psbl_amt1"] == pytest.approx(1850.25)
    assert res["ord_psbl_qty"] == 7
    assert res["max_ord_psbl_qty"] == 30
    assert res["exrt"] == pytest.approx(1385.50)


def test_kis_inquire_buyable_cash_overview_isolates_market_errors(tmp_path: Path) -> None:
    client = _make_kis_client(tmp_path, is_mock=True)

    with (
        patch.object(
            client,
            "_inquire_balance_with_summary",
            side_effect=lambda market="KR", exchange="NASD": (
                ([], {"dnca_tot_amt": "1000000", "nxdy_excc_amt": "1100000", "prvs_rcdl_excc_amt": "1200000", "scts_evlu_amt": "3000000", "tot_evlu_amt": "4200000"})
                if market == "KR"
                else ([], {})
            ),
        ),
        patch.object(
            client,
            "inquire_kr_buyable_cash",
            return_value={
                "ord_psbl_cash": 950000.0,
                "nrcvb_buy_amt": 950000.0,
                "max_buy_amt": 2000000.0,
                "ruse_psbl_amt": 0.0,
                "cma_evlu_amt": 0.0,
            },
        ),
        patch.object(
            client,
            "inquire_us_buyable_cash_detail",
            side_effect=RuntimeError("US API timeout"),
        ),
    ):
        overview = client.inquire_buyable_cash_overview()

    assert overview["kr_error"] is None
    assert overview["kr"]["ord_psbl_cash"] == pytest.approx(950_000.0)
    assert overview["kr"]["prvs_rcdl_excc_amt"] == pytest.approx(1_200_000.0)
    assert overview["us"] is None
    assert "US API timeout" in (overview["us_error"] or "")


def test_mock_kis_client_buyable_cash_overview(tmp_path: Path) -> None:
    ctx = UserContext(
        user_id="demo_cash",
        credentials=UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01", is_mock=True),
        sheet_id="demo",
        base_data_dir=tmp_path,
    )
    mock = MockKISClient(ctx)
    mock.cash = {"KR": 3_500_000.0, "US": 2_450.75}

    overview = mock.inquire_buyable_cash_overview()
    assert overview["kr_error"] is None
    assert overview["us_error"] is None
    assert overview["kr"]["ord_psbl_cash"] == pytest.approx(3_500_000.0)
    assert overview["us"]["buyable_usd"] == pytest.approx(2_450.75)

    kr_psbl = mock.inquire_kr_buyable_cash(symbol="005930", price=70_000)
    assert kr_psbl["nrcvb_buy_qty"] == 50
    us_psbl = mock.inquire_us_buyable_cash_detail(symbol="TQQQ", price=50.0)
    assert us_psbl["ord_psbl_qty"] == 49


def test_cash_page_module_loads_and_formats() -> None:
    mod = importlib.import_module("ui.pages.5_cash")
    assert callable(mod.render_cash)
    assert mod._fmt_krw(1234567) == "1,234,567원"
    assert mod._fmt_usd(1234.5) == "$1,234.50"
    assert mod._fmt_usd(-45.2) == "-$45.20"
